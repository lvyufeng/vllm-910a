# SPDX-License-Identifier: Apache-2.0
"""Exercise the two alternating HC consumers, including the layer-1 PLE gap."""

import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F
from test_fast_paths import options
from test_live_int8_ri import FakeExperts, _case, _record_guard
from test_ri_bridge import _mixer
from test_ri_joined_bridge import _Moe, _Runner, _record as record_joined
from test_ri_mtp_handoff import _head
from test_ri_native_bridge import make_rig
from test_ri_pair_int8 import _live
from test_ri_projection import Layer
from tools import fast_worker_910a as fast
from tools import ri_attention_bridge_910a as attention
from tools import ri_int8_910a as int8
from tools import ri_joined_bridge_910a as joined


KEY = "ri_join_attention"


class _Mixer(NS):
    def __init__(self, hc, final=False):
        super().__init__(**vars(_mixer(final)))
        self.hc = hc

    def _gate(self, hidden, norm):
        mixed = self.hc.hc_gate_mix(norm, norm, 4)
        # A slice with offset 256 even on the single-row path.
        injection = None if not self.use_combine else norm[:, :272].clone()[:, 256:260]
        return hidden, mixed, injection

    def mix(self, hidden):
        return self._gate(hidden, self.hc.grouped_gemma_rmsnorm(hidden, self.hc_norm.weight, 1e-6, 4))

    def combine_and_mix(self, hidden, output, injection):
        pair = self.hc.hc_combine_norm(hidden, output, injection, self.hc_norm.weight, 1e-6, 4)
        self.last = pair
        return self._gate(*pair)


class _Projection(Layer):
    def __init__(self, lab, i):
        super().__init__()
        self.tp_size, self.tp_rank, self.lab = lab.tp.world_size, lab.tp.rank_in_group, lab
        generator = torch.Generator().manual_seed(91 + 100 * self.tp_rank + i)
        self.weight = torch.randn((2048, 4096 // self.tp_size), generator=generator).mul_(0.002).half()

    def forward(self, x):
        self.saved = self.lab.live_sum(F.linear(x, self.weight)), None
        return self.saved


class _Experts(_Runner):
    def __init__(self, lab, i, reader):
        super().__init__(str(i), reader)
        self.lab, self.router, self.moe_config.tp_group = lab, object(), lab.tp

    def _maybe_reduce_final_output(self, states, trunc_size, output_is_reduced):
        assert not output_is_reduced
        return self.lab.live_sum(states)

    def run(self, x, seed):
        if self.lab.join:
            shared, layer = self.ascend_shared_experts, self.routed_experts
            prepared = shared.prepare_input_before_routed(x)
            _, weights, ids = _case(len(x), seed)
            routed = layer.quant_method.apply(layer, x, weights, ids).routed_out
            other = shared.forward(prepared, NS(), defer_output_wait=False)
            states = self._maybe_fused_muls_add(other, routed)
        else:
            states = x.mul(0.0625)
        return self._maybe_reduce_final_output(states, 2048, False).view(len(x), -1)


class Lab:
    fixed = False
    timing = False

    def __init__(self, patch, stack, root, size=8, mtp=True, *, join=False, rank=0, reduce=None, agree=None):
        self.tp = NS(world_size=size, rank_in_group=rank, device_communicator=NS())
        self.join, self.mtp = join, mtp
        self.rig = rig = make_rig(patch, root)
        rig.moe, rig.replays, rig.released, rig.corrupt = _Moe(), 0, 0, None
        torch.npu.current_device = lambda: None
        torch.npu.is_current_stream_capturing = lambda: False
        self.hc = rig.mod.hc_910a
        self.ctx = NS(no_compile_layers={})
        self.events = []
        self.fault = None
        self.private_calls = self.upstream_calls = self.opened = self.released = 0
        self.reduce = reduce
        self.args = options("--ri-fused-bridge", str(rig.path), "--ri-join-attention", "--check-fast")
        self.args.tp_size, self.args.mtp, self.args.interleave_ids = size, mtp, [1, 3, 5, 7]
        if join:
            paths = [root / f"{s}.so" for s in ("experts", "head")]
            for path in paths:
                path.touch()
            self.args.ri_device_routes = self.args.ri_join_experts = True
            self.args.ri_int8 = list(map(str, paths))
        self.cfg = fast.configuration(self.args)
        self.head = object()
        self.blocks, self.target = self._model(stack, range(40))
        self.draft = None
        if mtp:
            self.predictor, self.draft = self._model(stack, [40])
        model = NS(model=self.blocks)
        spec = NS(num_speculative_steps=1, model=NS(model=self.predictor)) if mtp else None
        self.runner = NS(get_model=lambda: model, speculator=spec)
        self.worker = fast.FastWorker()
        self.worker.model_runner, self.worker.rank = self.runner, rank

        def domain(scope, tp):
            assert tp is self.tp
            self.events.append("open")
            scope.callback(self.events.append, "close")
            return (
                self.private_sum,
                lambda: self.ctx,
                agree or (lambda tag: dict.fromkeys(range(size), tag) if tag else {}),
            )

        def pack(scope, runner, e, h, verify, *, device_routes, fixed_prompt=False):
            assert join and runner is self.runner and verify and device_routes
            assert fixed_prompt == self.fixed
            scope.callback(self.events.append, "readers")
            return int8._Speculative(self.target, self.draft) if mtp else self.target

        modules = {
            "torch_npu": NS(npu=NS(get_soc_version=lambda: 102)),
            "vllm.distributed": NS(get_tp_group=lambda: self.tp, get_pp_group=lambda: NS(world_size=1)),
            "vllm.model_executor.layers.fused_moe.router.zero_expert_router": NS(
                ZeroExpertRouter=type("Zero", (), {})
            ),
            "vllm_ascend.models.qwen4_exp": NS(hc_910a=self.hc, fused_hc_910a=rig.mod),
            "vllm_ascend.ops.fused_moe.dataclass.shared_experts": NS(RoutedMoEMilestones=NS),
            "ri_fused_bridge_910a": attention.native,
            "ri_joined_bridge_910a": joined,
            "ri_attention_bridge_910a": attention,
            "ri_int8_910a": NS(attach=pack, attach_mtp=pack),
        }
        for name, module in modules.items():
            patch.setitem(sys.modules, name, module)
        patch.setattr(attention.native.bridge.segment, "_domain", domain)
        stack.callback(self.worker.release_fast_910a)

    def _reader(self, i, bank):
        op = FakeExperts()
        op.lib, op.stream, op.routes = self.rig.moe, self.rig.stream, bank
        return int8.ExpertReplay(op, True, routes=bank, record=_live)

    def _model(self, stack, indices):
        live = NS(graphs=[], hooks=[], closed=False)
        bank = int8.DeviceRoutes(torch.device("cpu"), record=_record_guard, fixed_prompt=self.fixed)
        stack.callback(bank.close)
        blocks = []
        for i in indices:
            reader = self._reader(i, bank)
            stack.callback(reader.close)
            owner = _Experts(self, i, reader)
            self.ctx.no_compile_layers[str(i)] = owner
            live.hooks.append(owner.routed_experts.quant_method.apply)
            live.graphs.append(reader)
            block = NS(
                attn_hyper_connection=_Mixer(self.hc),
                mlp_hyper_connection=_Mixer(self.hc),
                mlp=NS(experts=owner, replicate_shared_expert=False, is_sequence_parallel=False),
                ple=object() if i == 1 else None,
                use_sequence_parallel=False,
                use_hc_sequence_parallel=False,
            )
            proj = _Projection(self, i)
            if i == 40 or i % 4 == 3:
                block.self_attn = NS(o_proj=proj)
            else:
                block.linear_attn = NS(out_proj=proj)
            blocks.append(block)
        _head(stack, live, self.head, self.rig.stream)
        return NS(layers=blocks, hyper_connection_mixer=_Mixer(self.hc, True)), live

    def live_sum(self, x):
        self.upstream_calls += 1
        return self.reduce(x, False) if self.reduce else x.mul_(self.tp.world_size)

    def private_sum(self, x):
        self.private_calls += 1
        return self.reduce(x, True) if self.reduce else x * self.tp.world_size

    @contextmanager
    def record(self, region, *, before_capture=None):
        region.execution = NS(npu_stream=88)
        region.compute()
        if before_capture is not None:
            if self.fault == "warmup":
                region.params[1] += 1
            if self.fault == "warmup_error":
                raise RuntimeError("deferred error during warm-up")
            before_capture()
        region.capture_stream = NS(npu_stream=95)
        self.rig.stream.npu_stream = 95
        try:
            region.compute()
        finally:
            self.rig.stream.npu_stream = 88
        if self.fault == "capture":
            raise RuntimeError("failure after capture")
        self.opened += 1
        pointers = tuple(region.pointers)
        if isinstance(region, attention._Region):
            gated, weight = region.inputs[0], region.projection
        else:
            gated, weight = region.inputs[0], None

        def replay():
            local = gated if weight is None else F.linear(gated, weight)
            region.outputs[0].copy_(region.reduce(local))
            region.scale.copy_(region.weight)
            assert region.oracle._lib._combine(4 * region.n, *pointers, 95) == 0
            if weight is not None:
                if self.fault in ("sum", "residual", "norm"):
                    region.outputs[("sum", "residual", "norm").index(self.fault)][0, 0] += 1
                if self.fault == "padding":
                    region.padded[-1] = 1
                if self.fault == "deferred":
                    raise RuntimeError("deferred error after private sum")

        try:
            yield replay
        finally:
            self.released += 1
            assert self.events == ["open"]

    def start(self):
        assert (
            self.worker.install_fast_910a(dict(reversed(self.cfg.items())), not self.timing)
            == self.tp.rank_in_group
        )
        self.check = self.worker._fast_ops[KEY]
        self.parent = self.check.parent
        self.parent.record = partial(record_joined, self.rig) if self.join else self.record
        self.check.record = self.record

    def gated(self, index, mixed):
        return mixed[:, : 4096 // self.tp.world_size].contiguous()

    def step(self, n, seed, *, draft=False):
        model = self.predictor if draft else self.blocks
        rng = torch.Generator().manual_seed(seed)
        hidden = torch.randn((n, 8192), generator=rng).half()
        prev = inj = None
        for i, block in enumerate(model.layers, 40 if draft else 0):
            source = block.attn_hyper_connection
            if block.ple is not None:
                hidden = self.hc.hc_combine(hidden, prev, inj, 4) + 0.125
                prev = inj = None
            hidden, x, injection = source.mix(hidden) if prev is None else source.combine_and_mix(hidden, prev, inj)
            layer = self.check.sites[i][1]
            gated = self.gated(i, x)
            reuse = self.timing and self.check.warm.reusing and n <= 2
            if reuse:
                layer.saved = None
            output, bias = layer.forward(gated)
            assert bias is None
            if reuse:
                assert layer.saved is None  # no duplicate upstream GEMM / reduction
            else:
                assert torch.equal(output, layer.saved[0])
            if n <= 2:
                region = self.check.ready[-1]
                assert output.data_ptr() != region.outputs[0].data_ptr()
                if not reuse:
                    assert output.data_ptr() != layer.saved[0].data_ptr()
                if self.fault == "mutate":
                    output.add_(1)
                if self.fault == "alias":
                    output = output.clone()
                if self.fault == "injection":
                    injection.zero_()
                if self.fault == "context":
                    self.ctx = NS(no_compile_layers=self.ctx.no_compile_layers)
            else:
                assert output is layer.saved[0]
            mixer = block.mlp_hyper_connection
            hidden, mixed, inj = mixer.combine_and_mix(hidden, output, injection)
            if n <= 2:
                assert self.check.ready is None
                for actual, expected in zip(mixer.last, region.outputs[1:], strict=True):
                    assert actual.data_ptr() != expected.data_ptr() and torch.equal(actual, expected)
            prev = block.mlp.experts.run(mixed, seed + i)
        result = model.hyper_connection_mixer.combine_and_mix(hidden, prev, inj)
        if self.join:
            live = self.draft if draft else self.target
            width = 2 if self.timing and not draft and n == 2 else 1
            live.head_hook(self.head, result[1][-width:], None)
        return result[:2]

    def close(self):
        self.worker.release_fast_910a()
        self.worker.release_fast_910a()
        assert self.opened == self.released and self.parent.closed and self.check.closed
        assert self.events == ["open", "close"] + (["readers"] if self.join else [])
        assert self.hc._hook is self.parent.attention is None
        assert not self.parent.graphs and not self.check.graphs
        for block, layer, _ in self.check.sites:
            assert "forward" not in vars(layer)
            assert not {"mix", "combine_and_mix"} & vars(block.attn_hyper_connection).keys()
            assert "combine_and_mix" not in vars(block.mlp_hyper_connection)


@pytest.mark.parametrize("size,mtp,join", [(4, False, False), (8, True, False), (8, True, True)])
def test_live_layers_and_cross_checked_reports(monkeypatch, tmp_path, size, mtp, join):
    with ExitStack() as stack:
        lab = Lab(monkeypatch, stack, tmp_path, size, mtp, join=join)
        lab.start()
        prior = None
        seed = 0
        for prompt in (3, 4):
            for n in (prompt, 2, 1, 2) if mtp else (prompt, 1, 1):
                seed += 1
                result = lab.step(n, seed)
                saved = [t.clone() for t in result]
                if mtp:
                    lab.step(n, seed + 10, draft=True)
                assert all(torch.equal(x, y) for x, y in zip(saved, result, strict=True))
            _, report = lab.worker.fast_stats_910a()
            stats = report[KEY]
            assert stats["graphs"] == (82 if mtp else 40)
            assert stats["handoffs"] == stats["verify_calls"] == stats["calls"]
            ranks = [(i, deepcopy(report)) for i in range(size)]
            ranks[-1][1][KEY]["hc_fp16_max"] += 0.0001
            check = partial(
                fast.validate_reports, tp=size, options=lab.cfg, verify=True, previous=prior, prompt_rows=prompt
            )
            current = check(ranks)
            for k in (
                "gdn_calls",
                "qsa_calls",
                "native_checked",
                "graphs",
                "prefill_rows",
                "handoffs",
                "draft_rows",
            ):
                invalid = deepcopy(ranks)
                for _, r in invalid:
                    r[KEY][k] += 1
                with pytest.raises(RuntimeError):
                    check(invalid)
            prior = current
        if join:
            assert lab.rig.replays == 240
        lab.close()


@pytest.mark.parametrize(
    "fault",
    [
        "padding",
        "sum",
        "residual",
        "norm",
        "mutate",
        "alias",
        "injection",
        "context",
        "weight",
        "params",
        "warmup",
        "warmup_error",
        "capture",
        "deferred",
    ],
)
def test_fail_before_mlp(monkeypatch, tmp_path, fault):
    with ExitStack() as stack:
        lab = Lab(monkeypatch, stack, tmp_path)
        lab.start()
        if fault in ("weight", "params"):
            lab.step(1, 77)
            region = lab.check.graphs[0, 1][0]
            if fault == "weight":
                region.layer.weight = region.layer.weight.clone()
            else:
                region.params[-1] += 1
        before = lab.check.handoffs
        lab.fault = fault
        with pytest.raises(RuntimeError, match="Attention bridge"):
            lab.step(1, 31)
        assert lab.check.handoffs == before and lab.check.closed
        with pytest.raises(RuntimeError, match="Incomplete attention replay"):
            lab.check.stats()
        lab.close()


def test_exclusive_projection_and_install_cleanup(monkeypatch, tmp_path):
    with ExitStack() as stack:
        lab = Lab(monkeypatch, stack, tmp_path)
        for k, v in dict(
            ri_projection=True,
            ri_gdn_tail=str(lab.rig.path),
            ri_fused_bridge=None,
            check_fast=False,
            ri_bridge=True,
            stream_hc=str(lab.rig.path),
            interleave_ids=[1],
            tp_size=4,
        ).items():
            with pytest.raises(ValueError):
                fast.configuration(NS(**dict(vars(lab.args), **{k: v})))
        for config, verify in (
            (lab.cfg, False),
            ({KEY: "ri_fused_bridge"}, True),
            (dict(lab.cfg, ri_projection="mtp"), True),
        ):
            with pytest.raises(ValueError):
                lab.worker.install_fast_910a(config, verify)
        # Fail after the parent and most child taps have been installed.
        source = lab.predictor.layers[0].attn_hyper_connection
        source.mix = saved = object()
        with pytest.raises(ValueError, match="Existing attention override"):
            lab.start()
        assert source.mix is saved and lab.hc._hook is None
        assert "forward" not in vars(lab.blocks.layers[0].linear_attn.out_proj)
        assert lab.events == ["open", "close"]
