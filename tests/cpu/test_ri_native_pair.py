# SPDX-License-Identifier: Apache-2.0
"""CPU control for the worker pair, not the synthetic replacement reference."""

import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from test_live_int8_ri import FakeExperts, _record_guard
from test_ri_joined_bridge import _Moe, _Shared
from test_ri_native_bridge import make_rig
from test_ri_pair_gdn import _CpuLib, _driver
from test_ri_pair_hc import _make
from test_ri_pair_int8 import _live, _record
from test_ri_segment import _metadata
from tools import fast_worker_910a as fast
from tools import probe_ri_pair_tp8_910a as probe
from tools import ri_native_pair_910a as native


KEY = "native_pair_int8"


class _Block(NS):
    def forward(self, *, hidden_states, prev_block_output, prev_injection):
        return self.original(
            hidden_states=hidden_states, prev_block_output=prev_block_output, prev_injection=prev_injection
        )


def _fields(block):
    block.layer_type, block.ple = "linear_attention", None
    block.use_sequence_parallel = block.use_hc_sequence_parallel = False
    layer = block.linear_attn
    layer.gqa_interleaved_layout = False
    layer.out_proj.reduce_results, layer.out_proj.bias = True, None
    block.mlp.shared_expert.down_proj.reduce_results = False
    owner = block.mlp.experts
    owner.is_internal_router = True
    owner.moe_config = NS(
        tp_group=NS(world_size=8), is_sequence_parallel=False, skip_final_all_reduce=False, dp_size=1, pcp_size=1
    )
    owner.ascend_shared_experts = _Shared()
    owner.routed_scaling_factor = 1
    owner.routed_input_transform = owner.routed_output_transform = None
    owner._shared_gate_add_enabled = owner._megamoe_shared_expert_fused = False
    routed = owner.routed_experts
    routed.router, routed.use_ep, routed.apply_router_weight_on_input = NS(eplb_state=None), False, False
    routed.w13_weight = torch.empty(256, 128, 2048, device="meta", dtype=torch.half)
    routed.w2_weight = torch.empty(256, 2048, 64, device="meta", dtype=torch.half)


class Lab:
    def __init__(self, patch, stack, rig, rank=3, *, agree=None, live_sum=None, private_sum=None):
        stream = self.stream = rig.stream
        stream.npu_stream = 70
        npu = NS(
            current_stream=lambda *_: stream, current_device=lambda: None, is_current_stream_capturing=lambda: False
        )
        patch.setattr(torch, "npu", npu, raising=False)
        self.fault = None
        self.opened = self.closed = self.replays = self.votes = self.live_calls = self.private_calls = 0
        self.gdn = load_overlay("attention/gdn_910a.py")
        self.hc = rig.mod.hc_910a
        self.driver = _driver(self.gdn, _CpuLib())
        self.hc_driver = _make(self.hc, lab=rig)
        self.ctx = NS(attn_metadata={})
        self.live = NS(closed=False, graphs=[None] * 40, hooks=[None] * 40)
        self.bank = probe.pair.int8.DeviceRoutes(torch.device("cpu"), record=_record_guard)
        stack.callback(self.bank.close)
        self.draw = probe._random("cpu", 1200)
        self.blocks = []
        self.moe = _Moe()
        self.snapshots = []

        def upstream(x):
            self.live_calls += 1
            return live_sum(x) if live_sum else x.mul_(8)

        def private(x):
            self.private_calls += 1
            return private_sum(x) if private_sum else x * 8

        def vote(data):
            self.votes += 1
            if agree:
                return agree(data)
            peers = dict.fromkeys(range(8), data) if data else {}
            if self.fault == "peer" and self.replays == 1:
                peers[5] = ["rejected"]
            if isinstance(data, list) and data and isinstance(data[0], list) and self.fault == "peer-route":
                peers[3] = []
            return peers

        for i in range(2):
            op = FakeExperts()
            op.stream, op.lib, op.bank = stream, self.moe, self.bank
            reader = probe.pair.int8.ExpertReplay(op, True, routes=self.bank, record=_live)
            stack.callback(reader.close)
            block = _Block(**vars(probe._block(i, rank, reader, upstream, ordered=True)))
            _fields(block)
            if i == 0:
                raw, conv, state = probe.pool(8, True, False, torch.half, "cpu")
                conv.copy_(block.linear_attn.kv_cache[0])
                state.copy_(block.linear_attn.kv_cache[1])
                block.raw, block.linear_attn.kv_cache = raw, (conv, state)
            self.live.graphs[i + 4] = reader
            self.live.hooks[i + 4] = block.mlp.experts.routed_experts.quant_method.apply
            self.blocks.append(block)
        core = NS(layers=[None] * 4 + self.blocks + [None] * 34)
        self.runner = NS(get_model=lambda: NS(model=core))
        tp = NS(world_size=8, device_communicator=NS())
        modules = {
            "vllm.distributed": NS(get_tp_group=lambda: tp, get_pp_group=lambda: NS(world_size=1)),
            "vllm_ascend.ascend_config": NS(get_ascend_config=lambda: NS(enable_force_eplb=False)),
            "vllm_ascend.attention": NS(gdn_910a=self.gdn),
            "vllm_ascend.attention.gdn": NS(_host_gdn_metadata=lambda md, ctx: md),
            "vllm_ascend.models.qwen4_exp": NS(hc_910a=self.hc),
            "vllm_ascend.ops.fused_moe": NS(moe_910a=NS(_fused_executor=None)),
        }
        for name, module in modules.items():
            patch.setitem(sys.modules, name, module)
        patch.setattr(native.segment, "_domain", lambda *_: (private, lambda: self.ctx, vote))
        patch.setattr(native.tail, "load", lambda *args: self.driver)
        patch.setattr(native.combined, "load", lambda *args: self.hc_driver)
        self.attach = partial(
            native.segment.attach,
            stack,
            self.runner,
            ordered=True,
            live_int8=self.live,
            fused_pair=("gdn.so", "hc.so"),
        )

    def start(self):
        self.check = self.attach()
        self.check.record = self.record
        assert isinstance(self.check, native.NativePairCheck)

    @contextmanager
    def record(self, region, *, before_capture):
        self.opened += 1

        def guard():
            if self.fault == "warmup":
                region.samples[1].command.ids[0, 0] ^= 1
            before_capture()

        try:
            with _record(self.stream, region, before_capture=guard) as replay:
                for sample in region.samples:
                    self.driver.install_replay(sample.ssm)
                    for site in sample.hc_sites:
                        self.hc_driver.install_replay(site)

                def run():
                    self.replays += 1
                    replay()
                    sample = region.samples[1]
                    if self.fault == "route":
                        sample.command.ids[0, 0] ^= 1
                    if self.fault == "prefix":
                        region.samples[0].ssm.steps[0].column.view(torch.int32)[0, 0, 0] ^= 1
                    if self.fault == "raw":
                        sample.ssm.steps[0].raw.view(torch.int32)[0, 0, 0] ^= 1
                    if self.fault == "padding":
                        sample.hc_sites[0].padded[-1] = 1
                    if self.fault == "expert":
                        sample.command.x.zero_()
                    if self.fault == "injection":
                        region.outputs[1][region.labels.index("mlp.down")][0, 257] += 1
                    if self.fault == "input":
                        region.inputs[3].zero_()
                    if self.fault == "deferred":
                        raise RuntimeError("deferred readback failure")
                    if self.fault == "rebind":
                        sample.command.pointers[0] = sample.command.pointers[1]
                    if self.fault == "unused":
                        self.blocks[1].linear_attn.kv_cache[1][5].zero_()
                    if self.fault == "boundary":
                        self.snapshots[0][0][1].zero_()
                    if self.fault == "second" and self.replays == 2:
                        region.outputs[0][region.labels.index("ssm0")].zero_()

                yield run
        finally:
            self.closed += 1

    def step(self, n, resume=1, *, fresh=False, ar=False, swap=False):
        self.snapshots.clear()
        for i, block in enumerate(self.blocks):
            slots = (1 + i, 4 + i)
            if swap:
                slots = slots[::-1]
            if fresh or ar:
                slots = slots[:1]
            md = _metadata(n, slots, resume)
            if fresh or ar:
                md.spec_state_indices_tensor = md.spec_query_start_loc = None
            if fresh:
                md.num_decodes, md.num_prefills, md.has_initial_state = 0, 1, [False]
            self.ctx.attn_metadata[str(i)] = md

        def original(index, **kwargs):
            assert self.gdn._fused_ssm is None and self.hc._hook is None
            result = probe._live(
                self.hc, self.gdn, self.blocks[index], self.ctx.attn_metadata[str(index)], self.snapshots, **kwargs
            )
            if self.fault == "bank" and index == 0:
                self.live.graphs[4].graphs[n].ids[0, 0] ^= 1
            if self.fault == "drift":
                result[1].add_(0.125)
            return result

        # The live layer signature takes no injected combines or recurrence.
        kwargs = dict(
            hidden_states=self.draw(n, 8192),
            prev_block_output=self.draw(n, 2048),
            prev_injection=self.draw(n, 272)[:, 256:260],
        )
        try:
            for i, block in enumerate(self.blocks):
                block.original = partial(original, i)
            first = self.blocks[0].forward(**kwargs)
            assert first is self.snapshots[0][0]
            second = self.blocks[1].forward(**dict(zip(native.segment._FIELDS, first, strict=True)))
            assert second is self.snapshots[1][0]
        finally:
            assert "stage" not in vars(self.bank) and self.gdn._fused_ssm is None and self.hc._hook is None
            for block, (_, saved) in zip(self.blocks, self.snapshots):
                assert "_maybe_fused_muls_add" not in vars(block.mlp.experts)
                if self.fault != "unused":
                    assert torch.equal(saved, block.raw)


@pytest.fixture
def control(monkeypatch, tmp_path):
    with ExitStack() as stack:
        lab = Lab(monkeypatch, stack, make_rig(monkeypatch, tmp_path))
        yield lab
    assert lab.bank.closed and lab.opened == lab.closed
    assert all("forward" not in vars(b) for b in lab.blocks)


def test_two_complete_blocks_never_replace_the_worker(control):
    lab = control
    lab.start()
    lab.step(3, fresh=True)
    assert not lab.check.graphs and not lab.opened
    lab.fault = "drift"
    lab.step(2)
    lab.step(1, 2)
    lab.step(2, swap=True)
    lab.step(1, 2, swap=True)
    stats = lab.check.stats()
    assert stats["calls"] == stats["verify_calls"] == 4 and stats["rows"] == 6
    assert stats["remaps"] == 1 and stats["second_column"] == 2
    assert stats["prefills"] == 1 and stats["prefill_rows"] == 3
    assert stats["frozen"] == 0 and stats["internal_checks"] == 288 and stats["state_checks"] == 24
    assert stats["eager_experts"] == stats["routed_checks"] == 16 and stats["route_snapshots"] == 8
    assert stats["gdn_descriptors"] == 6 and stats["hc_descriptors"] == 8
    assert stats["gdn_checked_segments"] == 8 and stats["gdn_eager_rows"] == stats["gdn_raw_checks"] == 24
    assert stats["hc_ordinary_checks"] == 16 and stats["hc_eager_calls"] == stats["hc_replay_checks"] == 32
    assert stats["injection_checks"] == 32 and stats["isolation_checks"] == 8
    assert lab.live_calls == 5 * 4 and lab.private_calls == 4 * (2 * 2 + 4 * 4)
    assert lab.replays == 8 and lab.opened == 2 and len(lab.driver.lib.saved) == 12
    assert stats["drift"]["live_eager"] == stats["drift"]["live_ri"]
    assert stats["drift"]["live_ri"]["components"]["4.mlp"] == 4
    for k in ("eager_repeat", "eager_ri", "ri_repeat"):
        assert not stats["drift"][k]["changed"]
    assert all(
        t.dtype == torch.float32
        for region, _ in lab.check.graphs.values()
        for sample in region.samples
        for t in sample.ssm.columns
    )
    assert lab.bank.calls == lab.bank.audits == 10
    assert len(lab.moe.calls) == 8
    _validate(stats, draft=True)


def test_ar_one_column_reuse(control):
    lab = control
    lab.start()
    lab.step(4, fresh=True)
    lab.step(1, ar=True)
    lab.step(1, ar=True, swap=True)
    stats = lab.check.stats()
    assert stats["graphs"] == 1 and stats["rows"] == 2 and stats["second_column"] == 0
    assert stats["gdn_descriptors"] == 2 and stats["gdn_raw_checks"] == 8
    _validate(stats, draft=False, prompt=4)


@pytest.mark.parametrize(
    "fault,pattern,replays",
    [
        ("bank", "checked dispatch", 0),
        ("peer-route", "across TP ranks", 0),
        ("warmup", "private route", 0),
        ("route", "private route", 1),
        ("prefix", "native state", 1),
        ("raw", "raw output", 1),
        ("padding", "injection padding", 1),
        ("input", "GDN history", 1),
        ("deferred", "deferred readback", 1),
        ("rebind", "Changed W8A8", 1),
        ("injection", "changed injection", 1),
        ("unused", "selected page", 1),
        ("boundary", "upstream result", 1),
        ("peer", "rejected", 1),
        ("expert", "W8A8 activation", 1),
        ("second", "ri_repeat.*ssm0", 2),
    ],
)
def test_fault_at_private_boundary(control, fault, pattern, replays):
    lab = control
    lab.start()
    lab.fault = fault
    with pytest.raises(RuntimeError, match=pattern):
        lab.step(1 if fault == "unused" else 2)
    assert lab.replays == replays and not lab.check.calls and not lab.check.graphs
    assert lab.check.closed and lab.closed == lab.opened
    with pytest.raises(RuntimeError, match="Closed native pair"):
        lab.check.stats()
    if fault in ("bank", "peer-route"):
        assert not lab.opened and not lab.private_calls
    if fault == "warmup":
        assert lab.private_calls == 4 and len(lab.moe.calls) == 2


@pytest.mark.parametrize("fault", ["gdn", "hc", "sp", "merge", "stage", "overlap", "hook", "preflight"])
def test_attach_refuses_invalid_owners(control, fault, monkeypatch):
    lab = control
    block = lab.blocks[1]
    if fault == "gdn":
        block.linear_attn._ri_gdn_tail_910a = object()
    if fault == "hc":
        monkeypatch.setattr(lab.hc, "_hook", object())
    if fault == "sp":
        block.use_sequence_parallel = True
    if fault == "merge":
        block.mlp.experts._maybe_fused_muls_add = object()
    if fault == "stage":
        lab.bank.stage = object()
    if fault == "overlap":
        block.mlp.experts.ascend_shared_experts.multistream_overlap = True
    if fault == "hook":
        lab.live.hooks[4].installed = False
    if fault == "preflight":

        def fail(*args):
            raise ValueError("preflight")

        monkeypatch.setattr(native.combined, "load", fail)
    with pytest.raises(ValueError):
        lab.start()
    assert all("forward" not in vars(b) for b in lab.blocks)


def _reports(stats, draft):
    reader = "ri_int8_mtp_routes" if draft else "ri_int8_routes"
    counts = {}
    for p, layers in (("", 40), ("draft_", 1)):
        if p and not draft:
            continue
        calls = (stats["calls"] + stats["prefills"]) * layers
        rows = (stats["rows"] + stats["prefill_rows"]) * layers
        graphs = (stats["graphs"] + 1) * layers
        branch = dict(
            calls=calls,
            verify_calls=calls,
            rows=rows,
            layers=layers,
            graphs=graphs,
            first_checks=graphs,
            fallbacks=0,
            head_calls=calls,
            head_checked=calls,
            head_rows=rows,
            head_graphs=1,
            route_checks=calls,
            route_audits=calls,
            route_rows=rows,
            route_graphs=graphs // layers,
        )
        counts.update({p + k: v for k, v in branch.items()})
    return {reader: ("e.so", "h.so"), KEY: ("g.so", "c.so")}, [
        (i, {reader: counts.copy(), KEY: deepcopy(stats)}) for i in range(8)
    ]


def _validate(stats, draft, prompt=3):
    config, ranks = _reports(stats, draft)
    return fast.validate_reports(ranks, 8, config, True, prompt_rows=prompt)


@pytest.mark.parametrize("fault", ["gdn", "hc", "capture", "eager"])
def test_end_diagnostic_before_any_replay_on_bad_private_reference(control, fault, monkeypatch):
    lab = control
    lab.start()
    if fault == "hc":
        lab.hc_driver.live._lib.corrupt = 1
    elif fault == "capture":
        submit = lab.driver.lib.gdn_tp8_record

        def fail(*args):
            return 42 if args[-1] == 80 else submit(*args)

        monkeypatch.setattr(lab.driver.lib, "gdn_tp8_record", fail)
    elif fault == "eager":
        original = lab.driver.eager._fuse

        def alter(*args):
            raw = original(*args)
            raw.view(torch.int32)[0, 0, 0] ^= 1
            return raw

        monkeypatch.setattr(lab.driver.eager, "_fuse", alter)
    else:
        lab.driver.live.backend.fail_after = 1
    with pytest.raises(RuntimeError, match="HC failed|GDN failed|gdn_tp8_record failed"):
        lab.step(2)
    assert lab.check.closed and lab.opened == lab.closed == 1 and lab.replays == 0


@pytest.mark.parametrize("draft", [True, False])
@pytest.mark.parametrize("fail_install", [True, False])
def test_worker_exclusive_verified_readers_and_release_order(tmp_path, monkeypatch, draft, fail_install):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    paths = tuple(tmp_path / f"{p}.so" for p in ("moe", "head", "gdn", "hc"))
    for path in paths:
        path.touch()
    expert, head, gdn, hc = map(str, paths)
    args = options(
        "--ri-int8", expert, head, "--ri-device-routes", "--check-fast", "--check-native-pair-int8", gdn, hc
    )
    args.mtp, args.interleave_ids = draft, [1, 2, 3, 4]
    reader = "ri_int8_mtp_routes" if draft else "ri_int8_routes"
    cfg = fast.configuration(args)
    assert cfg == {reader: (expert, head), KEY: (gdn, hc)}
    alias = tmp_path / "other.so"
    alias.hardlink_to(paths[1])
    for key, value in dict(
        check_fast=False,
        ri_device_routes=False,
        ri_int8=None,
        tp_size=4,
        real=False,
        prompt_ids=[1, 2],
        interleave_ids=[1],
        max_num_batched_tokens=17,
        check_ordered_pair_int8=True,
        check_pair_int8=True,
        check_draft_int8=True,
        ri_fused_gdn_tail=[gdn, hc],
        fused_hc=hc,
        fused_gdn=gdn,
        ri_qsa=True,
        ri_projection=True,
        trace=True,
        pd_role="p",
        check_native_pair_int8=[gdn, str(alias)],
    ).items():
        with pytest.raises(ValueError):
            fast.configuration(NS(**dict(vars(args), **{key: value})))

    worker = fast.FastWorker()
    worker.model_runner, worker.rank = object(), 3
    for bad in (None, [], True, [gdn], [hc, hc], [gdn, head], [gdn, str(alias)], [gdn, "missing.so"]):
        with pytest.raises(ValueError):
            worker.install_fast_910a(dict(cfg, **{KEY: bad}), True)
    for bad in ({KEY: (gdn, hc)}, dict(cfg, hc=hc), dict(cfg, ordered_pair_int8=reader)):
        with pytest.raises(ValueError):
            worker.install_fast_910a(bad, True)
    with pytest.raises(ValueError):
        worker.install_fast_910a(cfg, False)
    target, events = object(), []

    def install(stack, runner, first, second, verify, *, device_routes):
        assert runner is worker.model_runner and (first, second) == (expert, head) and verify and device_routes
        stack.callback(events.append, "reader")
        return NS(target=target) if draft else target

    def attach(stack, runner, *, ordered, live_int8, fused_pair):
        assert runner is worker.model_runner and live_int8 is target and ordered and fused_pair == (gdn, hc)
        stack.callback(events.append, "pair")
        if fail_install:
            raise RuntimeError("preflight failed")
        return object()

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu=NS(get_soc_version=lambda: 102)))
    monkeypatch.setitem(sys.modules, "ri_int8_910a", NS(**{"attach_mtp" if draft else "attach": install}))
    monkeypatch.setitem(sys.modules, "ri_segment_910a", NS(attach=attach))
    reversed_cfg = dict(reversed(list(cfg.items())))
    if fail_install:
        with pytest.raises(RuntimeError, match="preflight failed"):
            worker.install_fast_910a(reversed_cfg, True)
    else:
        assert worker.install_fast_910a(reversed_cfg, True) == 3 and not events
        assert worker.release_fast_910a() == 3
    worker.release_fast_910a()
    assert events == ["pair", "reader"]


def test_require_complete_per_request_evidence_from_every_rank(control):
    lab = control
    lab.start()
    lab.fault = "drift"
    lab.step(3, fresh=True)
    lab.step(2)
    previous = _validate(lab.check.stats(), True)
    lab.step(5, fresh=True)
    lab.step(2)
    lab.step(1, 2)
    stats = lab.check.stats()
    cfg, ranks = _reports(stats, True)
    reader = "ri_int8_mtp_routes"
    for _, report in ranks:
        counts = report[reader]
        counts.update(route_graphs=4, graphs=160, first_checks=160)
    ranks[5][1][KEY]["hc_pair_max_abs"] += 0.001

    def validate(data, *, prompt=5):
        return fast.validate_reports(data, 8, cfg, True, previous, prompt_rows=prompt)

    assert validate(ranks)[3][KEY]["prefill_rows"] == 8
    with pytest.raises(RuntimeError):
        validate(ranks, prompt=3)
    with pytest.raises(RuntimeError):
        validate(ranks[:-1])
    for field in stats:
        bad = deepcopy(ranks)
        del bad[3][1][KEY][field]
        with pytest.raises(RuntimeError):
            validate(bad)
    for field in set(stats) - {"drift", "calls", "remaps", "second_column"}:
        bad = deepcopy(ranks)
        for _, report in bad:
            report[KEY][field] = float("nan") if field in fast._NATIVE_ERRORS else stats[field] + 1
        with pytest.raises(RuntimeError):
            validate(bad)
    for fault in ("prefix", "route", "rows", "reset", "maximum", "local", "repeat"):
        bad = deepcopy(ranks)
        for _, report in bad:
            entry = report[KEY]
            if fault == "prefix":
                entry["gdn_max_abs_prefix"] = False
            elif fault == "route":
                report[reader]["route_graphs"] = 2
            elif fault == "rows":
                report[reader]["rows"] += 40
                report[reader]["route_rows"] += 40
            elif fault == "repeat":
                entry["drift"]["ri_repeat"] = entry["drift"]["live_ri"]
            else:
                for label in ("live_eager", "live_ri"):
                    item = entry["drift"][label]
                    if fault == "reset":
                        item.update(changed=0, components={}, max_abs=0.0)
                    elif fault == "maximum":
                        item["max_abs"] = 0.0
                    else:
                        item["components"] = {"6.mlp": 3}
        with pytest.raises(RuntimeError):
            validate(bad)
