# SPDX-License-Identifier: Apache-2.0
"""CPU emulation of the shared paged GDN / projection / HC recording."""

import sys
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_ri_attention_bridge import KEY, Lab, fast
from test_ri_pages import Native, probe
from test_ri_pair_gdn import _CpuLib, _driver
from tools import probe_ri_fused_tail_tp8_910a as reference
from tools import ri_gdn_attention_910a as chain

TAIL = "ri_fused_gdn_tail"


class PagedLab(Lab):
    def __init__(self, patch, stack, root, *, mtp=True, **kwargs):
        super().__init__(patch, stack, root, mtp=mtp, **kwargs)
        self.gdn = load_overlay("attention/gdn_910a.py")
        self.driver = _driver(self.gdn, _CpuLib())
        self.runs = []
        self.pool = {}
        self.resume = 1
        self.slots = (2, 5) if mtp else (2,)
        self.lib_paths = [root / "page.so", root / "gdn.so"]
        for path in self.lib_paths:
            path.touch()
        self.args.ri_fused_gdn_tail = list(map(str, self.lib_paths))
        self.cfg = fast.configuration(self.args)
        patch.setitem(sys.modules, "vllm_ascend.attention", NS(gdn_910a=self.gdn))
        patch.setitem(sys.modules, "ri_gdn_attention_910a", chain)
        patch.setattr(
            chain.fused, "load", lambda g, p: self.driver if g is self.gdn and p == str(self.lib_paths[1]) else None
        )
        patch.setattr(chain.fused.tail.pages, "library", lambda p: Native if p == str(self.lib_paths[0]) else None)
        for i, block in enumerate(self.blocks.layers):
            if not hasattr(block, "linear_attn"):
                continue
            case = probe._case(
                8,
                mtp,
                bool(i % 2),
                torch.float16 if i % 4 < 2 else torch.float32,
                "cpu",
                seed=4321 + 100 * self.tp.rank_in_group + i,
            )
            raw, layer, expected, ref, inputs = case
            layer.out_proj = block.linear_attn.out_proj
            block.linear_attn = layer
            self.pool[i] = raw, expected, ref, inputs

    @contextmanager
    def record_tail(self, region, *, before_capture):
        stream = self.rig.stream
        before = [t.clone() for t in region.pools]
        region.execution = NS(npu_stream=70)
        stream.npu_stream = 70
        try:
            region.compute()
            if self.fault == "warmup":
                region.hc.params[0] += 1
            before_capture()
            region.capture_stream = NS(npu_stream=80)
            stream.npu_stream = 80
            region.compute()
            if self.fault == "capture":
                region.pools[1][self.slots[0]].zero_()
                raise RuntimeError("failed capture")
        finally:
            stream.npu_stream = 88
        assert all(chain.equal(t, s) for t, s in zip(before, region.pools, strict=True))
        assert region.hc.inputs[0].data_ptr() == region.core.data_ptr()
        assert region.result is region.hc.outputs[0]
        assert region.hc.outputs[0].data_ptr() == region.hc.pointers[1]
        self.driver.install_replay(region.ssm)
        # Use the saved HC capture table rather than looking up runtime operands.
        warm, capture = self.rig.lib.descriptors[-2:]
        assert (warm[1], capture[1]) == (70, 80) and warm[0] != capture[0] and warm[2] == capture[2]
        assert capture[2] == tuple(region.hc.pointers)

        def launch(outer):
            assert outer is region and torch.isnan(region.hc.scale).all()
            assert all(torch.isnan(t).all() for t in region.hc.outputs[1:])
            region.hc.scale.copy_(region.hc.weight)
            assert self.rig.lib._combine(4 * region.n, *capture[2], 80) == 0

        region.hc.submit_hc = launch
        self.opened += 1

        def replay():
            region.compute()
            write = bool(region.step[3])
            self.runs.append((region.index, region.n, write))
            if self.fault == ("commit" if write else "dry"):
                region.hc.outputs[2][0, 0] += 1
            if write:
                if self.fault == "async":
                    raise RuntimeError("post-sum failure")
                if self.fault == "prefix":
                    region.ssm.steps[0].column.view(torch.int32)[0, 0, 1] ^= 1
                if self.fault == "scale":
                    region.hc.scale[0] += 1
                if self.fault == "padding":
                    region.hc.padded[-1] = 1

        try:
            yield replay
        finally:
            self.released += 1
            assert self.events == ["open"]

    def start(self):
        super().start()
        self.tail = self.worker._fast_ops[TAIL]
        assert self.tail is self.check.tail and self.tail.reduce is self.parent.reduce
        self.tail.record = self.record_tail

    def gated(self, index, mixed):
        if index not in self.pool:
            return super().gated(index, mixed)
        layer = self.blocks.layers[index].linear_attn
        raw, expected, ref, inputs = self.pool[index]
        n = len(mixed)
        slots = self.slots[:1] if n > 2 else self.slots
        args = inputs(n)
        args[0].add_(mixed[:, :1024] * 0.005)
        # The ordinary page writer gets independent eager native prefixes.
        # The torch rule has a different FP32 reduction order and is checked
        # separately within tolerance by the tail before the first replay.
        target = reference._reference(self.gdn, self.driver, ref, args, slots, self.resume, n > 2)
        got = probe.forward(self.gdn, layer, args, slots, self.resume, fresh=n > 2)
        assert chain.equal(got, target) and torch.equal(raw, expected)
        if self.fault == "core":
            got.add_(1)
        elif self.fault == "core_view":
            got = got.clone()
        elif self.fault == "post_page":
            layer.kv_cache[1][slots[-1]].zero_()
        elif self.fault == "rebind":
            layer.kv_cache = tuple(t.clone() for t in layer.kv_cache)
        elif self.fault == "post_hc":
            self.tail.receipt[0].hc.outputs[1].zero_()
        return got.flatten(1)

    def close(self):
        super().close()
        assert self.gdn._fused_ssm is None and self.tail.closed and self.tail.receipt is None
        assert not self.tail.graphs and all(
            not hasattr(self.blocks.layers[i].linear_attn, "_ri_gdn_tail_910a") for i in self.pool
        )


@pytest.mark.parametrize("mtp,join", [(False, False), (True, False), (True, True)])
def test_30_sites_are_single_graphs_and_keep_the_original_pools(monkeypatch, tmp_path, mtp, join):
    with ExitStack() as stack, torch.inference_mode():
        lab = PagedLab(monkeypatch, stack, tmp_path, mtp=mtp, join=join)
        lab.start()
        prior = None
        for req, prompt in enumerate((3, 5), 1):
            lab.slots = ((2, 5) if req == 1 else (3, 6))[: 1 + int(mtp)]
            for seed, n in enumerate((prompt, 2, 1, 2) if mtp else (prompt, 1, 1, 1)):
                lab.resume = 2 if mtp and seed == 2 else 1
                lab.step(n, req * 100 + seed)
                if mtp:
                    lab.step(n, req * 200 + seed, draft=True)
                assert lab.tail.receipt is None and lab.check.ready is None
                assert all(torch.equal(raw, expected) for raw, expected, _, _ in lab.pool.values())
            _, report = lab.worker.fast_stats_910a()
            replies = [(i, deepcopy(report)) for i in range(8)]
            current = fast.validate_reports(replies, 8, lab.cfg, True, prior, prompt_rows=prompt)
            stats = report[TAIL]
            assert stats["hc_checks"] == stats["replays"] == 180 * req
            assert stats["hc_handoffs"] == stats["calls"] == report[KEY]["gdn_calls"] == 90 * req
            assert stats["second_column"] == (30 * req if mtp else 0)
            assert stats["remaps"] == 30 * (req - 1) and stats["graphs"] == len(lab.tail.graphs) == 30 * (1 + mtp)
            assert report[KEY]["graphs"] == len(lab.check.graphs) + stats["graphs"] == (82 if mtp else 40)
            assert len(lab.runs) == 180 * req and lab.driver.lib.steps == stats["raw_checks"]
            for k in ("hc_handoffs", "hc_checks", "second_column"):
                broken = deepcopy(replies)
                for _, r in broken:
                    r[TAIL][k] += 1
                with pytest.raises(RuntimeError, match="fused GDN tail"):
                    fast.validate_reports(broken, 8, lab.cfg, True, prior, prompt_rows=prompt)
            prior = current
        # One upstream projection and one upstream expert sum per position,
        # not another pair of projections or a second graph for GDN.
        assert lab.upstream_calls == 2 * 8 * (40 + mtp)
        lab.close()


@pytest.mark.parametrize(
    "fault",
    [
        "warmup",
        "capture",
        "dry",
        "commit",
        "scale",
        "prefix",
        "padding",
        "async",
        "core",
        "core_view",
        "post_page",
        "rebind",
        "post_hc",
        "mutate",
        "alias",
        "context",
        "injection",
    ],
)
def test_all_selected_bytes_restored_until_actual_hc_consumer(monkeypatch, tmp_path, fault):
    with ExitStack() as stack:
        lab = PagedLab(monkeypatch, stack, tmp_path)
        lab.start()
        lab.resume = 2
        raw = lab.pool[0][0]
        before = raw.clone()
        lab.fault = fault
        with pytest.raises(RuntimeError, match="Attention bridge|GDN tail"):
            lab.step(1, 323)
        assert torch.equal(raw, before) and lab.tail.receipt is None and lab.tail.closed
        assert lab.check.handoffs == lab.tail.handoffs == lab.parent.checked == 0
        assert len(lab.runs) == (0 if fault in ("capture", "warmup") else 1 if fault == "dry" else 2)
        lab.close()


@pytest.mark.parametrize("projected", [True, False])
def test_close_rolls_back_unconsumed_page(monkeypatch, tmp_path, projected):
    with ExitStack() as stack:
        with torch.inference_mode():
            lab = PagedLab(monkeypatch, stack, tmp_path)
            lab.start()
            raw = lab.pool[0][0]
            before = raw.clone()
            b = lab.blocks.layers[0]
            _, mixed, _ = b.attn_hyper_connection.mix(torch.randn(2, 8192).half())
            actual = lab.gated(0, mixed)
            if projected:
                b.linear_attn.out_proj.forward(actual)
            assert not torch.equal(raw, before)
            with pytest.raises(RuntimeError, match="Incomplete"):
                lab.tail.stats()
        # Worker shutdown happens outside the inference-mode context.
        lab.close()
        assert torch.equal(raw, before)


def test_config_and_partial_install_rejected(monkeypatch, tmp_path):
    with ExitStack() as stack:
        lab = PagedLab(monkeypatch, stack, tmp_path, join=True)
        args = lab.args
        for k, v in dict(
            ri_join_attention=False,
            ri_fused_bridge=None,
            check_fast=False,
            tp_size=4,
            ri_projection=True,
            ri_gdn=True,
            ri_gdn_tail=str(lab.lib_paths[0]),
            ri_pages=str(lab.lib_paths[0]),
            ri_int8_prompt=True,
        ).items():
            with pytest.raises(ValueError):
                fast.configuration(NS(**dict(vars(args), **{k: v})))
        for lib in (args.ri_fused_bridge, *args.ri_int8):
            bad = dict(lab.cfg, ri_fused_gdn_tail=(lib, str(lab.lib_paths[1])))
            with pytest.raises(ValueError, match="distinct"):
                lab.worker.install_fast_910a(bad, True)
        last = lab.blocks.layers[38].linear_attn
        last.use_packed_gdn = True
        with pytest.raises(ValueError, match="Incompatible"):
            lab.start()
        assert lab.events == ["open", "close", "readers"] and lab.hc._hook is None
        assert not hasattr(lab.blocks.layers[0].linear_attn, "_ri_gdn_tail_910a")
        assert "forward" not in vars(lab.blocks.layers[3].self_attn.o_proj)
