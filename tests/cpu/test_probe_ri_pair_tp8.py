# SPDX-License-Identifier: Apache-2.0
"""No NPU: exercise the synthetic two-block driver with checked CPU launches."""

import json
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_live_int8_ri import FakeExperts, _record_guard
from test_ri_joined_bridge import _Moe
from test_ri_pair_int8 import _live, _record
from tools import probe_ri_joined_tp8_910a as joined
from tools import probe_ri_pair_tp8_910a as probe


@pytest.mark.parametrize(
    "ordered,fault",
    [(False, f) for f in (None, "routed", "ssm1", "page", "route", "injection", "peer", "coverage")]
    + [(True, f) for f in (None, "qkvz", "shared", "ssm1", "oracle", "snapshot", "weights", "live")],
)
def test_checked_pair_replays_with_disposable_readers(monkeypatch, ordered, fault):
    _exercise_pair(monkeypatch, ordered, fault)


def _exercise_pair(monkeypatch, ordered, fault, make_driver=None, make_hc_driver=None):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    stream = NS(npu_stream=70)
    npu = NS(
        current_stream=lambda *_: stream, current_device=lambda: None, is_current_stream_capturing=lambda: False
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    ops = (FakeExperts(), FakeExperts())
    for op in ops:
        op.lib, op.stream, op.bank = _Moe(), stream, NS(closed=False)
    monkeypatch.setattr(probe.pair.int8, "_record", _record_guard)
    monkeypatch.setattr(probe.pair.int8.ExpertReplay, "_record", staticmethod(_live))
    readers = []
    regions = []
    sample_type = probe.ordered_pair._Sample
    if fault == "snapshot":
        snapshot = sample_type.snapshot

        def corrupt(sample, hook, before):
            snapshot(sample, hook, before)
            sample.command.ids[0, 0] = 256

        monkeypatch.setattr(sample_type, "snapshot", corrupt)
    if fault == "oracle":
        eager = sample_type.eager
        monkeypatch.setattr(sample_type, "eager", lambda self, x: eager(self, x).add_(1))
    if fault == "live":
        forward = probe._Shared.forward
        monkeypatch.setattr(probe._Shared, "forward", lambda self, x: forward(self, x).add_(0.25))

    @contextmanager
    def record(region):
        regions.append(region)
        readers.extend(b.mlp.experts.routed_experts.quant_method.apply.graph for b in region.blocks)
        if ordered:
            for sample in region.samples:
                assert not sample.products and len(sample.refs) == 18
                cmd = sample.command
                assert sample.expert.oracle.params is not cmd.graph.op.params
                assert sample.expert.oracle.packed is cmd.graph.op.packed
                for name, buf in zip(("xz", "sx", "act", "az", "sa"), cmd.scratch, strict=True):
                    tensors = (getattr(sample.expert.oracle, name), getattr(cmd.graph.op, name), buf)
                    assert len({t.data_ptr() for t in tensors}) == 3
        with _record(stream, region, fault) as replay:
            if driver is not None:
                for sample in region.samples:
                    driver.install_replay(sample.ssm)
                    if hc_driver is not None:
                        for site in sample.hc_sites:
                            hc_driver.install_replay(site)
            count = 0

            def run():
                nonlocal count
                count += 1
                for sample in region.samples:
                    graph = sample.command.graph
                    assert not graph.ids.any() and not graph.weights.any() and not graph.x.any()
                    assert (graph.out == -1024).all()
                replay()
                if driver is not None and count == 2:
                    step = region.samples[1].ssm.steps[-1]
                    if fault == "raw":
                        step.raw[0, 0, 1] = float("nan")
                    if fault == "prefix":
                        step.source[0, 0, 0] += 1
                    if fault == "padding":
                        step.beta[7] = 1
                    if fault == "hc-padding":
                        region.samples[1].hc_sites[0].padded[-1] = 1
                    if fault == "hc-scale":
                        region.samples[0].hc_sites[1].scale[0] += 1
                if fault == "page":
                    region.blocks[0].raw[0, 0] = 12
                if fault == "route":
                    region.blocks[1].mlp.last[0].zero_()
                if fault == "injection":
                    region.blocks[0].attn_hyper_connection.input_mix_weight_down_block_inject.injection.zero_()
                if fault == "weights":
                    module = region.blocks[1].mlp.shared_expert.gate_up_proj
                    module.weight = module.weight.clone()

            yield run

    monkeypatch.setattr(probe.pair.segment, "_record", record)
    hc = load_overlay("models/qwen4_exp/hc_910a.py")
    gdn = load_overlay("attention/gdn_910a.py")
    driver = make_driver(gdn) if make_driver else None
    hc_driver = make_hc_driver(hc) if make_hc_driver else None
    votes = []

    def agree(errors):
        votes.append(errors)
        if fault == "gdn-peer" and len(votes) == 9:
            return {4: ["raw peer mismatch"]}
        if fault == "hc-peer" and len(votes) == 14:
            return {7: ["HC peer mismatch"]}
        return {5: ["isolation"]} if fault == "peer" and len(votes) == 7 else {}

    def verify():
        try:
            return probe.verify(
                hc,
                gdn,
                3,
                ops,
                lambda x: x * 8,
                lambda x: x.mul_(8),
                agree,
                ordered=ordered,
                driver=driver,
                hc_driver=hc_driver,
            )
        finally:
            assert gdn._fused_ssm is None and hc._hook is None

    if fault:
        if fault == "coverage":
            monkeypatch.setattr(probe, "_STEPS", probe._STEPS[:-1])
        pattern = (
            {
                "qkvz": "ri_repeat.*5.qkvz",
                "shared": "ri_repeat.*5.shared",
                "ssm1": "ri_repeat.*5.ssm1",
                "oracle": "eager_ri.*4.routed",
                "snapshot": "Ordered pair staging failed",
                "weights": "weight storage changed",
                "live": "synthetic reference changed.*4.shared",
                "raw": "raw replay mismatch.*block 5: vector or raw output at token 1",
                "prefix": "raw replay mismatch.*block 5: native state at token 0",
                "padding": "raw replay mismatch.*block 5: padded gate at token 1",
                "gdn-peer": "raw replay mismatch.*raw peer mismatch",
                "hc-peer": "HC replay mismatch.*HC peer mismatch",
                "hc-padding": "HC replay mismatch.*5.attn: nonzero injection padding",
                "hc-scale": "HC replay mismatch.*4.mlp: recorded operands",
            }[fault]
            if ordered
            else "isolation|differs from eager|Incomplete two-block"
        )
        with pytest.raises(RuntimeError, match=pattern):
            verify()
        if fault == "snapshot":
            assert not regions and not any(op.lib.calls for op in ops)
            return
    else:
        stats = verify()
        if driver is None:
            assert stats == (probe.ORDERED_EXPECTED if ordered else probe.EXPECTED)
        else:
            assert probe.complete(stats, True, True, hc_driver is not None)
            assert stats["gdn_descriptors"] == 6 and stats["gdn_raw_checks"] == 48
            assert stats["gdn_live_rows"] == 24 and stats["gdn_eager_rows"] == 48
            assert max(stats[k] for k in probe.GDN_ERRORS) < 1e-5
        if ordered:
            assert stats["frozen"] == 0 and stats["internal_checks"] == 576 and stats["eager_experts"] == 32
            assert not any(d["changed"] for d in stats["drift"].values())
        assert stats["routed_checks"] == 32 and stats["replays"] == 16
        assert stats["injection_checks"] == 32
        assert stats["rows"] == 12 and stats["second_column"] == 3 and stats["remaps"] == 6
        assert len(votes) == (120 if hc_driver else 80 if driver else 56) and not any(votes)
        assert all(op.calls == 8 and len(op.lib.calls) == 4 for op in ops)
    assert readers and all(r.closed and r.routes.closed for r in readers)


@pytest.mark.parametrize("rows", [1, 2])
def test_reference_injection_is_an_independent_cpu_copy(rows):
    down = probe._Product(probe._random("cpu", 8), 272)
    merged = down(torch.empty(rows, 8192))
    assert torch.isnan(merged[:, 260:]).all()
    assert down.injection.is_contiguous() and down.injection.storage_offset() == 0
    assert torch.equal(down.injection, merged[:, 256:260])
    merged[:, 256:260].zero_()
    assert down.injection.any()


@pytest.mark.parametrize("flag", ["--check-pair", "--ordered-pair"])
def test_pair_requires_synthetic_mode(monkeypatch, capsys, flag):
    monkeypatch.setattr(torch.multiprocessing, "spawn", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit):
        joined.main([flag, "--model", ".", "--hc", "hc.so", "--int8-moe", "m.so"])
    assert f"{flag} requires" in capsys.readouterr().err


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("fault", [None, "missing", "counts", "extra", "other_mode"])
def test_require_full_pair_coverage_on_all_ranks(tmp_path, ordered, fault):
    expected = probe.ORDERED_EXPECTED if ordered else probe.EXPECTED
    for rank in range(8):
        data = dict(rank=rank, layer=None, graphs=2, checks=10, rows=15, max_abs=0.0001, pair=expected.copy())
        if rank == 6 and fault == "missing":
            del data["pair"]
        if rank == 6 and fault == "counts":
            data["pair"]["route_snapshots"] -= 1
        if rank == 6 and fault == "other_mode":
            data["pair"] = probe.EXPECTED if ordered else probe.ORDERED_EXPECTED
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(data))
    if fault:
        with pytest.raises(RuntimeError, match="Incomplete"):
            joined._collect(tmp_path, None, fault != "extra", ordered and fault != "extra")
    else:
        key = "synthetic_ordered_pair_per_rank" if ordered else "synthetic_pair_per_rank"
        assert joined._collect(tmp_path, None, True, ordered)[key] == expected
