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


@pytest.mark.parametrize("fault", [None, "routed", "ssm1", "page", "route", "injection", "peer", "coverage"])
def test_checked_pair_replays_with_disposable_readers(monkeypatch, fault):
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

    @contextmanager
    def record(region):
        readers.extend(b.mlp.experts.routed_experts.quant_method.apply.graph for b in region.blocks)
        with _record(stream, region, fault) as replay:

            def run():
                for sample in region.samples:
                    graph = sample.command.graph
                    assert not graph.ids.any() and not graph.weights.any() and not graph.x.any()
                    assert (graph.out == -1024).all()
                replay()
                if fault == "page":
                    region.blocks[0].raw[0, 0] = 12
                if fault == "route":
                    region.blocks[1].mlp.last[0].zero_()
                if fault == "injection":
                    region.blocks[0].attn_hyper_connection.input_mix_weight_down_block_inject.injection.zero_()

            yield run

    monkeypatch.setattr(probe.pair.segment, "_record", record)
    hc = load_overlay("models/qwen4_exp/hc_910a.py")
    gdn = load_overlay("attention/gdn_910a.py")
    votes = []

    def agree(errors):
        votes.append(errors)
        return {5: ["isolation"]} if fault == "peer" and len(votes) == 7 else {}

    def verify():
        return probe.verify(hc, gdn, 3, ops, lambda x: x * 8, lambda x: x.mul_(8), agree)

    if fault:
        if fault == "coverage":
            monkeypatch.setattr(probe, "_STEPS", probe._STEPS[:-1])
        with pytest.raises(RuntimeError, match="isolation|differs from eager|Incomplete two-block"):
            verify()
    else:
        stats = verify()
        assert stats == probe.EXPECTED
        assert stats["routed_checks"] == 32 and stats["replays"] == 16
        assert stats["injection_checks"] == 32
        assert stats["rows"] == 12 and stats["second_column"] == 3 and stats["remaps"] == 6
        assert len(votes) == 56 and not any(votes)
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


def test_pair_requires_synthetic_mode(monkeypatch, capsys):
    monkeypatch.setattr(torch.multiprocessing, "spawn", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit):
        joined.main(["--check-pair", "--model", ".", "--hc", "hc.so", "--int8-moe", "m.so"])
    assert "--check-pair requires --synthetic" in capsys.readouterr().err


@pytest.mark.parametrize("fault", [None, "missing", "counts", "extra"])
def test_require_full_pair_coverage_on_all_ranks(tmp_path, fault):
    for rank in range(8):
        data = dict(rank=rank, layer=None, graphs=2, checks=10, rows=15, max_abs=0.0001, pair=probe.EXPECTED.copy())
        if rank == 6 and fault == "missing":
            del data["pair"]
        if rank == 6 and fault == "counts":
            data["pair"]["route_snapshots"] -= 1
        (tmp_path / f"rank-{rank}.json").write_text(json.dumps(data))
    if fault:
        with pytest.raises(RuntimeError, match="Incomplete"):
            joined._collect(tmp_path, None, fault != "extra")
    else:
        assert joined._collect(tmp_path, None, True)["synthetic_pair_per_rank"] == probe.EXPECTED
