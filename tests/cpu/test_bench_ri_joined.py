# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the fixed-input TP8 protocol; no CPU latency is reported."""

import json
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch
from test_live_int8_ri import FakeExperts, _record_guard
from test_probe_ri_joined_tp8 import options  # noqa: F401
from test_ri_joined_bridge import _Moe, lab  # noqa: F401
from test_ri_native_bridge import rig as native_rig  # noqa: F401
from tools import bench_ri_joined_910a as bench
from tools import probe_fused_hc_910a as hc
from tools import probe_ri_joined_tp8_910a as probe
from tools import ri_int8_910a as int8


class _Trace:
    """A clock counting only submissions and execution-stream fences."""

    def __init__(self):
        self.events = []
        self.segments = []
        self.timed = False
        self.barriers = 0
        self.warm = []

    def barrier(self):
        assert not self.timed
        self.barriers += 1
        self.events = []

    def sync(self):
        if self.timed:
            self.events.append("sync")

    def now(self):
        if not self.timed:
            assert self.barriers == len(self.segments) + 1
            self.timed = True
            return 1000
        self.timed = False
        self.segments.append(self.events)
        return 1000 + 100 * len(self.events)

    def submit(self, label):
        if self.timed:
            self.events.append(label)
        else:
            self.warm.append(label)


def _exercise(rig, monkeypatch, fault):
    trace = _Trace()
    monkeypatch.setattr(hc, "_modules", lambda: (rig.mod, rig.mod.hc_910a))
    monkeypatch.setattr(int8, "_record", _record_guard)
    monkeypatch.setattr(bench, "time", NS(perf_counter_ns=trace.now))
    monkeypatch.setattr(bench, "_barrier", lambda device: trace.barrier)
    rig.stream.synchronize = trace.sync
    op = FakeExperts()
    op.lib, op.stream = rig.moe, rig.stream
    opened, closed, votes, reductions = [], [], [], []

    def agree(errors):
        assert not trace.timed
        votes.append(errors)
        return {7: ["peer"]} if fault == "peer" and trace.segments else {}

    def reduce(x):
        assert not trace.timed
        reductions.append(x.data_ptr())
        return x * 8

    @contextmanager
    def record(region):
        first = isinstance(region, bench._First)
        second = isinstance(region, bench._Tail)
        r = region.tail if first else region
        name = "first" if first else "second" if second else "joined"
        opened.append((r.n, name))
        region.execution = NS(npu_stream=88)
        region.compute()
        region.capture_stream = NS(npu_stream=95)
        rig.stream.npu_stream = 95
        try:
            region.compute()
        finally:
            rig.stream.npu_stream = 88
        expert = tuple(r.expert.pointers)
        hc_args = tuple(r.pointers)

        def replay():
            assert rig.stream.npu_stream == 88
            trace.submit(name)
            if not second:
                _Moe.compute(expert, r.n)
                torch.add(r.inputs[0], r.graph.out, out=r.local)
            if not first:
                r.outputs[0].copy_(r.local * 8)
                r.scale.copy_(r.weight)
                assert rig.lib._combine(4 * r.n, *hc_args, 95) == 0
                rig.lib.records.clear()
            if fault == "route" and name == "joined":
                r.graph.ids.zero_()
            if fault == "split" and second:
                r.outputs[1].zero_()
            if trace.timed and second and fault == "late":
                r.outputs[2].zero_()
            if trace.timed and second and fault == "input":
                r.inputs[1].zero_()

        try:
            yield replay
        finally:
            closed.append((r.n, name))

    monkeypatch.setattr(probe.decode, "_record", record)
    comparison = bench.Comparison(op.device, agree)
    try:
        result = probe._check_joined(op, rig.path, 5, reduce, lambda x, *_: x.mul_(8), agree, comparison=comparison)
    finally:
        assert closed == opened[::-1] and not trace.timed
        if fault in ("route", "split"):
            assert not trace.barriers
        if fault in ("late", "peer", "input"):
            assert len(trace.segments) == 1
    assert opened == [(n, label) for n in (1, 2) for label in ("joined", "first", "second")]
    assert len(reductions) == 8 and len(votes) == 218 and not any(votes)
    assert len(rig.moe.calls) == 8 and len(rig.lib.descriptors) == 8
    assert trace.warm.count("joined") == 10 + 48
    assert trace.warm.count("second") == 10 + 48
    assert trace.warm.count("first") == 2 + 10 + 48
    for paths in comparison.paths.values():
        tail, whole = paths["split"][0], paths["joined"][0]
        assert tail.graph is whole.graph and tail.reduce is whole.reduce
        assert tail.expert.graph.packed is whole.expert.graph.packed
        assert not {t.data_ptr() for t in tail.expert.scratch} & {t.data_ptr() for t in whole.expert.scratch}
        assert not {t.data_ptr() for t in (tail.local, *tail.outputs)} & {
            t.data_ptr() for t in (whole.local, *whole.outputs)
        }
    return result, trace


@pytest.mark.parametrize("fault", [None, "route", "split", "late", "input", "peer"])
def test_exact_six_graph_replay_with_synthetic_clock(lab, monkeypatch, fault):  # noqa: F811
    if fault:
        with pytest.raises(RuntimeError, match="comparison failed|differs from the original"):
            _exercise(lab, monkeypatch, fault)
        return
    report, trace = _exercise(lab, monkeypatch, None)
    assert report["checks"] == 10 and report["graphs"] == 2
    assert trace.barriers == len(trace.segments) == len(report["timings"]) == 192
    for j, (sample, events) in enumerate(zip(report["timings"], trace.segments, strict=True)):
        n, fence, index, label, ns = sample
        assert n == 1 + j // 96 and fence == (1 if j % 96 < 48 else 32)
        assert index == j % 48 and label == ("split" if "ABBABAAB"[j % 8] == "A" else "joined")
        calls = ["first", "second"] if label == "split" else ["joined"]
        assert events == ((calls + ["sync"]) * 32 if fence == 1 else calls * 32 + ["sync"])
        assert ns == 100 * len(events)


def _rank(rank):
    # The slow rank changes each segment. Taking a per-rank median first
    # would erase every slow sample and invert the comparison.
    rows = []
    for n in (1, 2):
        for fence in (1, 32):
            for i, letter in enumerate("ABBABAAB" * 6):
                label = "split" if letter == "A" else "joined"
                us = 20 if letter == "A" else 25
                if i % 8 == rank:
                    us = 100 if letter == "A" else 80
                    if i == 0 and letter == "A":
                        us = 1000
                rows.append([n, fence, i, label, us * 32_000])
    return rows


def test_max_rank_first_and_no_outlier_removal():
    ranks = [_rank(i) for i in range(8)]
    report = bench.summarize(ranks)
    assert report["scope"] == "fixed_input_replay_only"
    assert report["split_graphs_per_rank"] == 4 and report["joined_graphs_per_rank"] == 2
    assert report["segments_per_rank"] == 192 and report["checked_inputs_per_variant"] == 10
    assert report["warmup_per_shape_variant"] == 24 and report["groups"] == 12
    assert report["iterations_per_segment"] == 32 and len(report["conditions"]) == 4
    for row in report["conditions"]:
        assert row["split"]["median_us"] == row["split"]["p90_us"] == 100
        assert row["split"]["samples_us"] == [1000] + [100] * 23
        assert row["joined"]["samples_us"] == [80] * 24
        assert row["split"]["max_us"] == 1000
        assert row["reduction_pct"] == pytest.approx(20)
        assert row["paired_median_saving_us"] == 20 and row["joined_wins"] == 12
    for samples in ranks:
        for sample in samples:
            sample[-1] = 32_000 * (10 if sample[-2] == "split" else 15)
    slow = bench.summarize(ranks)["conditions"][0]
    assert slow["reduction_pct"] == -50 and slow["joined_wins"] == 0


@pytest.mark.parametrize(
    "fault", ["rank", "empty", "bad_row", "aliased_index", "order", "zero", "negative", "nan", "bool", "overflow"]
)
def test_reject_partial_or_mismatched_rank_data(fault):
    ranks = [_rank(i) for i in range(8)]
    if fault == "rank":
        ranks.pop()
    elif fault == "empty":
        ranks[4] = None
    elif fault == "bad_row":
        ranks[3][8].pop()
    elif fault == "aliased_index":
        ranks[5][49][2] = True
    elif fault == "order":
        ranks[7][48], ranks[7][49] = ranks[7][49], ranks[7][48]
    else:
        ranks[2][150][-1] = {"zero": 0, "negative": -1, "nan": float("nan"), "bool": True, "overflow": 2**63}[fault]
    with pytest.raises(RuntimeError, match="TP8 timing"):
        bench.summarize(ranks)


@pytest.mark.parametrize("fault", [None, "local", "missing", "pair", "failure", "unexpected"])
def test_cli_keeps_shard_provenance_and_publishes_after_exit(options, monkeypatch, capsys, tmp_path, fault):  # noqa: F811
    source = ["--synthetic"]
    if fault == "local":
        source = ["--model", str(tmp_path), "--layer", "4"]
        monkeypatch.setattr(probe, "_checkpoint", lambda root, layer: (root, layer))
    if fault != "unexpected":
        options.append("--time-joined")
    if fault == "pair":
        options.append("--check-pair")

    def spawn(fn, args, nprocs, join):
        assert fault != "pair" and nprocs == 8 and join and fn is probe._worker
        directory, cfg = args
        assert cfg.time_joined == (fault != "unexpected")
        for rank in range(8):
            result = dict(rank=rank, layer=cfg.layer, checks=10, graphs=2, rows=15, max_abs=0.001)
            if fault != "missing" or rank != 4:
                result["timings"] = _rank(rank)
            (directory / f"rank-{rank}.json").write_text(json.dumps(result))
        if fault == "failure":
            raise RuntimeError("worker teardown")

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    if fault not in (None, "local"):
        with pytest.raises(SystemExit if fault == "pair" else RuntimeError):
            probe.main(options + source)
        assert "RI_JOINED_TP8_OK" not in capsys.readouterr().out
    else:
        probe.main(options + source)
        tag, body = capsys.readouterr().out.split(" ", 1)
        report = json.loads(body)
        assert tag == "RI_JOINED_TP8_OK" and len(report["fragment_timing"]["conditions"]) == 4
        assert report["routed"] == ("local_shards" if fault == "local" else "synthetic")
        assert report["layer"] == (4 if fault == "local" else None)
        assert report["shared_and_hc"] == "synthetic"
