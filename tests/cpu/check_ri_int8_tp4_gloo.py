# SPDX-License-Identifier: Apache-2.0
"""Opt-in: two disjoint TP4 replicas under one eight-process Gloo harness.

Use separate control and data groups per replica and different request
lengths. Only the harness uses WORLD to set up and tear down the test.
The local W8A8 operators are CPU doubles, not a device or speed test.
"""

from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_int8_tp4 import NAME, _score, _setup, _start, _stop, fast, live, replica


def _request(s, data, length, seed, previous):
    for step, n in enumerate((length, 1)):
        for j, layer in enumerate(s.layers):
            x, w, ids = live._case(n, seed + j + 100 * step)
            # Distinct, easily checked local shards of a replicated route.
            part = layer.quant_method.apply(layer, x + s.rank, w, ids).routed_out.float()
            dist.all_reduce(part, group=data)
            reference = sum(live._expected(x + k, ids, w).float() for k in range(4))
            torch.testing.assert_close(part, reference, rtol=0, atol=0)
        hidden = part[-1:].half()
        local = s.processor.projection_hook(s.head, hidden, None)
        scores = [torch.empty_like(local) for _ in range(4)]
        dist.all_gather(scores, local, group=data)
        expected = torch.cat([_score(hidden, r) for r in range(4)], dim=1)
        assert expected.shape == (1, 248320) and torch.equal(torch.cat(scores, dim=1), expected)
    reports = [None] * 4
    dist.all_gather_object(reports, s.worker.fast_stats_910a(), group=data)
    return fast.validate_reports(reports, 4, s.cfg, True, previous, prompt_rows=length, output_rows=2)


def _faults(s):
    # While the other group completes another request, force this group to
    # roll back before packing, midway through packing and at both handoffs.
    local = s.rank == 2
    if local:
        s.free = replica.MIN_FREE - 1
    with pytest.raises(RuntimeError, match="free HBM" if local else "Peer rejected.*preflight"):
        _start(s)
    assert not s.calls
    _stop(s)
    s.free = replica.MIN_FREE + s.rank
    s.fault = "factory" if local else None
    with pytest.raises(RuntimeError, match="packing" if local else "Peer rejected.*install"):
        _start(s)
    assert len(s.calls) == (5 if local else 41)
    _stop(s)
    for fault in ("upper", "logits"):
        s.calls.clear()
        s.fault = fault if local else None
        model = _start(s)
        x, w, ids = live._case(5, 41)
        try:
            with pytest.raises(RuntimeError, match="differs" if local else "Peer rejected"):
                if fault == "upper":
                    owner = s.layers[0]
                    owner.quant_method.apply(owner, x, w, ids)
                else:
                    s.processor.projection_hook(s.head, x[-1:], None)
            assert model.graphs[0].closed if fault == "upper" else model.head_replay.closed
            assert model.hooks[0].calls == model.head_hook.calls == 0
        finally:
            _stop(s)
    s.fault = None
    s.calls.clear()


def _worker(global_rank, root):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=120)
    store = dist.FileStore(str(root / "store"), 8)
    store.set_timeout(timeout)
    replica_id, rank = divmod(global_rank, 4)
    with ExitStack() as stack, pytest.MonkeyPatch.context() as patch:
        dist.init_process_group("gloo", store=store, world_size=8, rank=global_rank, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        for i in range(2):
            ranks = list(range(4 * i, 4 * i + 4))
            groups = [dist.new_group(ranks, backend="gloo", timeout=timeout) for _ in range(2)]
            if i == replica_id:
                cpu, data = groups
                stack.callback(dist.destroy_process_group, cpu)
                stack.callback(dist.destroy_process_group, data)
        work = root / str(global_rank)
        work.mkdir()
        devices = ("0,1,2,3", "4,5,6,7")[replica_id]
        s = _setup(patch, work, rank, group=cpu, devices=devices)
        dist.barrier()
        with torch.inference_mode():
            if replica_id == 0:
                _faults(s)
            model = _start(s)
            try:
                lengths = ((3, 16), (5, 7, 5))[replica_id]
                previous = None
                for i, length in enumerate(lengths):
                    previous = _request(s, data, length, replica_id * 1000 + 200 * i, previous)
                stats = previous[rank][NAME]
                assert stats["calls"] == len(lengths) * 80 and stats["head_calls"] == 2 * len(lengths)
                assert stats["prompt_changes"] == len(lengths) - 1 and stats["prompt_graphs"] == 40
                assert stats["last_prompt"] == lengths[-1] and stats["free_before"] == replica.MIN_FREE + rank
            finally:
                _stop(s)
            assert model.closed
        dist.barrier()


def test_two_four_way_engines_with_independent_preflight_and_generation(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)
