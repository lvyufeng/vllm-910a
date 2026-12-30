# SPDX-License-Identifier: Apache-2.0
"""Opt-in two-group CPU check: python -m pytest -q tests/cpu/check_ri_fused_tail_gloo.py.

Use real loopback collectives but simulate the native launches and graph.
"""

from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from helpers import load_overlay
from test_ri_fused_tail import Lab, Native, _op, probe


def _reject(rank, reduce, live, agree, fault):
    # A valid but different accepted count on one rank must be rejected
    # before even the first collective. Other faults happen after a sum.
    gdn = load_overlay("attention/gdn_910a.py")
    raw, layer, _, _, inputs = probe.pages._case(8, True, True, torch.float16, "cpu", seed=770 + rank)
    layer.out_proj = probe._Projection(rank, "cpu", live)
    before = raw.clone()

    def corrupt(region):
        if rank != 3 or bool(region.step[3]) != (fault != "dry"):
            return
        if fault == "dry":
            region.ssm.steps[0].raw.view(torch.int32)[0, 0, 0] ^= 1
        elif fault == "commit":
            region.pools[1][5].zero_()
        elif fault == "deferred":
            raise RuntimeError("failure after collective")

    with pytest.MonkeyPatch.context() as patch, ExitStack() as stack:
        lab = Lab(patch, gdn)
        lab.fault = corrupt
        op = _op(lab, reduce, agree)
        op.install(stack, [layer])
        resume = 1 if fault == "offset" and rank == 3 else 2
        with pytest.raises(RuntimeError, match="staging failed" if fault == "offset" else "mismatch publish"):
            probe.pages.forward(gdn, layer, inputs(2), (2, 5), resume)
        assert torch.equal(raw, before) and op.closed and not op.calls and op.pending is None
        assert lab.closed == lab.opened == int(fault != "offset")
        assert len(lab.runs) == {"offset": 0, "dry": 1, "commit": 2, "deferred": 2}[fault]
    dist.barrier()


def _worker(rank, path):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    store = dist.FileStore(path, 8)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        group = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, group)
        counts = dict(votes=0, live=0, private=0)

        def agree(msg):
            counts["votes"] += 1
            return probe.tp8._vote(store, counts["votes"], rank, msg)

        def live(t):
            counts["live"] += 1
            return probe.tp8._eager(t)

        def reduce(t):
            counts["private"] += 1
            out = t.clone()
            dist.all_reduce(out, group=group)
            return out

        gdn = load_overlay("attention/gdn_910a.py")
        for case in probe._CASES.values():
            with pytest.MonkeyPatch.context() as patch:
                lab = Lab(patch, gdn)
                probe._case(gdn, Native, lab.driver, rank, "cpu", reduce, live, agree, *case, record=lab.record)
                assert lab.opened == lab.closed == 1 + int(case[0])
        # CPU replay resubmits its private collective on each simulated run.
        assert counts == dict(votes=464, live=64, private=24 + 112)
        for fault in ("offset", "dry", "commit", "deferred"):
            _reject(rank, reduce, live, agree, fault)
        assert counts == dict(votes=464 + 1 + 4 + 6 + 6, live=67, private=136 + 3 + 4 + 4)


def test_eight_ranks_keep_or_restore_all_selected_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path / "store"),), nprocs=8, join=True)
