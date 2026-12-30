# SPDX-License-Identifier: Apache-2.0
"""Opt-in eight-process CPU check. No NPU, native W8A8 or ACL recording.

Run explicitly with python -m pytest -q tests/cpu/check_ri_draft_gloo.py.
Keep this out of default collection: it requires eight local processes, two
loopback Gloo groups and more memory than the single-process CPU suite.
"""

from contextlib import ExitStack
from datetime import timedelta
from functools import partial

import pytest
import torch
import torch.distributed as dist
from helpers import load_overlay
from test_ri_draft_int8 import _record, _rig
from tools import probe_ri_draft_tp8_910a as probe
from tools import probe_ri_joined_tp8_910a as joined


def _gather(values):
    flat = torch.cat([t.flatten() for t in values]).view(torch.uint8)
    ranks = [torch.empty_like(flat) for _ in range(8)]
    dist.all_gather(ranks, flat)
    return ranks


def _trial(rank, hc, group, agree, *, fault):
    with pytest.MonkeyPatch.context() as patch:
        lab = _rig(patch)
        patch.setattr(probe.suffix, "_record", partial(_record, lab))
        totals = dict(live=0, private=0, votes=0, comparisons=0)

        def live(x):
            totals["live"] += 1
            return joined._eager(x)

        def reduce(x):
            totals["private"] += 1
            result = x.clone()
            dist.all_reduce(result, group=group)
            return result

        def vote(errors):
            totals["votes"] += 1
            return agree(errors)

        original = probe._step

        def step(check, draw, replicated, n):
            count = original(check, draw, replicated, n)
            if n <= 2:
                region = check.graphs[n][0]
                # The first seven boundaries are replicated. Sharded QSA
                # inputs and local expert sums must not be rank-zero copies.
                rows = _gather(region.outputs[0][:7])
                assert all(torch.equal(t, rows[0]) for t in rows)
                for shard in (region.inputs[0], region.outputs[0][-1]):
                    shards = _gather([shard])
                    assert all(not torch.equal(t, u) for i, t in enumerate(shards) for u in shards[:i])
                totals["comparisons"] += 1
            return count

        patch.setattr(probe, "_step", step)
        if fault:
            # Corrupt just one rank after the first replay. All eight must
            # stop before the second replay and its two private collectives.
            if rank == 5:
                lab.fault = "private-route"
            with pytest.raises(RuntimeError, match=r"Private INT8 draft check failed: \{5: .*private route"):
                probe.verify(hc, rank, lab.op, reduce, live, vote)
            assert totals == dict(live=4, private=10, votes=4, comparisons=0)
            assert lab.opened == lab.released == lab.replays == 1
        else:
            assert probe.verify(hc, rank, lab.op, reduce, live, vote) == probe.EXPECTED
            # CPU replays resubmit the two private sums through Python.
            assert totals == dict(live=14, private=56, votes=37, comparisons=6)
            assert lab.opened == lab.released == 2 and lab.replays == 12


def _worker(rank, path):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    store = dist.FileStore(path, 8)
    store.set_timeout(timeout)
    votes = 0

    def agree(errors):
        nonlocal votes
        votes += 1
        return joined._vote(store, votes, rank, errors)

    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        group = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, group)
        hc = load_overlay("models/qwen4_exp/hc_910a.py")
        for fault in (False, True):
            _trial(rank, hc, group, agree, fault=fault)
        assert votes == 41
        dist.barrier()


def test_two_loopback_groups_and_one_bad_rank(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path / "store"),), nprocs=8, join=True)
