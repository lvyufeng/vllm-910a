# SPDX-License-Identifier: Apache-2.0
"""Opt-in TP8 loopback check. CPU simulations replace native kernels and ACL only.

Run with python -m pytest -q tests/cpu/check_ri_native_pair_gloo.py.
Each rank builds two full-sized local projection plans; not a default CPU test.
"""

from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_native_bridge import make_rig
from test_ri_native_pair import Lab


def _worker(rank, root):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=120)
    store = dist.FileStore(str(root / "store"), 8)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        private = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, private)

        def reduce(x):
            out = x.clone()
            dist.all_reduce(out, group=private)
            return out

        def live(x):
            dist.all_reduce(x)
            return x

        def agree(data):
            # Match the worker's CPU-group vote, including nonempty tags.
            messages = [None] * 8
            dist.all_gather_object(messages, data)
            return {i: msg for i, msg in enumerate(messages) if msg}

        folder = root / str(rank)
        folder.mkdir()
        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope:
            lab = Lab(patch, scope, make_rig(patch, folder), rank, agree=agree, live_sum=live, private_sum=reduce)
            lab.start()
            lab.step(3, fresh=True)
            for n, resume, swap in ((2, 1, False), (1, 2, False), (2, 1, True), (1, 2, True)):
                lab.step(n, resume, swap=swap)
                region = lab.check.graphs[n][0]
                for name in ("attention", "mlp", "core"):
                    value = region.outputs[1][region.labels.index(name)]
                    rows = [torch.empty_like(value) for _ in range(8)]
                    dist.all_gather(rows, value)
                    if name == "core":
                        assert all(not torch.equal(x, y) for i, x in enumerate(rows) for y in rows[:i])
                    else:
                        assert all(torch.equal(x, rows[0]) for x in rows)
            stats = lab.check.stats()
            assert stats["calls"] == 4 and stats["rows"] == 6 and stats["second_column"] == 2
            assert stats["hc_replay_checks"] == 32 and stats["gdn_raw_checks"] == 24
            assert stats["isolation_checks"] == 8 and stats["route_snapshots"] == 8
            assert lab.live_calls == 20 and lab.private_calls == 80
            # Only rank 3 corrupts the first FP32 prefix. It may be invisible
            # in the stored FP16 column; no rank may submit a second replay.
            if rank == 3:
                lab.fault = "prefix"
            with pytest.raises(RuntimeError, match=r"replay failed: \{3: .*native state at token 0"):
                lab.step(2, swap=True)
            assert lab.live_calls == 24 and lab.private_calls == 92
            assert lab.check.calls == 4 and lab.replays == 9
        assert lab.opened == lab.closed == 2 and lab.bank.closed
        dist.barrier()


def test_two_domains_stop_on_one_rank_before_next_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)
