# SPDX-License-Identifier: Apache-2.0
"""Explicit eight-process control for freezing and reusing two joined paths."""

from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_warm import WARM, RepeatLab, assert_same, corrupt_route


def _check_paged(rank, folder, reduce, gather, agree):
    from test_ri_warm_pages import TAIL, WarmPages

    for fault in ("history", "prefix", "post_hc"):
        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
            lab = WarmPages(patch, scope, folder, rank=rank, reduce=reduce, agree=agree)
            lab.start()
            first = lab.run()
            before = lab.validate(gather(lab.worker.fast_stats_910a()))
            assert lab.private_calls == 546 and lab.upstream_calls == 246
            lab.schedule(2)
            assert_same(first, lab.run())
            current = lab.validate(gather(lab.worker.fast_stats_910a()), before)
            assert [v[TAIL]["remaps"] for _, v in sorted(current.items())] == [30, 0] * 4
            assert current[rank][WARM]["page_reuses"] == 60
            assert lab.private_calls == 708 and lab.upstream_calls == 330
            assert lab.tail.handoffs == 120 and lab.driver.lib.steps == 270
            lab.schedule(3)
            for n, seed in ((3, 100), (2, 110)):
                lab.step(n, seed)
                lab.step(n, seed + 1, draft=True)
            if rank == 5:
                lab.fault = fault
                if fault == "history":
                    lab.blocks.layers[0].linear_attn.kv_cache[1][lab.slots[1]].zero_()
            pool = lab.pool[0][0].clone()
            private, normal = lab.private_calls, lab.upstream_calls
            with pytest.raises(RuntimeError, match="Attention bridge"):
                lab.step(1, 120)
            # Stale history fails *before* the sum. Deferred FP32 or HC
            # damage fails after it but before expert dispatch on every rank.
            assert lab.private_calls == private + int(fault != "history") and lab.upstream_calls == normal
            assert lab.tail.handoffs == 150 and lab.check.closed and lab.tail.receipt is None
            assert torch.equal(lab.pool[0][0], pool)
            lab.close()
        dist.barrier()


def _worker(rank, root, paged=False):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=120)
    store = dist.FileStore(str(root / "store"), 8)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        private = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, private)
        control = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, control)
        folder = root / str(rank)
        folder.mkdir()

        def reduce(x, recorded):
            out = x.clone() if recorded else x
            dist.all_reduce(out, group=private if recorded else None)
            return out

        def gather(local):
            items = [None] * 8
            dist.all_gather_object(items, local, group=control)
            return items

        def agree(tag):
            return {i: item for i, item in enumerate(gather(tag)) if item}

        if paged:
            return _check_paged(rank, folder, reduce, gather, agree)

        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
            lab = RepeatLab(patch, scope, folder, rank=rank, reduce=reduce, agree=agree)
            lab.start()
            gate = lab.worker._fast_ops[WARM]
            previous = None
            for request in range(1, 5):
                if request > 1:
                    assert lab.worker.arm_ri_reuse_910a(request) == rank
                outputs = lab.run()
                if request == 1:
                    first = outputs
                    for x in first:
                        peers = [torch.empty_like(x) for _ in range(8)]
                        dist.all_gather(peers, x)
                        assert all(torch.equal(x, peer) for peer in peers)
                else:
                    assert_same(first, outputs)
                previous = lab.validate(gather(lab.worker.fast_stats_910a()), previous)
                # The 82 prompt sums and two PLE predecessors are still eager.
                # The 82 attention + 80 expert sums are now private only.
                assert lab.upstream_calls == 246 + (request - 1) * 84
                assert lab.private_calls == 486 + (request - 1) * 162
                assert gate.route_matches == 123 * (request - 1)
                assert lab.check.checked == 82 and lab.parent.checked == 80
                assert lab.rig.replays == request * 80
            lab.worker.arm_ri_reuse_910a(5)
            lab.step(3, 100)
            lab.step(3, 101, draft=True)
            before = lab.upstream_calls, lab.private_calls
            if rank == 6:
                # A legal ID change in target layer 1, not a bounds failure.
                corrupt_route(patch, "route")
            with pytest.raises(RuntimeError, match="Attention bridge reader"):
                lab.step(2, 110)
            # Only both attention projections and the PLE predecessor ran.
            assert lab.private_calls == before[1] + 2 and lab.upstream_calls == before[0] + 1
            assert gate.replays == 240 and lab.check.closed
            with pytest.raises(RuntimeError):
                lab.worker.fast_stats_910a()
            lab.close()
            assert not gate.routes and not gate.hooks
        dist.barrier()


def test_tp8_qualified_replay_stops_before_bad_expert_sum(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)


def test_tp8_paged_reuse_restores_all_ranks(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path, True), nprocs=8, join=True)
