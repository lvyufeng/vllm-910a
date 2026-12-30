# SPDX-License-Identifier: Apache-2.0
"""Opt-in eight-rank CPU check of two TP groups and paged GDN/HC rollback."""

from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_gdn_attention import KEY, TAIL, PagedLab, fast


def _worker(rank, root):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=150)
    store = dist.FileStore(str(root / "store"), 8)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        private = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, private)

        def reduce(x, recorded):
            if recorded:
                x = x.clone()
            dist.all_reduce(x, group=private if recorded else None)
            return x

        def agree(tag):
            tags = [None] * 8
            dist.all_gather_object(tags, tag)
            return {i: value for i, value in enumerate(tags) if value}

        folder = root / str(rank)
        folder.mkdir()
        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
            lab = PagedLab(patch, scope, folder, rank=rank, join=True, reduce=reduce, agree=agree)
            lab.start()
            for step, n in enumerate((3, 2, 1, 2)):
                # Physical page IDs may legitimately differ between ranks.
                first = 2 if rank % 2 else 3
                lab.slots = (first, 5 if step < 3 else 6)
                lab.resume = 2 if step == 2 else 1
                for draft in (False, True):
                    result = lab.step(n, 170 + step, draft=draft)
                    final = torch.cat(result, -1)
                    outputs = [torch.empty_like(final) for _ in range(8)]
                    dist.all_gather(outputs, final)
                    assert all(torch.equal(x, final) for x in outputs)
                assert all(torch.equal(raw, expected) for raw, expected, _, _ in lab.pool.values())
            reports = [None] * 8
            dist.all_gather_object(reports, lab.worker.fast_stats_910a())
            report = fast.validate_reports(reports, 8, lab.cfg, True, prompt_rows=3)[rank]
            assert report[KEY]["handoffs"] == 123 and report[KEY]["graphs"] == 82
            tail = report[TAIL]
            assert tail["hc_checks"] == 180 and tail["hc_handoffs"] == 90
            assert tail["second_column"] == tail["remaps"] == 30
            assert tail["raw_checks"] == 300 and lab.rig.replays == 120
            # 81 sums per step, plus 30 for the read-only GDN pass, and
            # two extra calls per shape for warm-up and simulated recording.
            assert lab.private_calls == 111 * 3 + 81 * 4
            assert lab.upstream_calls == 82 * 4
            before = lab.pool[0][0].clone()
            lab.resume = 2
            if rank == 5:
                lab.fault = "mutate"
            with pytest.raises(RuntimeError, match="Attention bridge consumer"):
                lab.step(1, 177)
            assert lab.private_calls == 659 and lab.upstream_calls == 329
            assert lab.check.handoffs == 123 and lab.tail.handoffs == 90
            assert lab.tail.closed and lab.check.closed and torch.equal(before, lab.pool[0][0])
            lab.close()
        dist.barrier()
        # One rank has a different accepted count, fails the first warm-up,
        # corrupts HC on the writing replay, or damages the returned core.
        for fault, private_calls in (("offset", 0), ("warmup", 1), ("capture", 2), ("commit", 4), ("core", 4)):
            with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
                lab = PagedLab(patch, scope, folder, rank=rank, reduce=reduce, agree=agree)
                lab.start()
                before = lab.pool[0][0].clone()
                lab.resume = 1 if fault == "offset" and rank == 3 else 2
                lab.fault = fault if rank == 3 else None
                with pytest.raises(RuntimeError, match="GDN tail|Attention bridge"):
                    lab.step(1, 193)
                assert lab.private_calls == private_calls and lab.upstream_calls == int(fault != "offset")
                assert lab.tail.closed and lab.tail.handoffs == 0 and not lab.parent.checked
                assert torch.equal(before, lab.pool[0][0])
                lab.close()
            dist.barrier()


def test_eight_ranks_restore_selected_pages_after_handoff_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)
