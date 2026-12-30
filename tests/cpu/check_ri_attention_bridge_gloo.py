# SPDX-License-Identifier: Apache-2.0
"""Opt-in loopback test of alternating attention and expert sums (not HCCL)."""

from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_attention_bridge import KEY, Lab, fast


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
            lab = Lab(patch, scope, folder, rank=rank, join=True, reduce=reduce, agree=agree)
            lab.start()
            prior = None
            for step, prompt in enumerate((3, 4), 1):
                for n in (prompt, 2, 1):
                    for draft in (False, True):
                        result = lab.step(n, step * 10 + n, draft=draft)
                        final = torch.cat(result, -1)
                        outputs = [torch.empty_like(final) for _ in range(8)]
                        dist.all_gather(outputs, final)
                        assert all(torch.equal(x, final) for x in outputs)
                reports = [None] * 8
                dist.all_gather_object(reports, lab.worker.fast_stats_910a())
                prior = fast.validate_reports(reports, 8, lab.cfg, True, prior, prompt_rows=prompt)
                stats = prior[rank][KEY]
                assert stats["handoffs"] == 82 * step and stats["graphs"] == 82
                assert stats["gdn_calls"] == 60 * step and stats["qsa_calls"] == 22 * step
                # Each decode pass has 41 attention sums and 40 bridged
                # expert sums. Two extra passes per new shape emulate the
                # warm-up and recording submissions on the CPU.
                assert lab.private_calls == 81 * (4 + 2 * step)
                assert lab.upstream_calls == 82 * 3 * step
            assert lab.rig.replays == 160 and lab.opened == 82
            # Only rank 5 corrupts the checked sum after the projection has
            # returned, without changing the storage pointer. All ranks stop
            # before the first layer's MLP and no one credits this handoff.
            if rank == 5:
                lab.fault = "mutate"
            with pytest.raises(RuntimeError, match="Attention bridge consumer"):
                lab.step(1, 52)
            assert lab.private_calls == 649 and lab.upstream_calls == 493
            assert lab.check.handoffs == 164 and lab.check.closed
            lab.close()
        dist.barrier()


def test_two_domains_for_both_attention_and_experts(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)
