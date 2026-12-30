# SPDX-License-Identifier: Apache-2.0
"""Explicit CPU collectives for the checked masked TBE worker adapter."""

import shutil
import sys
from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_tbe_fa import KEY, Worker


def _worker(rank, root, size):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=120)
    store = dist.FileStore(str(root / "store"), size)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=size, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        control = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, control)
        folder = root / str(rank)
        folder.mkdir()
        with pytest.MonkeyPatch.context() as patch, torch.inference_mode():
            lab = Worker(patch, folder, size=size, draft=size == 8, rank=rank, group=control)
            lab.start()
            stack.callback(lab.worker.release_fast_910a)
            previous = None
            for request, prompt in enumerate((3, 16, 3), 1):
                reports = [None] * size
                dist.all_gather_object(reports, lab.run(prompt))
                previous = lab.validate(reports, previous, prompt)
                row = previous[rank][KEY]
                assert row["calls"] == row["verify_calls"] == row["replays"] == (33 if size == 8 else 30) * request
                assert row["graphs"] == 1 and lab.events.count("capture") == 1
                assert row["draft_calls"] == (3 * request if size == 8 else 0)
            # A local error before the next TP projection must stop *all*
            # ranks, including those whose numerical comparisons succeeded.
            lab.call(0, 3, 3)
            if rank == size - 1:
                if size == 8:
                    lab.fault = "lse"
                else:
                    lab.stream.npu_stream = 113
            with pytest.raises(RuntimeError, match="Masked FA replay"):
                lab.call(1, 3, 3)
            assert lab.sites.failed and (lab.out == -87).all()
            with pytest.raises(RuntimeError, match="incomplete"):
                lab.worker.fast_stats_910a()
            lab.close()
            assert lab.events[-1] == "destroy"
        dist.barrier()


@pytest.mark.skipif(not sys.platform.startswith("linux") or not shutil.which("cc"), reason="Linux host C compiler")
@pytest.mark.parametrize("size", [4, 8])
def test_dense_attention_worker_collective_refusal(tmp_path, monkeypatch, size):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path, size), nprocs=size, join=True)
