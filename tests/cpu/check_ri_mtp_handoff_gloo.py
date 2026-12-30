# SPDX-License-Identifier: Apache-2.0
"""Opt-in TP8 loopback: upstream, private target and private draft groups.

Run with python -m pytest -q tests/cpu/check_ri_mtp_handoff_gloo.py.
No real NPU, model, HCCL or ACL commands are used.
"""

from contextlib import ExitStack
from datetime import timedelta
from functools import partial

import pytest
import torch
import torch.distributed as dist
from test_ri_mtp_handoff import METRICS, OUTPUT, PROMPT, Trial, fast


def _worker(rank, root):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=120)
    store = dist.FileStore(str(root / "store"), 8)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        pair = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, pair)
        suffix = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, suffix)

        def reduce(group, x):
            if group is not None:
                x = x.clone()
            dist.all_reduce(x, group=group)
            return x

        def agree(tag):
            tags = [None] * 8
            dist.all_gather_object(tags, tag)
            return {i: t for i, t in enumerate(tags) if t}

        folder = root / str(rank)
        folder.mkdir()
        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope:
            trial = Trial(
                patch,
                scope,
                folder,
                rank,
                agree=agree,
                live=partial(reduce, None),
                pair_sum=partial(reduce, pair),
                draft_sum=partial(reduce, suffix),
            )
            # Reject a local preflight before the next domain's setup broadcast.
            if rank == 4:
                trial.lab.blocks[0].use_sequence_parallel = True
            with pytest.raises((RuntimeError, ValueError), match="peer rejected pair|without PLE or SP"):
                trial.start()
            assert trial.events == ["pair", "close pair", "readers"]
            assert all("forward" not in vars(block) for block in trial.lab.blocks)
            trial.events.clear()
            trial.lab.blocks[0].use_sequence_parallel = False
            trial.start()
            previous = None
            for prompt in (PROMPT, [2, 0, 1, 2]):
                reports = [None] * 8
                with torch.inference_mode():
                    local = trial.run(prompt)
                dist.all_gather_object(reports, local)
                previous = fast.validate_reports(
                    reports,
                    8,
                    trial.cfg,
                    True,
                    previous,
                    prompt_rows=len(prompt),
                    output_rows=len(OUTPUT),
                    metrics=METRICS,
                )
            # Each of 8 decode steps uses two private references and two
            # replays. Simulation issues two extra passes per new shape.
            assert trial.lab.private_calls == 144 and trial.private == 72
            assert trial.lab.live_calls == 40 and trial.upstream == 20
            assert trial.lab.replays == trial.rig.replays == 16
            # A stale shift on just one rank must stop all eight before even
            # the draft projection sum. The target prefill still ran normally.
            with torch.inference_mode(), pytest.raises(RuntimeError, match="MTP handoff predictor"):
                trial.step(PROMPT, [3], 4, fault="shift" if rank == 5 else None)
            assert trial.lab.live_calls == 44 and trial.upstream == 20
            assert trial.lab.private_calls == 144 and trial.private == 72
            trial.closed()
        assert trial.lab.bank.closed and trial.bank.closed
        dist.barrier()


def test_handoff_across_three_domains(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)
