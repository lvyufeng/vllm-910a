# SPDX-License-Identifier: Apache-2.0
"""Opt-in TP8 loopback: fixed expert prompts, joined decoding and route failures."""

import gc
from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_fixed_chain import BRIDGE, KEY, TAIL, FixedLab, dispatch, fast, prompt


def _worker(rank, root):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=180)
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
            if recorded:
                x = x.clone()
            dist.all_reduce(x, group=private if recorded else None)
            return x

        def agree(tag):
            # The GDN, HC and route votes share the same CPU communicator.
            tags = [None] * 8
            dist.all_gather_object(tags, tag, group=control)
            return {i: value for i, value in enumerate(tags) if value}

        def start(patch, scope):
            lab = FixedLab(patch, scope, folder, rank=rank, reduce=reduce, agree=agree)
            lab.tp.cpu_group = control
            lab.verdict = prompt.worker_vote()
            lab.start()
            return lab

        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
            lab = start(patch, scope)
            prior = None
            for seq, rows in enumerate((3, 16, 5), 1):
                stats = lab.request(rows, seq)
                reports = [None] * 8
                dist.all_gather_object(reports, (rank, stats), group=control)
                prior = fast.validate_reports(reports, 8, lab.cfg, True, prior, prompt_rows=rows)
                assert stats[BRIDGE]["prompt_transitions"] == 40 * seq
                assert stats[BRIDGE]["route_preflights"] == 119 * seq
                assert stats[KEY]["handoffs"] == 122 * seq and stats[TAIL]["second_column"] == 30 * seq
                assert stats[lab.key]["prompt_changes"] == stats[lab.key]["draft_prompt_changes"] == seq - 1
                assert len(lab.grids) == 41 and len(lab.tags) == 163 * seq
                # Each target step has 30 dry GDN sums + 40 attention and
                # 39 expert sums. Draft has two sums but only two steps.
                assert lab.private_calls == 324 + (109 * 3 + 2 * 2) * seq
                assert lab.upstream_calls == 326 * seq
            assert stats[lab.key]["prompt_tail_checks"] == 80
            assert stats[lab.key]["draft_prompt_tail_checks"] == 2
            # A valid, changed route on an already recorded shape must fail
            # before either the regular or recorded projection can run.
            counts = (lab.upstream_calls, lab.private_calls)
            with pytest.raises(RuntimeError, match="Peer rejected joined"):
                dispatch(lab, 2, 7, corrupt="route" if rank == 4 else None)
            assert counts == (lab.upstream_calls, lab.private_calls)
            assert len(lab.tags) == 490
            lab.close()
        del lab
        gc.collect()
        dist.barrier()

        # Count how far peers got, not only whether they reported an error.
        recording = {"warmup_route": 1, "capture_extent": 2, "capture_error": 2}
        for fault in (
            "inactive",
            "weight",
            "rows",
            "invalid",
            "shared",
            "stale",
            "prompt_extent",
            *recording,
            "post_vote",
        ):
            with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
                lab = start(patch, scope)
                if fault != "inactive":
                    dispatch(lab, 3, 11)
                if rank == 5:
                    lab.fault = fault
                    if fault == "post_vote":
                        lab.rig.corrupt = "routed"
                n = 5 if fault == "inactive" else 1 if rank == 5 and fault == "rows" else 2
                with pytest.raises((ValueError, RuntimeError)):
                    dispatch(lab, n, 12, corrupt=fault if rank == 5 else None)
                assert len(lab.tags) == 1 + int(fault != "inactive")
                assert lab.parent.sites[0].reader.closed and lab.parent.joins == 0
                if fault in recording:
                    assert (lab.upstream_calls, lab.private_calls) == (0, recording[fault])
                    assert lab.check.closed
                elif fault == "post_vote":
                    # One eager sum and warm-up, capture, replay. No second
                    # route vote after the numeric comparison has failed.
                    assert (lab.upstream_calls, lab.private_calls) == (1, 3)
                else:
                    assert lab.upstream_calls == lab.private_calls == 0
                lab.close()
            del lab
            gc.collect()
            dist.barrier()


def test_fixed_prompt_and_joined_decode_share_control_order(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=8, join=True)
