# SPDX-License-Identifier: Apache-2.0
"""Opt-in: python -m pytest -q tests/cpu/check_ri_int8_prompt_gloo.py.

Run the worker vote and subsequent TP sum on two real loopback groups.
Only the local W8A8 kernels and recording/stream runtime are simulated.
"""

import sys
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist
from test_ri_int8_prompt import Experts, _emulate, live, prompt, ri


@contextmanager
def _record(grid):
    def replay():
        n = int(grid.params[0][0])
        grid.out[:n].copy_(_emulate(grid.scratch, n, grid.x, grid.ids, grid.weights))
        if grid.op.damage:
            grid.out[n, 0] = 0

    yield replay


def _rank(rank, root):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    store = dist.FileStore(str(root / "store"), 8)
    store.set_timeout(timeout)
    with ExitStack() as stack, pytest.MonkeyPatch.context() as patch:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=8, timeout=timeout)
        stack.callback(dist.destroy_process_group)
        cpu = dist.new_group(backend="gloo", timeout=timeout)
        stack.callback(dist.destroy_process_group, cpu)
        tp = NS(world_size=8, cpu_group=cpu)
        patch.setitem(
            sys.modules, "vllm.distributed", NS(get_tp_group=lambda: tp, get_pp_group=lambda: NS(world_size=1))
        )
        npu = NS(
            current_device=lambda: None,
            current_stream=lambda *_: live._Stream(),
            is_current_stream_capturing=lambda: False,
        )
        patch.setattr(torch, "npu", npu, raising=False)
        vote = prompt.worker_vote()
        sums = 0
        for fault in ("tail", "route", "bad-id", "rows", "site", "weight", "weight-ulp", "weight-drift", "tie"):
            with ExitStack() as scope, torch.inference_mode():
                op = Experts()
                op.damage = False
                bank = ri.DeviceRoutes(op.device, fixed_prompt=True, record=live._record_guard)
                scope.callback(bank.close)
                reader = prompt.FixedPromptExpert(op, True, routes=bank, site=0, vote=vote, record=_record)
                scope.callback(reader.close)
                for n in (3, 16, 2, 5, 1, 3):
                    x, weights, ids = live._case(n, n * 17)
                    # The routing control is replicated but local shards differ.
                    result = reader(x + rank, weights, ids)
                    total = result.float()
                    dist.all_reduce(total)
                    expected = sum(live._expected(x + j, ids, weights).float() for j in range(8))
                    torch.testing.assert_close(total, expected, rtol=0, atol=0)
                    sums += 1
                assert reader.prompt_stats([reader])["prompt_changes"] == 3
                x, weights, ids = live._case(4 if rank == 3 and fault == "rows" else 3)
                if rank == 3:
                    if fault == "tail":
                        op.damage = True
                    elif fault == "bad-id":
                        ids[-1, -1] = 256
                    elif fault == "route":
                        ids[0, 0] ^= 1
                    elif fault == "site":
                        reader.site = 40
                    elif fault == "weight":
                        weights.view(torch.int16)[0, 1] ^= 256
                    elif fault == "weight-ulp":
                        weights.view(torch.int16)[0, 1] ^= 1
                    elif fault == "weight-drift":
                        weights[0, 1] = (weights[0, 1].float() * 1.004).half()
                    elif fault == "tie":
                        ids[0, 0], ids[0, 1] = ids[0, 1].clone(), ids[0, 0].clone()
                        weights[0, 0], weights[0, 1] = weights[0, 1].clone(), weights[0, 0].clone()
                if fault in ("weight-ulp", "weight-drift", "tie"):
                    # The distances seen on real shards (one unit on prompts, a
                    # few units on decode rows, and tied slots in swapped
                    # order) stay inside the accepted range: the vote passes
                    # and the local result is exact.
                    result = reader(x, weights, ids)
                    torch.testing.assert_close(
                        result.float(), live._expected(x, ids, weights).float(), rtol=0, atol=0
                    )
                    assert not reader.closed
                    dist.barrier()
                    continue
                pattern = "Peer rejected"
                if rank == 3 and fault in ("bad-id", "tail"):
                    pattern = "Invalid INT8 device route" if fault == "bad-id" else "wrote inactive rows"
                with pytest.raises((RuntimeError, ValueError), match=pattern):
                    reader(x, weights, ids)
                assert reader.closed and not reader.graphs and sum(reader.shapes.values()) == 6
                if rank == 3 and fault == "bad-id":
                    assert op.calls == 6
            dist.barrier()
        assert sums == 54


def test_single_rank_rejection_precedes_upstream_sum(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    torch.multiprocessing.spawn(_rank, args=(tmp_path,), nprocs=8, join=True)
