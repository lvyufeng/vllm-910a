# SPDX-License-Identifier: Apache-2.0
"""Explicit local Gloo control: real collectives, simulated 910A kernels."""

import gc
from contextlib import ExitStack
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from test_ri_int8_prompt import prompt
from test_ri_qsa_bridge import KEY, QSA, Combined, Plain, _first_qsa


def _worker(rank, root, size):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=150)
    store = dist.FileStore(str(root / "store"), size)
    store.set_timeout(timeout)
    with ExitStack() as stack:
        dist.init_process_group("gloo", store=store, rank=rank, world_size=size, timeout=timeout)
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
            tags = [None] * size
            dist.all_gather_object(tags, tag, group=control)
            return {i: value for i, value in enumerate(tags) if value}

        kwargs = dict(rank=rank, size=size, mtp=size == 8, reduce=reduce, agree=agree)
        with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
            cls = Combined if size == 8 else Plain
            lab = cls(patch, scope, folder, **kwargs)
            if size == 8:
                lab.tp.cpu_group = control
                lab.verdict = prompt.worker_vote()
            lab.start()
            prior = None
            for seq, rows in enumerate((3, 16), 1):
                reply, result = lab.generate(rows, seq)
                output = torch.cat(result, -1)
                copies = [torch.empty_like(output) for _ in range(size)]
                dist.all_gather(copies, output)
                assert all(torch.equal(t, output) for t in copies)
                replies = [None] * size
                dist.all_gather_object(replies, reply, group=control)
                prior = lab.validate(replies, rows, prior)
                report = prior[rank]
                assert report[KEY]["qsa_calls"] == report[QSA]["calls"] == (32 if size == 8 else 20) * seq
                if size == 8:
                    assert report["ri_fused_gdn_tail"]["second_column"] == seq * 30
                    assert report[KEY]["graphs"] == 81 and report[QSA]["graphs"] == 21
                    # 60 GDN, 21 QSA, 78 target expert and 1 draft expert
                    # recordings. Warm and capture both emulate a private sum.
                    assert lab.private_calls == 320 + (109 * 3 + 2 * 2) * seq
                    assert lab.upstream_calls == 326 * seq
                else:
                    assert report[KEY]["graphs"] == 40 and report[QSA]["graphs"] == 10
                    assert lab.private_calls == 79 * (2 + 2 * seq)
                    assert lab.upstream_calls == 80 * 3 * seq
            lab.close()
        del lab
        gc.collect()
        dist.barrier()
        # Ranks agree before either sum, again after capture, after the
        # replay and at HC consumption. Damage just one rank at each cut.
        for fault, upstream, recorded in (("slot", 0, 0), ("capture_mask", 1, 2), ("post_gate", 1, 3)):
            with pytest.MonkeyPatch.context() as patch, ExitStack() as scope, torch.inference_mode():
                lab = Plain(patch, scope, folder, **kwargs)
                lab.start()
                lab.fault = fault if rank == 2 else None
                with pytest.raises(RuntimeError, match="Attention bridge"):
                    _first_qsa(lab, 2 if size == 8 else 1)
                assert (lab.upstream_calls, lab.private_calls) == (upstream, recorded)
                assert lab.check.closed and not lab.check.handoffs and not lab.adapter.calls
                lab.close()
            del lab
            gc.collect()
            dist.barrier()


@pytest.mark.parametrize("size", [4, 8])
def test_gated_attention_and_collective_refusal(tmp_path, monkeypatch, size):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    torch.multiprocessing.spawn(_worker, args=(tmp_path, size), nprocs=size, join=True)
