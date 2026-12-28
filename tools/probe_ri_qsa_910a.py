# SPDX-License-Identifier: Apache-2.0
"""Single-device replay of fixed-width attention on strided, remapped pages."""

import argparse
import json
import os
from contextlib import ExitStack
from types import SimpleNamespace

import torch

if __package__:
    from .ri_qsa_910a import attach
else:
    from ri_qsa_910a import attach


@torch.inference_mode()
def verify(qsa, heads, device, *, kernel=None, record=None):
    rng = torch.Generator(device="cpu").manual_seed(124)
    kv = heads // 2
    with ExitStack() as stack:
        op = attach(stack, qsa, True, kernel=kernel)
        if record is not None:
            op.record = record
        for n, length in [(1, 1), (2, 7), (5, 5), (2, 17), (1, 32), (2, 128), (1, 3)]:
            # The attention layer owns just two views into the slab. Any
            # accidental access to the null page or a stale tail reads NaNs.
            pages = torch.randperm(8, generator=rng) + 1
            slab = torch.full((9, 3, 16, kv, 256), float("nan"), dtype=torch.float16)
            key, val = slab[:, 0], slab[:, 2]
            idx = torch.arange(length)
            slots = pages[idx // 16] * 16 + idx % 16
            for cache in (key, val):
                qsa.store(cache, slots, torch.randn(length, kv, 256, generator=rng).half())
            old = slab.view(torch.int16).clone()
            slab = slab.to(device)
            key, val = slab[:, 0], slab[:, 2]
            query = torch.randn(n, heads, 256, generator=rng).half().to(device)
            out = torch.empty_like(query)
            md = SimpleNamespace(num_actual_tokens=n, block_table=pages[None])
            pos = torch.arange(length - n, length)
            args = query, key, val, md, None, torch.zeros_like(pos), pos, torch.tensor([length]), 1 / 16
            qsa.attend(*args, out, dense_width=2048, fixed_qk=heads == 2)
            if not torch.equal(slab.cpu().view(torch.int16), old):
                raise AssertionError("Attention replay modified the page slab")
            if n == 2:
                first = out[0].cpu().clone()
                last_page, last_row = divmod(int(slots[-1]), 16)
                val[last_page, last_row].fill_(20.0)
                qsa.attend(*args, out, dense_width=2048, fixed_qk=heads == 2)
                if not torch.equal(first, out[0].cpu()):
                    raise AssertionError("A future verification row influenced the first row")
        stats = op.stats()
        if stats["calls"] != 10 or stats["verify_calls"] != 10 or stats["shapes"] != 3 or stats["fallbacks"]:
            raise RuntimeError(f"Incomplete QSA check: {stats}")
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tbe-fa", metavar="DIR", help="Trusted build of masked TBE attention; default: torch RI")
    parser.add_argument("--heads", type=int, choices=(2, 4), nargs="+", default=[2, 4])
    args = parser.parse_args()
    if os.getenv("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.models.qwen4_exp import qsa_910a

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("select one allocated Ascend 910A")
    torch.npu.set_device(0)
    device = torch.device("npu", 0)
    for heads in args.heads:
        kernel = None
        if args.tbe_fa:
            from tbe_fa_910a import MaskedFA

            kernel = MaskedFA(args.tbe_fa, heads, device)
        result = verify(qsa_910a, heads, device, kernel=kernel)
        print("MASKED_QSA_OK", json.dumps(dict(heads=heads, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
