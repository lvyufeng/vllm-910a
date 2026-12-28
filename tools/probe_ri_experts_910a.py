# SPDX-License-Identifier: Apache-2.0
"""Single-card real-shard probe for the explicit FP16 expert model-RI graph.

Build the trusted library first::

    make -B -C native/fused_moe -j2
    ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=4 \
      ./run.sh tools/probe_ri_experts_910a.py \
      --library "$PWD/build/fused_moe/lib910a_fused_moe.so" \
      --model "${model:?}" --layer 0 --rank 0

The probe loads real Qwen4 expert weight slices for both TP8 (I=64) and TP4
(I=128), calls the graph executor through ``moe_910a`` with T=1 and T=2, and
changes routes between replays.  Every replay is checked bitwise against the
eager FP16 reference on the same input.  No performance or end-to-end result
is claimed by this probe.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

if __package__:
    from .probe_fused_moe_910a import compare_outputs, make_layer, load_shard, synthetic_shard
else:
    from probe_fused_moe_910a import compare_outputs, make_layer, load_shard, synthetic_shard


def route_cases(rows: int, seed: int, device):
    """Return several route changes for the same static (rows, K=8) graph."""
    generator = torch.Generator().manual_seed(seed)
    base = torch.stack([torch.randperm(256, generator=generator)[:8] for _ in range(rows)]).to(torch.int32)
    cases = [
        base,
        (255 - base).to(torch.int32),
        torch.roll(base, shifts=1, dims=-1),
        base.flip(-1),
        base,
    ]
    for index, ids in enumerate(cases):
        weights = (torch.rand(rows, 8, generator=generator).softmax(-1) * (index + 1)).half()
        yield ids.to(device), weights.to(device)


def _bitwise_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return torch.equal(left.detach().cpu().contiguous().view(torch.uint8), right.detach().cpu().contiguous().view(torch.uint8))


def run_case(layer, rows, seed, device, executor, moe):
    checked = 0
    route_replays = 0
    max_fused = 0.0
    max_plain = 0.0
    for ids, weights in route_cases(rows, seed, device):
        x = (torch.randn(rows, 2048, generator=torch.Generator().manual_seed(seed + rows)) * 0.5).half().to(device)
        output = moe.apply_unquantized_moe_910a(layer, x, weights, ids)
        # The graph must match the fused eager kernel bitwise; plain PyTorch
        # FP16 is only a numerical guard (device results can differ by ~1e-4).
        eager_fused = executor.eager(layer, x, weights, ids)
        if not _bitwise_equal(output, eager_fused):
            metrics = compare_outputs(output, eager_fused, atol=0, rtol=0)
            raise AssertionError(f"graph replay differs bitwise from fused eager: rows={rows} max_abs={metrics['max_abs']}")
        plain = moe._apply_unquantized_moe_fp16(layer, x, weights, ids)
        metrics = compare_outputs(output, plain, atol=2e-3, rtol=2e-3)
        max_fused = max(max_fused, float((output.float() - eager_fused.float()).abs().max()))
        max_plain = max(max_plain, metrics["max_abs"])
        route_replays += 1
        checked += 1
    return {
        "rows": rows,
        "route_replays": route_replays,
        "checked": checked,
        "fused_max_abs": max_fused,
        "plain_max_abs": max_plain,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Trusted local lib910a_fused_moe.so")
    parser.add_argument("--model", type=Path, help="Optional Qwen4 model directory for real expert slices")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--tp", type=int, nargs="+", choices=(8, 4), default=[8, 4])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seed", type=int, default=910)
    args = parser.parse_args()
    if any(rows not in (1, 2) for rows in args.rows):
        parser.error("The FP16 expert graph supports T=1 or T=2 only")
    library = args.library.expanduser().resolve(strict=True)
    if not library.is_file():
        parser.error("Library must be a regular file compiled from native/fused_moe")

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("Set TASK_QUEUE_ENABLE=0 before starting the explicit model-RI process")
    from check_environment import check

    check(device=True)
    import torch_npu

    from vllm_ascend.ops.fused_moe import moe_910a as moe

    if __package__:
        from . import ri_experts_910a as fused
    else:
        import ri_experts_910a as fused

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated Ascend 910A")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    executor = fused.install(library, verify=True)
    print("RI_EXPERTS_INSTALL", json.dumps({"library": str(library), "verify": executor.verify}), flush=True)
    expected_calls = 0
    try:
        for tp in args.tp:
            if args.model is None:
                w13, w2 = synthetic_shard(tp, torch.Generator().manual_seed(args.seed + tp))
                source = "synthetic"
            else:
                w13, w2 = load_shard(args.model, args.layer, tp, args.rank)
                source = f"model:layer{args.layer}:rank{args.rank}"
            layer = make_layer(w13.to(device), w2.to(device))
            for rows in args.rows:
                case = run_case(layer, rows, args.seed + tp * 100 + rows, device, executor, moe)
                expected_calls += case["route_replays"]
                case.update(tp=tp, intermediate=512 // tp, source=source, calls=fused.stats()["calls"])
                print("RI_EXPERTS_OK", json.dumps(case, allow_nan=False), flush=True)
            del layer, w13, w2
            torch.npu.empty_cache()

        current = fused.stats()
        if current["calls"] != expected_calls or current["errors"] != 0:
            raise RuntimeError(f"unexpected RI expert counters: {current}")
        if current["verify_calls"] != expected_calls or current["verify_mismatches"] != 0:
            raise RuntimeError(f"unexpected RI expert verification counters: {current}")
        print("RI_EXPERTS_STATS", json.dumps(current, allow_nan=False), flush=True)
    finally:
        executor = None
        fused.uninstall()
    if getattr(moe, "_fused_executor", None) is not None or fused.stats()["installed"]:
        raise RuntimeError("uninstall did not restore the original FP16 path")
    print("RI_EXPERTS_UNINSTALL_OK", flush=True)


if __name__ == "__main__":
    main()
