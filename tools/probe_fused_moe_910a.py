# SPDX-License-Identifier: Apache-2.0
"""Single-device comparison of the opt-in FP16 routed-expert kernel.

Uses either a real Qwen4 TP4/TP8 expert shard (``--model``) or fixed-seed
synthetic shards with the same local geometry.  The reference is the existing
PyTorch FP16 implementation on the exact same tensors; shared experts, routing
and TP reduction are outside this probe, as they are outside the executor.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch


def make_layer(w13, w2):
    return NS(
        w13_weight=w13,
        w2_weight=w2,
        moe_config=NS(num_experts=w13.shape[0], has_bias=False),
        router=NS(eplb_state=None),
        apply_router_weight_on_input=False,
    )


def make_routes(rows, top_k, experts, generator, device):
    ids = torch.stack([torch.randperm(experts, generator=generator)[:top_k] for _ in range(rows)]).to(torch.int32)
    if rows and experts == 256 and top_k == 8:
        ids[0] = torch.tensor([0, 255, 1, 254, 2, 253, 127, 128], dtype=torch.int32)
    weights = torch.rand(rows, top_k, generator=generator).softmax(-1).half()
    return ids.to(device), weights.to(device)


def synthetic_shard(tp, generator):
    intermediate = 512 // tp
    gate_up = (torch.randn(256, 2 * intermediate, 2048, generator=generator) * 0.03).half()
    down = (torch.randn(256, 2048, intermediate, generator=generator) * 0.05).half()
    return gate_up.contiguous(), down.contiguous()


def load_shard(model, layer, tp, rank):
    from safetensors import safe_open

    if not 0 <= layer < 40 or tp not in (4, 8) or not 0 <= rank < tp:
        raise ValueError("expected a Qwen4 layer and a valid TP4/8 rank")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    intermediate = 512 // tp
    lo, hi = rank * intermediate, (rank + 1) * intermediate
    key = prefix + "gate_up_proj"
    with safe_open(model / index[key], framework="pt", device="cpu") as reader:
        gu = reader.get_slice(key)
        if tuple(gu.get_shape()) != (256, 1024, 2048):
            raise ValueError("unexpected gate/up expert shape")
        w13 = torch.cat([gu[:, lo:hi], gu[:, lo + 512 : hi + 512]], 1).half()
    key = prefix + "down_proj"
    with safe_open(model / index[key], framework="pt", device="cpu") as reader:
        down = reader.get_slice(key)
        if tuple(down.get_shape()) != (256, 2048, 512):
            raise ValueError("unexpected down expert shape")
        w2 = down[:, :, lo:hi].half()
    return w13.contiguous(), w2.contiguous()


def compare_outputs(fused, reference, *, atol, rtol):
    if fused is None:
        raise RuntimeError("fused path was not taken")
    actual = fused.detach().float().cpu()
    expected = reference.detach().float().cpu()
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("non-finite or shape-mismatched routed-expert output")
    max_abs = float((actual - expected).abs().max()) if actual.numel() else 0.0
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    return {"max_abs": max_abs, "max_ref_abs": float(expected.abs().max()) if expected.numel() else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Trusted local lib910a_fused_moe.so")
    parser.add_argument("--model", type=Path, help="Optional Qwen4 model directory for real shards")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--tp", type=int, nargs="+", choices=(8, 4), default=[8, 4])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 16])
    parser.add_argument("--seed", type=int, default=910)
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=2e-3)
    parser.add_argument("--verify", action="store_true", help="Also exercise install(verify=True)")
    args = parser.parse_args()
    if any(not 1 <= rows <= 16 for rows in args.rows):
        parser.error("Require 1..16 token rows for K=8 (T*K <= 128)")
    library = args.library.expanduser().resolve(strict=True)
    if not library.is_file():
        parser.error("Library must be a regular file compiled from native/fused_moe")

    from check_environment import check

    check(device=True)
    import torch_npu

    from vllm_ascend.ops.fused_moe import fused_fp16_910a as fused
    from vllm_ascend.ops.fused_moe import moe_910a as moe

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated Ascend 910A")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    executor = fused.install(library, verify=args.verify)
    print("MOE_INSTALL", json.dumps({"library": str(library), "verify": executor.verify}), flush=True)
    expected = 0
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
                generator = torch.Generator().manual_seed(args.seed + tp * 100 + rows)
                x = (torch.randn(rows, 2048, generator=generator) * 0.5).half().to(device)
                ids, weights = make_routes(rows, 8, 256, generator, device)
                reference = moe._apply_unquantized_moe_fp16(layer, x, weights, ids)
                output = moe.apply_unquantized_moe_910a(layer, x, weights, ids)
                metrics = compare_outputs(output, reference, atol=args.atol, rtol=args.rtol)
                expected += 1
                metrics.update(
                    tp=tp,
                    intermediate=512 // tp,
                    rows=rows,
                    source=source,
                    calls=fused.stats()["calls"],
                )
                print("MOE_OK", json.dumps(metrics, allow_nan=False), flush=True)
            del layer, w13, w2
            torch.npu.empty_cache()

        # An unsupported geometry must return the original FP16 result and be counted.
        small = make_layer(
            (torch.randn(4, 16, 32) * 0.1).half().to(device),
            (torch.randn(4, 32, 8) * 0.1).half().to(device),
        )
        generator = torch.Generator().manual_seed(args.seed)
        x = torch.randn(2, 32, generator=generator).half().to(device)
        ids = torch.tensor([[0, 3], [2, 1]], dtype=torch.int32, device=device)
        weights = torch.rand(2, 2, generator=generator).softmax(-1).half().to(device)
        reference = moe._apply_unquantized_moe_fp16(small, x, weights, ids)
        output = moe.apply_unquantized_moe_910a(small, x, weights, ids)
        metrics = compare_outputs(output, reference, atol=args.atol, rtol=args.rtol)
        metrics.update(rows=2, fallback=fused.stats()["fallback"])
        if fused.stats()["fallback"] < 1 or fused.stats()["calls"] != expected:
            raise RuntimeError(f"unexpected fallback counters: {fused.stats()}")
        print("MOE_FALLBACK_OK", json.dumps(metrics, allow_nan=False), flush=True)

        final = fused.stats()
        if final["calls"] != expected or final["errors"] != 0:
            raise RuntimeError(f"unexpected MoE counters: {final}")
        if args.verify and (final["verify_calls"] != expected or final["verify_mismatches"] != 0):
            raise RuntimeError(f"unexpected verification counters: {final}")
        print("MOE_STATS", json.dumps(final, allow_nan=False), flush=True)
    finally:
        fused.uninstall()
    if moe._fused_executor is not None or fused.stats()["installed"]:
        raise RuntimeError("uninstall did not restore the original FP16 path")
    print("MOE_UNINSTALL_OK", flush=True)


if __name__ == "__main__":
    main()
