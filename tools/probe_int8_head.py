# SPDX-License-Identifier: Apache-2.0
"""Single-device, local-shard INT8 output projection check, not a decode benchmark."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open

if __package__:
    from .int8_head_910a import Int8Head
else:
    from int8_head_910a import Int8Head


def load_shard(model, tp, rank):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shard = model / index["weight_map"]["lm_head.weight"]
    with safe_open(shard, framework="pt", device="cpu") as reader:
        weight = reader.get_slice("lm_head.weight")
        if tuple(weight.get_shape()) != (248320, 2048) or not 0 <= rank < tp:
            raise ValueError("Expected the Qwen4-35B-A3B vocabulary and a valid shard rank")
        rows = 248320 // tp
        return weight[rank * rows : (rank + 1) * rows].half().contiguous()


def time_us(fn, iters):
    # Include host submission, allocations and stream synchronization for both paths.
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / (1000 * iters))
    return round(statistics.median(samples), 2)


def check_rows(head, x, fp16, reference_weight, iters):
    rows, hidden = x.shape
    device_x = x.to(head.device)

    def project():
        return head(device_x)

    def baseline():
        return torch.nn.functional.linear(device_x, fp16).float()

    actual = project().cpu()
    torch.testing.assert_close(actual, project().cpu(), rtol=0, atol=0)
    # Validate the activation scales and unpack the actual zZ activation tile.
    # Rounding through FP16 in the 910A kernel permits a one-unit tie difference.
    sx = head.sx[:rows, 0].cpu()
    az = head.az[:, :rows].cpu().permute(1, 0, 2).reshape(rows, hidden).float()
    want_sx = x.float().abs().amax(-1).clamp_min(1e-8) / 127
    torch.testing.assert_close(sx, want_sx, rtol=1e-5, atol=0)
    q_error = (az - x.float() / want_sx[:, None]).abs().amax().item()
    if q_error > 0.54:
        raise RuntimeError(f"bad activation quantization: {q_error}")
    ref = (az @ reference_weight.T) * head.scales.cpu().float() * sx[:, None]
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
    fp = baseline().cpu()
    if not torch.isfinite(fp).all() or not torch.isfinite(actual).all():
        raise ValueError("non-finite local scores")
    return dict(
        rows=rows,
        vocab=head.vocab,
        activation_max_error=q_error,
        quant_ref_max_error=(ref - actual).abs().max().item(),
        min_cosine=torch.nn.functional.cosine_similarity(actual, fp, dim=1).min().item(),
        max_abs=(actual - fp).abs().max().item(),
        local_top1_agree=int((actual.argmax(-1) == fp.argmax(-1)).sum()),
        fp16_us=time_us(baseline, iters),
        int8_us=time_us(project, iters),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="Locally built, trusted lib910a_head.so")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    if args.iters < 1 or not 0 <= args.rank < 4:
        parser.error("expected positive iters and rank in [0, 4)")
    from check_environment import check

    check(device=True)
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    x = torch.randn((16, 2048), generator=torch.Generator(device="cpu").manual_seed(910), device="cpu").half()
    for tp in (8, 4):
        weight = load_shard(args.model, tp, args.rank)
        fp = weight.to(device)
        torch.npu.synchronize()
        start = time.perf_counter()
        head = Int8Head(weight, args.library, device)
        torch.npu.synchronize()
        print("PACK", tp, head.vocab, "seconds", round(time.perf_counter() - start, 4), flush=True)
        # Independent, row-major CPU reference (not a round trip through the device packing).
        wf = weight.float()
        sw = wf.abs().amax(-1).clamp_min(1e-8) / 127
        torch.testing.assert_close(head.scales.cpu(), sw.half(), rtol=0, atol=0)
        qw = wf.div_(sw[:, None]).round_().clamp_(-127, 127)
        for n in (1, 2, 16):
            metrics = check_rows(head, x[:n], fp, qw, args.iters)
            print("HEAD_OK", json.dumps(dict(tp=tp, rank=args.rank, **metrics), allow_nan=False), flush=True)
        del head, fp, wf, qw, weight


if __name__ == "__main__":
    main()
