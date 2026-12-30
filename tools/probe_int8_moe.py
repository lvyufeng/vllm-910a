# SPDX-License-Identifier: Apache-2.0
"""Compare an isolated local expert shard to a row-major CPU reference on 910A."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

if __package__:
    from .int8_experts_910a import Int8Experts
else:
    from int8_experts_910a import Int8Experts


def load_shard(model, layer, tp, rank):
    if not 0 <= layer < 40 or tp not in (4, 8) or not 0 <= rank < tp:
        raise ValueError("expected a target layer and a valid TP4/8 rank")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    return _slice_shard(prefix, {k: model / index[prefix + k] for k in ("gate_up_proj", "down_proj")}, tp, rank)


def _slice_shard(prefix, paths, tp, rank):
    """Slice two resolved local files. The TP8 parent can pin paths before spawning."""
    i = 512 // tp
    lo, hi = rank * i, (rank + 1) * i
    key = prefix + "gate_up_proj"
    with safe_open(paths["gate_up_proj"], framework="pt", device="cpu") as reader:
        gu = reader.get_slice(key)
        if tuple(gu.get_shape()) != (256, 1024, 2048):
            raise ValueError("unexpected gate/up shape")
        w13 = torch.cat([gu[:, lo:hi], gu[:, lo + 512 : hi + 512]], 1).half()
    key = prefix + "down_proj"
    with safe_open(paths["down_proj"], framework="pt", device="cpu") as reader:
        down = reader.get_slice(key)
        if tuple(down.get_shape()) != (256, 2048, 512):
            raise ValueError("unexpected down shape")
        w2 = down[:, :, lo:hi].half().contiguous()
    return w13, w2


def _activation(source, packed, scales):
    n = len(source)
    sx = scales[:n, 0].cpu()
    quant = packed[:n, :, 0].cpu().reshape_as(source).float()
    expected = source.float().abs().amax(-1).clamp_min(1e-8) / 127
    torch.testing.assert_close(sx, expected, rtol=1e-5, atol=0)
    # The device rounds through FP16 before floor. Bound the quantization
    # error separately instead of treating the observed integers as ground truth.
    delta = (quant - source.float() / expected[:, None]).abs().max().item()
    if not delta <= 0.54:
        raise ValueError(f"bad activation quantization: {delta}")
    return quant, sx


def _project(weights, inputs, sx=None):
    values = weights.float()
    if sx is None:
        return torch.bmm(values, inputs.float().unsqueeze(2)).squeeze(2).half()
    sw = values.abs().amax(-1).clamp_min(1e-8) / 127
    qw = (values / sw[..., None]).round().clamp(-127, 127)
    product = torch.bmm(qw, inputs.float().unsqueeze(2)).squeeze(2)
    return product * sw.half().float() * sx[:, None]


def check_output(op, w13, w2, x, weights, ids):
    n = len(x)
    args = tuple(t.to(op.device) for t in (x, weights, ids))
    y = op(*args).cpu()
    torch.testing.assert_close(y, op(*args).cpu(), atol=0, rtol=0)
    if not torch.isfinite(y).all():
        raise ValueError("non-finite expert output")
    if n > 16:
        isolated = torch.cat([op(*(t[i : i + 1] for t in args)).cpu() for i in range(n)])
        torch.testing.assert_close(y, isolated, atol=0, rtol=0)
        return {"rows": n, "matches_one_row_calls": True}
    qx, sx = _activation(x, op.xz, op.sx)
    act = op.act[: n * 8].cpu()
    qa, sa = _activation(act, op.az, op.sa)
    full, routed, expected_act = [], [], []
    for t in range(n):
        # Gather only one token's eight experts. Do not unpack the packed
        # weights to generate a self-consistent but possibly permuted oracle.
        gate_up, down = w13[ids[t]], w2[ids[t]]
        g, u = _project(gate_up, x[t].expand(8, -1)).chunk(2, dim=-1)
        out = _project(down, F.silu(g) * u)
        full.append((out * weights[t, :, None].half()).sum(0))
        g, u = _project(gate_up, qx[t].expand(8, -1), sx[t].expand(8)).chunk(2, dim=-1)
        expected_act.append((F.silu(g) * u).half())
        slots = slice(t * 8, t * 8 + 8)
        out = _project(down, qa[slots], sa[slots])
        routed.append((out * weights[t, :, None].half()).sum(0).half())
    expected_act, routed, full = torch.cat(expected_act), torch.stack(routed), torch.stack(full)
    torch.testing.assert_close(act, expected_act, rtol=0.002, atol=2e-6)
    torch.testing.assert_close(y, routed, rtol=0.002, atol=2e-6)
    cosine = F.cosine_similarity(y.float(), full.float(), dim=-1)
    return {
        "rows": n,
        "gate_ref_max_abs": float((act - expected_act).abs().max()),
        "down_ref_max_abs": float((y - routed).abs().max()),
        "fp16_min_cosine": float(cosine.min()),
        "fp16_max_abs": float((y - full).abs().max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True, help="Trusted local lib910a_moe.so")
    parser.add_argument("--layer", type=int, choices=range(40), default=0)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    from check_environment import check

    check(device=True)
    torch.npu.set_device(0)
    generator = torch.Generator(device="cpu").manual_seed(910)
    x = torch.randn(17, 2048, generator=generator).half()
    ids = torch.stack([torch.randperm(256, generator=generator)[:8] for _ in range(17)])
    ids[0] = torch.tensor([0, 255, 1, 254, 2, 253, 127, 128])
    weights = torch.randn(17, 8, generator=generator).softmax(-1)
    for tp in (8, 4):
        w13, w2 = load_shard(args.model, args.layer, tp, args.rank)
        op = Int8Experts(w13, w2, args.library, "npu:0")
        for n in (1, 2, 16, 17):
            metrics = check_output(op, w13, w2, x[:n], weights[:n], ids[:n])
            metrics.update(layer=args.layer, tp=tp, rank=args.rank)
            print("MOE_OK", json.dumps(metrics, allow_nan=False), flush=True)
        del op, w13, w2


if __name__ == "__main__":
    main()
