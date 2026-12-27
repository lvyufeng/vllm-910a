# SPDX-License-Identifier: Apache-2.0
"""Replay one real layer-0 TP8 GDN shard with fixed QKVZ and BA, without HCCL."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open

if __package__:
    from .probe_projection_910a import load_projection
    from .qwen4_drift import _digest
else:
    from probe_projection_910a import load_projection
    from qwen4_drift import _digest


def load_inputs(model, rank, hc):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((model / "config.json").read_text())
    config = config.get("text_config", config)
    if config.get("output_gate_type") != "sigmoid" or config.get("linear_conv_kernel_dim") != 4:
        raise ValueError("Expected Qwen4-35B-A3B with a sigmoid output gate and 4-tap convolution")

    def weight(name):
        key = "model.language_model.layers.0.linear_attn." + name
        with safe_open(model / index[key], framework="pt", device="cpu") as reader:
            return reader.get_tensor(key).half()

    h, w = load_projection(model, rank, hc)
    packed = F.linear(F.pad(h, (0, 0, 0, 64 - len(h))), w.npu())[: len(h)]
    ba = torch.cat([weight(f"in_proj_{name}.weight").chunk(8)[rank] for name in ("b", "a")])
    ba = F.linear(h, ba.npu())
    taps = weight("conv1d.weight").split((2048, 2048, 4096))
    conv = torch.cat([part.chunk(8)[rank] for part in taps])
    layer = SimpleNamespace(
        conv_kernel_size=4,
        conv1d=SimpleNamespace(weight=conv.npu(), bias=None),
        A_log=weight("A_log").chunk(8)[rank].float().npu(),
        dt_bias=weight("dt_bias").chunk(8)[rank].npu(),
        norm=SimpleNamespace(
            weight=weight("norm.weight").npu(),
            norm_before_gate=True,
            group_size=None,
            eps=config["rms_norm_eps"],
            activation="sigmoid",
        ),
    )
    return layer, h, packed, ba


def stages(gdn, layer, packed, ba):
    """A fresh, unchunked prefill: the initial state and causal history are both zero."""
    n = len(packed)
    if packed.shape != (n, 1536) or ba.shape != (n, 8) or not n:
        raise ValueError("Expected matching TP8 GDN input projections")
    qkv, z = packed.split((1024, 512), dim=1)
    b, a = (part.contiguous() for part in ba.chunk(2, dim=-1))
    _, y = gdn._conv_output(layer, layer.conv1d, qkv.new_zeros(3, 1024), qkv, n)
    q, k, v, decay, beta = gdn._prepare_qkv(layer, y, b, a, 4, 2, 128, 128)
    state = q.new_zeros(4, 128, 128)
    out = gdn._ssm_run(state, q, k, v, decay, beta)
    core = gdn._gated_norm(layer.norm, out, z.reshape_as(out)).half().flatten(1)
    return dict(conv=y, q=q, k=k, v=v, decay=decay, beta=beta, state=state, recurrent=out, core=core)


def repeat(fn, repeats):
    first, variants, max_abs = {}, {}, {}
    for _ in range(repeats):
        current = fn()
        if first and current.keys() != first.keys():
            raise ValueError("GDN observation sites changed")
        for name, value in current.items():
            host = value.detach().to(device="cpu", copy=True).contiguous()
            if not host.numel() or not torch.isfinite(host).all():
                raise ValueError(f"Invalid GDN sample: {name}")
            baseline = first.setdefault(name, host)
            if host.shape != baseline.shape or host.dtype != baseline.dtype:
                raise ValueError(f"Changed GDN shape or dtype: {name}")
            variants.setdefault(name, set()).add(_digest(host))
            max_abs[name] = max(max_abs.get(name, 0.0), float((host.float() - baseline.float()).abs().max()))
    return {
        name: dict(variants=len(v), max_abs=max_abs[name], first=_digest(first[name]))
        for name, v in variants.items()
    }


def check_squares(reduce, x, repeats):
    """Hold fixed FP32 head rows, including the input of the final gated norm."""
    if x.ndim != 3 or x.shape[-1] != 128 or not x.numel() or x.dtype != torch.float32:
        raise ValueError("Expected nonempty FP32 head rows of width 128")
    reference = x.detach().cpu().double().square().sum(-1, keepdim=True)
    # Copy only the small reductions, not every convolution or recurrent state.
    batch = [reduce(x) for _ in range(repeats)]
    outputs = torch.stack([value.detach().cpu() for value in batch])
    if outputs.shape != (repeats, *reference.shape) or outputs.dtype != torch.float32:
        raise ValueError("The reduction must keep one FP32 value per head")
    if not torch.isfinite(outputs).all() or not torch.isfinite(reference).all():
        raise ValueError("Non-finite squared sum")
    torch.testing.assert_close(outputs.double(), reference.expand_as(outputs), rtol=6e-7, atol=0)
    return {
        "variants": len({_digest(value) for value in outputs}),
        "varying_heads": int((outputs != outputs[0]).any(0).sum()),
        "max_relative": float(((outputs.double() - reference).abs() / reference.clamp_min(1e-30)).max()),
    }


def norm_inputs(sample, rows):
    """Use prefixes or repetitions of one real prefill, never a new recurrence."""
    q, k, _ = sample["conv"].split((256, 256, 512), dim=-1)
    for name, value in (("q", q), ("k", k), ("out", sample["recurrent"])):
        heads = value.reshape(len(value), -1, 128).float()
        if rows > len(heads):
            heads = heads.repeat((rows + len(heads) - 1) // len(heads), 1, 1)
        yield name, heads[:rows]


def _two64(x):
    """Unbounded reference from the previous runtime, including its tensor rank."""
    halves = x.square().reshape(*x.shape[:-1], 2, 64).sum(-1)
    return halves[..., :1] + halves[..., 1:]


def _aligned_squares(x):
    """Align independent head rows only. No padding is visible to the model."""
    rows = x.reshape(-1, 128)
    count = len(rows)
    if count % 8:
        rows = F.pad(rows, (0, 0, 0, -count % 8))
    halves = rows.square().reshape(-1, 2, 64).sum(-1)
    return (halves[:, 0] + halves[:, 1])[:count].reshape(*x.shape[:-1], 1)


def _pairwise_squares(x):
    """Control with a fixed seven-level addition tree, independent of row count."""
    partial = x.square()
    while partial.shape[-1] > 1:
        a, b = partial.chunk(2, dim=-1)
        partial = a + b
    return partial


def compare_squares(gdn, sample, rows, repeats):
    methods = {
        "runtime": gdn._sum_squares,
        "two64": _two64,
        "aligned8": _aligned_squares,
        "pairwise": _pairwise_squares,
    }
    stats = {}
    for key, x in norm_inputs(sample, rows):
        stats[key] = {
            "input": _digest(x.detach().cpu().contiguous()),
            "methods": {name: check_squares(fn, x, repeats) for name, fn in methods.items()},
        }
    return stats


def compare_shard(gdn, layer, packed, ba, repeats):
    """Compare full fresh prefills from the exact same projections, without reloading weights."""
    sample = stages(gdn, layer, packed, ba)
    for name, fn in (("two64", _two64), ("runtime", gdn._sum_squares), ("pairwise", _pairwise_squares)):
        norms = {key: check_squares(fn, x, repeats) for key, x in norm_inputs(sample, len(packed))}
        # Only in this isolated, single-threaded probe. Restore before yielding
        # so a caller consuming just the first row cannot leave an override.
        with patch.object(gdn, "_sum_squares", fn):
            result = repeat(lambda: stages(gdn, layer, packed, ba), repeats)
        yield dict(method=name, norms=norms, stages=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), help="TP8 weight shard (default: 4)")
    parser.add_argument("--repeats", type=int, default=64)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--norm-rows", nargs="+", type=int, help="Only check fixed-input squared sums, 1..128 rows")
    group.add_argument("--compare-shards", action="store_true", help="Sequentially compare all TP8 layer-0 shards")
    args = parser.parse_args()
    if not 2 <= args.repeats <= 128:
        parser.error("Use 2..128 repeats")
    if args.norm_rows and any(not 1 <= n <= 128 for n in args.norm_rows):
        parser.error("Use 1..128 rows")
    if args.compare_shards and args.rank is not None:
        parser.error("--compare-shards selects all ranks; omit --rank")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.attention import gdn_910a as gdn
    from vllm_ascend.models.qwen4_exp import hc_910a as hc

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated 910A")
    torch.npu.set_device(0)
    if args.compare_shards:
        for rank in range(8):
            layer, h, packed, ba = load_inputs(args.model, rank, hc)
            inputs = {name: _digest(x.cpu()) for name, x in (("input", h), ("qkvz", packed), ("ba", ba))}
            for data in compare_shard(gdn, layer, packed, ba, args.repeats):
                row = dict(rank=rank, inputs=inputs, repeats=args.repeats, **data)
                print("SHARD_RESULT", json.dumps(row, allow_nan=False), flush=True)
        return
    if args.rank is None:
        args.rank = 4
    layer, h, packed, ba = load_inputs(args.model, args.rank, hc)
    if args.norm_rows:
        sample = stages(gdn, layer, packed, ba)
        for n in args.norm_rows:
            stats = compare_squares(gdn, sample, n, args.repeats)
            result = dict(rank=args.rank, rows=n, repeats=args.repeats, reductions=stats)
            print("GDN_NORM", json.dumps(result, allow_nan=False), flush=True)
        return
    for n in (5, 4, 1):
        inputs = {name: _digest(x[:n].cpu()) for name, x in (("input", h), ("qkvz", packed), ("ba", ba))}
        stats = repeat(lambda: stages(gdn, layer, packed[:n], ba[:n]), args.repeats)
        result = dict(rank=args.rank, rows=n, repeats=args.repeats, inputs=inputs, stages=stats)
        print("GDN_RESULT", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
