# SPDX-License-Identifier: Apache-2.0
"""Local FP16 projection controls: standalone GDN or frozen inputs from a TP8 worker."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

if __package__:
    from .probe_hc_910a import load_example
    from .qwen4_drift import _digest
else:
    from probe_hc_910a import load_example
    from qwen4_drift import _digest


def shard_qkvz(qkv, z, rank):
    if not 0 <= rank < 8 or qkv.shape != (8192, 2048) or z.shape != (4096, 2048):
        raise ValueError("Expected a Qwen4-35B-A3B TP8 GDN checkpoint")
    # Shard Q, K, V and Z separately, as in create_qkvz_proj with no GQA interleave.
    parts = *qkv.split((2048, 2048, 4096)), z
    return torch.cat([part.chunk(8)[rank] for part in parts]).half()


def load_projection(model, rank, hc):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def matrix(name):
        key = "model.language_model.layers.0." + name + ".weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as reader:
            return reader.get_tensor(key).half()

    x, scale = load_example(model)
    prefix = "attn_hyper_connection."
    down = matrix(prefix + "input_mix_weight_down")
    inject = matrix(prefix + "block_inject_weight")
    merged = F.pad(torch.cat((down, inject)), (0, 0, 0, 12))
    up = matrix(prefix + "input_mix_weight_up")
    norm = hc.grouped_gemma_rmsnorm(x.flatten(1).npu(), scale.npu(), 1e-6, 4)
    lowrank = hc.hc_silu(F.linear(norm, merged.npu())[:, :256], 4)
    hidden = hc.hc_gate_mix(norm, F.linear(lowrank, up.npu()), 4)
    weight = shard_qkvz(matrix("linear_attn.in_proj_qkv"), matrix("linear_attn.in_proj_z"), rank)
    return hidden, weight


def layouts(x, weight):
    yield "linear", lambda: F.linear(x, weight)
    yield "reverse", lambda: (weight @ x.T).T.contiguous()
    for size in (16, 64, 128, 256):
        padded = F.pad(x, (0, 0, 0, size - len(x)))
        yield f"pad{size}", lambda padded=padded: F.linear(padded, weight)[: len(x)]


def measure(fn, reference, repeats, *, observed=None, split=None):
    batch = [fn() for _ in range(repeats)]
    actual = torch.stack([v.detach().cpu() for v in batch])
    return _summarize(actual, reference, observed, split)


def _summarize(actual, reference, observed, split):
    if actual.dtype != torch.float16 or actual.shape[1:] != reference.shape or not torch.isfinite(actual).all():
        raise ValueError("Bad projection output")
    err = (actual.double() - reference).abs()
    digests = [_digest(value) for value in actual]
    stats = {
        "variants": len(set(digests)),
        "changed_coordinates": int((actual != actual[0]).any(dim=0).sum()),
        "max_abs_to_fp64": err.max().item(),
        "mean_abs_to_fp64": err.mean().item(),
        "first_digest": digests[0],
    }
    if observed is not None:
        stats["matches_live"] = digests.count(_digest(observed))
    if split is not None:
        for key, cols in (("down", slice(None, split)), ("inject", slice(split, None))):
            parts = [_digest(value[:, cols].contiguous()) for value in actual]
            stats[key] = dict(
                variants=len(set(parts)),
                first_digest=parts[0],
                matches_live=parts.count(_digest(observed[:, cols].contiguous())),
            )
    return stats


def _tree_dot(x_t, w_t):
    """FP32 control only. K-major means both halves of every add are contiguous."""
    if (
        x_t.ndim != 2
        or w_t.ndim != 2
        or x_t.device != w_t.device
        or x_t.dtype != torch.float32
        or w_t.dtype != torch.float32
        or not x_t.is_contiguous()
        or not w_t.is_contiguous()
        or len(x_t) != len(w_t)
        or len(x_t) not in (2048, 8192)
        or not 1 <= x_t.shape[1] <= 16
        or not 1 <= w_t.shape[1] <= 272
    ):
        raise ValueError("Expected contiguous FP32 short projection operands in K-major order")
    outputs = []
    for rows in x_t.split(4, dim=1):
        # At most 8192 * 4 * 272 floats in the initial product. Do not
        # accumulate in-place: the input halves must outlive each add.
        sums = rows.contiguous().unsqueeze(2) * w_t.unsqueeze(1)
        while len(sums) > 1:
            half = len(sums) // 2
            sums = sums[:half] + sums[half:]
        outputs.append(sums[0])
    return torch.cat(outputs, dim=0)


def _host_tree(inputs, weight):
    """Independent layout: one input row at a time, K in the last dimension."""
    outputs = []
    for row in inputs:
        work = weight * row
        while work.shape[-1] > 1:
            left, right = work.chunk(2, dim=-1)
            work = left + right
        outputs.append(work[:, 0])
    return torch.stack(outputs)


@torch.inference_mode()
def fixed_k_control(inputs, host, observed, device, repeats, split=None):
    """Compare the device reduction, its cast, and the original GEMM separately."""
    if (
        inputs.device.type != "cpu"
        or host.device.type != "cpu"
        or observed.device.type != "cpu"
        or inputs.dtype != torch.float16
        or observed.dtype != torch.float16
        or host.dtype not in (torch.float16, torch.bfloat16)
        or inputs.ndim != 2
        or host.ndim != 2
        or observed.ndim != 2
        or not 1 <= len(inputs) <= 16
        or type(repeats) is not int
        or not 2 <= repeats <= 64
        or inputs.shape[1] != host.shape[1]
        or len(observed) != len(inputs)
        or (host.shape, observed.shape[1], split) not in (((128, 2048), 128, None), ((272, 8192), 260, 256))
        or not torch.isfinite(observed).all()
    ):
        raise ValueError("Expected frozen TP8 shared or HC observations")
    # Never interpret BF16 storage as FP16. The diagnostic's inputs are
    # exact FP32 expansions; the live projection is not converted or replaced.
    x, w = inputs.float(), host[: observed.shape[1]].float()
    cpu = _host_tree(x, w)
    reference = x.double() @ w.double().T
    if not torch.isfinite(cpu).all() or not torch.isfinite(reference).all():
        raise ValueError("Non-finite fixed-tree reference")
    x_t, w_t = (v.T.contiguous().to(device, copy=True) for v in (x, w))
    batch = [_tree_dot(x_t, w_t) for _ in range(repeats)]
    rounded = [value.half() for value in batch]
    raw = torch.stack([value.cpu() for value in batch])
    actual = torch.stack([value.cpu() for value in rounded])
    if not torch.isfinite(raw).all() or raw.shape != (repeats, *cpu.shape):
        raise ValueError("Invalid fixed-tree output")
    if any(_digest(t.cpu()) != _digest(v.T.contiguous()) for t, v in ((x_t, x), (w_t, w))):
        raise ValueError("Fixed-tree operands changed")
    stats = _summarize(actual, reference, observed, split)
    digests = [_digest(row) for row in raw]
    stats.update(
        fp32_variants=len(set(digests)),
        fp32_first_digest=digests[0],
        fp32_matches_cpu=digests.count(_digest(cpu)),
        fp32_max_abs_to_cpu=(raw - cpu).abs().max().item(),
        fp32_max_abs_to_fp64=(raw.double() - reference).abs().max().item(),
        cast_mismatches=int((actual.view(torch.int16) != raw.half().view(torch.int16)).sum()),
        rounded_reference_mismatches=int((actual[0] != reference.half()).sum()),
    )
    return stats


@torch.inference_mode()
def frozen_projection(layer, method_type, inputs, observed, *, padding=0, split=None, repeats=64, fixed_k=False):
    """Repeat only a local, bias-free GEMM, never the parallel layer's forward."""
    weight, method = layer.weight.detach(), layer.quant_method
    if (
        type(method) is not method_type
        or layer.bias is not None
        or "apply" in vars(method)
        or layer.custom_op is not None
        or layer.gather_output
        or inputs.device.type != "cpu"
        or observed.device.type != "cpu"
        or inputs.ndim != 2
        or weight.ndim != 2
        or weight.shape[1] != inputs.shape[1]
        or not 0 <= padding < weight.shape[0]
        or observed.shape != (len(inputs), weight.shape[0] - padding)
        or (split is not None and not 0 < split < observed.shape[1])
        or not 1 <= len(inputs) <= 16
        or not 2 <= repeats <= 128
        or any(t.dtype != torch.float16 for t in (inputs, observed))
        or not (
            weight.dtype == torch.float16
            or (split == 256 and padding == 12 and weight.shape == (272, 8192) and weight.dtype == torch.bfloat16)
        )
    ):
        raise ValueError(
            f"Expected unmodified local projection and FP16 CPU observations; got {type(layer).__name__} "
            f"{type(method).__name__}, override={'apply' in vars(method)}, "
            f"custom={type(getattr(layer, 'custom_op', None)).__name__}, "
            f"gather={layer.gather_output}, bias={layer.bias is not None}, "
            f"layouts={[(list(t.shape), str(t.dtype), str(t.device)) for t in (weight, inputs, observed)]}"
        )
    n, width = observed.shape
    # Qwen4 constructs HC with BF16 parameters even for FP16 activations.
    # Use the loaded weight and its dispatch unchanged, including on the NPU.
    host = weight.cpu().contiguous()
    reference = inputs.double() @ host[:width].double().T
    if not torch.isfinite(reference).all() or not torch.isfinite(observed).all():
        raise ValueError("Invalid frozen projection reference")
    x = inputs.to(weight.device, copy=True)
    result = dict(
        rows=n,
        repeats=repeats,
        shape=list(weight.shape),
        weight_dtype=str(host.dtype),
        method=type(method).__name__,
        input=_digest(inputs),
        weight=_digest(host),
        observed=_digest(observed),
    )
    for size in (n, 64, 128):
        name = "original" if size == n else f"pad{size}"
        arg = x if size == n else F.pad(x, (0, 0, 0, size - n))

        def run(arg=arg):
            y = method.apply(layer, arg, bias=None)
            if y.shape != (len(arg), len(weight)) or y.device != weight.device:
                raise ValueError("Unexpected frozen projection output shape or device")
            return y[:n, :width]

        result[name] = measure(run, reference, repeats, observed=observed, split=split)
        if _digest(arg[:n].cpu()) != result["input"] or (size > n and arg[n:].cpu().count_nonzero()):
            raise ValueError("Frozen projection input changed")
        if _digest(layer.weight.detach().cpu().contiguous()) != result["weight"]:
            raise ValueError("Frozen projection weight changed")
    if fixed_k:
        result["fixed_k"] = fixed_k_control(inputs, host, observed, weight.device, repeats, split)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), default=0)
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 128:
        parser.error("Use 2..128 repeats")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.models.qwen4_exp import hc_910a

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated 910A")
    torch.npu.set_device(0)
    x, weights = load_projection(args.model, args.rank, hc_910a)
    expected = x.cpu().double() @ weights.double().T
    print("QKVZ_INPUT", _digest(x.cpu()), flush=True)
    w = weights.npu()
    for n in (5, 1, 2, 4):
        for name, fn in layouts(x[:n], w):
            result = measure(fn, expected[:n], args.repeats)
            result.update(rank=args.rank, rows=n, layout=name, repeats=args.repeats)
            print("QKVZ_RESULT", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
