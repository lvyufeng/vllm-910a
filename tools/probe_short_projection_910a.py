# SPDX-License-Identifier: Apache-2.0
"""Check a standalone 910A FP16 Cube projection, not generation or a speedup claim."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

if __package__:
    from .probe_projection_910a import _digest, _summarize, load_projection
    from .short_projection_910a import banded_hc_weight, restore_hc
    from .short_projection_910a import ShortProjection, exact_hc_weight, pack, scaled_hc_weight
else:
    from probe_projection_910a import _digest, _summarize, load_projection
    from short_projection_910a import banded_hc_weight, restore_hc
    from short_projection_910a import ShortProjection, exact_hc_weight, pack, scaled_hc_weight


def shard_qkv(q, k, v, rank):
    # TP8: two packed query+gate heads per rank, four replicas per KV head.
    if (
        type(rank) is not int
        or not 0 <= rank < 8
        or q.shape != (8192, 2048)
        or k.shape != (512, 2048)
        or v.shape != k.shape
        or any(t.device.type != "cpu" or t.dtype != torch.float16 for t in (q, k, v))
    ):
        raise ValueError("Expected Qwen4 TP8 QSA Q/gate, K and V weights")
    return torch.cat([q.chunk(8)[rank], k.chunk(2)[rank // 4], v.chunk(2)[rank // 4]])


def examples(model, rank, hc):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def weight(path):
        key = "model.language_model.layers." + path + ".weight"
        with safe_open(model / index[key], framework="pt", device="cpu") as reader:
            return reader.get_tensor(key).half()

    x, qkvz = load_projection(model, rank, hc)
    x = x.detach().cpu().contiguous()
    if x.shape != (5, 2048) or x.dtype != torch.float16:
        raise ValueError("Expected the first five-token attention input")
    yield "layer0.gdn", x, qkvz
    # These two controls use real weights but *reuse* the first GDN input.
    # They are not the activations seen by the shared expert or by layer 3.
    parts = [weight(f"0.mlp.shared_expert.{p}_proj") for p in ("gate", "up")]
    if any(w.shape != (512, 2048) for w in parts):
        raise ValueError("Expected two 512-row shared weights")
    yield "layer0.shared_proxy", x, torch.cat([w.chunk(8)[rank] for w in parts])
    q, k, v = [weight(f"3.self_attn.{p}_proj") for p in "qkv"]
    yield "layer3.qsa_proxy", x, shard_qkv(q, k, v, rank)


def check_integer(op, weight, rows):
    if (
        weight.device.type != "cpu"
        or rows.device.type != "cpu"
        or rows.dtype != torch.float16
        or weight.dtype != torch.float16
        or rows.shape != (16, op.k)
        or weight.shape != (op.n, op.k)
        or any(not torch.equal(t, t.round()) or not t.abs().max() <= 3 for t in (weight, rows))
    ):
        raise ValueError("Expected small integer-valued CPU FP16 operands")
    expected = (rows.double() @ weight.double().T).float()
    for n in (1, 16, 5, 2, 4):
        actual = op(rows[:n].to(op.device)).cpu()
        if actual.dtype != torch.float32 or not torch.equal(actual, expected[:n]):
            raise AssertionError(f"Wrong integer projection at {n}x{op.k}x{op.n}")
        # Reuse after 16 rows deliberately leaves unrelated padding in scratch.
        live = op.az[:, :n].cpu().permute(1, 0, 2).reshape(n, op.k)
        if not torch.equal(live, rows[:n]):
            raise AssertionError("Wrong live activation tile")
    if not torch.equal(op.weight.cpu(), pack(weight)):
        raise AssertionError("Packed weight changed")


def check_results(raw, rounded, baseline, x, weight, observed=None):
    ref = x.double() @ weight.double().T
    size = (len(raw), *ref.shape)
    if (
        raw.dtype != torch.float32
        or raw.shape != size
        or len(raw) < 2
        or rounded.shape != size
        or baseline.shape != size
        or not torch.isfinite(raw).all()
        or not torch.isfinite(ref).all()
    ):
        raise ValueError("Incomplete or invalid FP32 projection results")
    # Gross numerical guard separate from repeatability and final FP16 rounding.
    bound = (x.double().abs() @ weight.double().abs().T) * 2e-5 + 1e-7
    delta = (raw.double() - ref).abs()
    if (delta > bound).any():
        raise AssertionError(f"FP32 projection outside numerical guard: max_abs={float(delta.max())}")
    variants = len({_digest(a) for a in raw})
    if not torch.equal(rounded.view(torch.int16), raw.half().view(torch.int16)):
        raise AssertionError("Host and device FP16 rounding differ")
    result = dict(
        baseline=_summarize(baseline, ref, observed, None),
        cube=_summarize(rounded, ref, observed, None),
        fp32_variants=variants,
        fp32_digest=_digest(raw[0]),
        max_abs_fp32=float(delta.max()),
        different_from_rounded_fp64=int((rounded[0] != ref.half()).sum()),
    )
    if variants != 1 or result["cube"]["variants"] != 1:
        raise AssertionError(f"Non-repeatable Cube result: {result}")
    return result


def time_us(fn, stream, iters):
    for _ in range(5):
        fn()
    stream.synchronize()
    times = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        stream.synchronize()
        times.append((time.perf_counter_ns() - start) / (iters * 1000))
    return round(statistics.median(times), 2)


def _check_bands(raw, merged, host, weight, inverse, split):
    """Independently check both partial products and the FP32 merge, even if FP16 hides it."""
    cols = [*split, *range(260, 260 + len(split))]
    partials = raw[:, cols] * inverse[cols]
    decoded = weight[cols].double() * inverse[cols, None].double()
    ref = host.double() @ decoded.T
    error = (ref - partials.double()).abs()
    bound = 2e-5 * (host.double().abs() @ decoded.abs().T) + 1e-7
    if not torch.isfinite(partials).all() or (error > bound).any():
        raise AssertionError("Bad HC partial products")
    first, second = partials.chunk(2, dim=1)
    combined = first + second
    if not torch.equal(merged[:, split].view(torch.int32), combined.view(torch.int32)):
        raise AssertionError("Device HC merge differs from FP32 addition")
    return dict(
        split_rows=list(split),
        partial_max_abs=float(error.max()),
        auxiliary_nonzero=int(second.count_nonzero()),
        merged_fp32_changes=int((combined != first).sum()),
        merged_fp16_changes=int((combined.half() != first.half()).sum()),
    )


@torch.inference_mode()
def measure(op, host, weight, baseline, repeats, iters, *, observed=None, width=None, inverse=None, split=()):
    width = op.n if width is None else width
    if (
        not 1 <= len(host) <= 16
        or host.shape != (len(host), op.k)
        or host.dtype != torch.half
        or host.device.type != "cpu"
        or weight.shape != (op.n, op.k)
        or weight.dtype != torch.half
        or weight.device.type != "cpu"
        or not 1 <= width <= op.n
        or not 2 <= repeats <= 128
        or not 1 <= iters <= 100
        or (observed is not None and (observed.shape != (len(host), width) or observed.dtype != torch.half))
    ):
        raise ValueError("Invalid frozen projection comparison")
    ref_weight = weight[:width]
    if split and inverse is None:
        raise ValueError("HC partial products require inverse scales")
    host_inverse = inverse
    if inverse is not None:
        if (
            inverse.device.type != "cpu"
            or inverse.dtype != torch.float32
            or inverse.shape != (op.n,)
            or (op.n, op.k, width) != (272, 8192, 260)
            or not torch.isfinite(inverse).all()
            or (inverse <= 0).any()
        ):
            raise ValueError("Invalid HC inverse scales")
        ref_weight = ref_weight.float() * inverse[:width, None]
        for lane, row in enumerate(split, 260):
            ref_weight[row].add_(weight[lane].float() * inverse[lane])
        inverse = inverse.to(op.device, copy=True)

    snapshot = []

    def project(x):
        y = op(x)
        if split and not snapshot:
            snapshot.append(y.clone())
        return y if inverse is None else restore_hc(y, inverse, split)

    x = host.contiguous().to(op.device, copy=True)
    controls = [baseline(x) for _ in range(repeats)]
    raw = [project(x) for _ in range(repeats)]
    rounded = [v.half() for v in raw]

    def collect(batch):
        return torch.stack([v.detach().cpu()[:, :width] for v in batch])

    scores = collect(raw)
    report = check_results(scores, collect(rounded), collect(controls), host, ref_weight, observed)
    if split:
        if any(t.cpu()[:, width:].count_nonzero() for t in raw):
            raise AssertionError("Nonzero HC alignment output after merge")
        report.update(_check_bands(snapshot[0].cpu(), scores[0], host, weight, host_inverse, split))
    report.update(
        input=_digest(host.contiguous()),
        weight=_digest(weight.contiguous()),
        rows=len(host),
        k=op.k,
        n=op.n,
        live_columns=width,
        repeats=repeats,
        iters=iters,
        baseline_us=time_us(lambda: baseline(x), op.stream, iters),
        cube_us=time_us(lambda: project(x).half(), op.stream, iters),
    )
    if _digest(x.cpu()) != report["input"] or not torch.equal(op.weight.cpu(), pack(weight)):
        raise AssertionError("Projection operands changed")
    return report, scores[0]


@torch.inference_mode()
def frozen(inputs, weight, observed, baseline, library, device, *, hc=False, repeats=64, iters=20):
    """For post-generation TP checks only. Never replace a layer with this callable."""
    if hc:
        weight = exact_hc_weight(weight)
    op = ShortProjection(weight, library, device)
    return measure(op, inputs, weight, baseline, repeats, iters, observed=observed, width=260 if hc else op.n)[0]


@torch.inference_mode()
def frozen_sites(layers, values, method_type, library, *, scale_hc=False, band_hc=False):
    """Recheck only local GEMMs after all TP8 requests and observer hooks have finished."""
    if band_hc and not scale_hc:
        raise ValueError("Banded HC requires the scaled HC control")
    result = {}
    count = len(values["0.layer.0.attn.input"])

    def check(name, projection, inputs, observed, shape, *, hc=False, banded=False):
        method, weight = projection.quant_method, projection.weight
        if (
            type(method) is not method_type
            or "apply" in vars(method)
            or projection.bias is not None
            or projection.custom_op is not None
            or projection.gather_output
            or projection.tp_size != (1 if hc else 8)
            or weight.shape != shape
            or weight.dtype != (torch.bfloat16 if hc else torch.float16)
            or not 1 <= count <= 16
            or inputs.shape != (count, shape[1])
            or observed.shape != (count, 260 if hc else shape[0])
            or any(
                t.device.type != "cpu" or t.dtype != torch.half or not torch.isfinite(t).all()
                for t in (inputs, observed)
            )
        ):
            raise ValueError(f"Unexpected TP8 projection or frozen operands: {name}")
        host = weight.detach().to("cpu", copy=True).contiguous()
        data = dict(source_weight=_digest(host), source_dtype=str(host.dtype), observed=_digest(observed))
        if hc:
            active = host[:260].float()
            if not torch.isfinite(active).all():
                raise ValueError("Non-finite HC weight")
            lost = int((active.half().float() != active).sum())
            if lost and not scale_hc:
                result[name] = dict(**data, input=_digest(inputs), rejected_lossy_values=lost)
                return

        def baseline(x):
            y = method.apply(projection, x, bias=None)
            if y.shape != (count, shape[0]) or y.device != x.device or y.dtype != torch.half:
                raise ValueError(f"Unexpected frozen baseline output: {name}")
            return y

        if hc and scale_hc:
            if banded:
                scaled, inverse, shift, split = banded_hc_weight(host)
                if split != (69,):
                    raise ValueError("Expected the audited Qwen4 layer 3 MLP HC outlier at row 69")
                shift = shift[:261]
            else:
                scaled, inverse, shift = scaled_hc_weight(host)
                split = ()
            op = ShortProjection(scaled, library, weight.device)
            stats, _ = measure(
                op, inputs, scaled, baseline, 64, 20, observed=observed, width=260, inverse=inverse, split=split
            )
            data.update(
                direct_loss=lost, shift_range=[int(shift.min()), int(shift.max())], inverse=_digest(inverse)
            )
        else:
            stats = frozen(inputs, host, observed, baseline, library, weight.device, hc=hc)
        if projection.weight is not weight or _digest(weight.detach().cpu().contiguous()) != data["source_weight"]:
            raise AssertionError(f"Source projection changed: {name}")
        result[name] = dict(**data, **stats)

    for i, projection in ((0, layers[0].linear_attn.in_proj_qkvz), (3, layers[3].self_attn.qkv_proj)):
        tag = f"0.layer.{i}."
        name = tag + ("in_proj_qkvz" if i == 0 else "qkv_proj")
        check(name, projection, values[tag + "attn.input"], values[name], (1536, 2048))
    for i in (0, 1):
        tag = f"0.layer.{i}.shared."
        check(
            tag + "gate_up",
            layers[i].mlp.shared_expert.gate_up_proj,
            values[tag + "input"],
            values[tag + "gate_up"],
            (128, 2048),
        )
    for i, branch in [(2, "attn"), (3, "mlp")] if band_hc else [(2, "attn")]:
        hc = getattr(layers[i], branch + "_hyper_connection")
        if (hc.hc_lowrank, hc.hc_count, hc.pad_size) != (256, 4, 12):
            raise ValueError("Expected 256 down, 4 injection and 12 unused HC columns")
        tag = f"0.layer.{i}.hc.{branch}."
        check(
            tag + "down_inject",
            hc.input_mix_weight_down_block_inject,
            values[tag + "norm"],
            torch.cat([values[tag + "down"], values[tag + "inject"]], -1),
            (272, 8192),
            hc=True,
            banded=i == 3,
        )
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Trusted locally built lib910a_short.so")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), default=0)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 128 or not 1 <= args.iters <= 100:
        parser.error("Expected 2..128 repeats and 1..100 timing iterations")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.models.qwen4_exp import hc_910a

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated 910A")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    rng = torch.Generator().manual_seed(293)
    for n, k in ((16, 2048), (128, 2048), (1536, 2048), (272, 8192)):
        w, x = (torch.randint(-3, 4, (i, k), generator=rng).half() for i in (n, 16))
        check_integer(ShortProjection(w, args.library, device), w, x)
        print("SHORT_INTEGER_OK", n, k, flush=True)
    for site, host, w in examples(args.model, args.rank, hc_910a):
        op = ShortProjection(w, args.library, device)
        original = w.to(device)
        full = None
        for n in (5, 1, 2, 4):
            report, output = measure(op, host[:n], w, lambda x: F.linear(x, original), args.repeats, args.iters)
            if full is None:
                full = output
            if not torch.equal(full[:n].view(torch.int32), output.view(torch.int32)):
                raise AssertionError(f"Prefix changed when row count changed: {site} {n}")
            print(
                "SHORT_PROJECTION",
                json.dumps(dict(site=site, rank=args.rank, **report), allow_nan=False),
                flush=True,
            )
    print("SHORT_OK", flush=True)


if __name__ == "__main__":
    main()
