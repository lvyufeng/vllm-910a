# SPDX-License-Identifier: Apache-2.0
"""Read-only CPU audit of Qwen4-35B-A3B target HC coefficients, not a forward pass."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

if __package__:
    from .short_projection_910a import scaled_hc_weight
else:
    from short_projection_910a import scaled_hc_weight


BRANCHES = ("attn", "mlp")
PARTS = (("input_mix_weight_down", 256), ("block_inject_weight", 4))


def _paths(index, layer, branch):
    prefix = f"model.language_model.layers.{layer}.{branch}_hyper_connection."
    for part, rows in PARTS:
        key = prefix + part + ".weight"
        name = index.get(key)
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Missing or invalid local shard for {key}")
        yield key, name, rows


def _load(root, paths):
    parts = []
    for key, name, rows in paths:
        with safe_open(root / name, framework="pt", device="cpu") as reader:
            view = reader.get_slice(key)
            if view.get_shape() != [rows, 8192] or view.get_dtype() != "BF16":
                raise ValueError(f"Expected BF16 [{rows},8192] at {key}")
            parts.append(reader.get_tensor(key))
    return torch.cat(parts)


def _pad(w):
    return torch.nn.functional.pad(w, (0, 0, 0, 12))


@torch.inference_mode()
def inspect_site(weight):
    if weight.shape != (260, 8192) or weight.dtype != torch.bfloat16 or weight.device.type != "cpu":
        raise ValueError("Expected [260,8192] live CPU BF16 coefficients")
    source = weight.float()
    if not torch.isfinite(source).all():
        raise ValueError("Non-finite HC coefficient")
    magnitude = source.abs()
    minimum = magnitude.masked_fill(magnitude == 0, float("inf")).amin(1)
    # Predict rejected rows, then compare with the actual all-or-nothing encoder.
    exponent = torch.frexp(minimum.masked_fill(minimum.isinf(), 1)).exponent
    shifts = (-13 - exponent).clamp_min(0)
    wide = torch.ldexp(source, shifts[:, None])
    fp16 = wide.half()
    threshold = torch.finfo(torch.float16).tiny
    normal = (source == 0) | (fp16.abs() >= threshold)
    ok = (normal & fp16.isfinite() & (fp16.float() == wide)).all(1) & (shifts <= 24)
    padded = _pad(weight)
    try:
        packed, inverse, actual = scaled_hc_weight(padded)
    except ValueError:
        if ok.all():
            raise
    else:
        restored = packed[:260].float() * inverse[:260, None]
        if (
            not ok.all()
            or not torch.equal(actual, shifts)
            or not torch.equal(restored.view(torch.int32), source.view(torch.int32))
        ):
            raise AssertionError("HC row range prediction disagrees with encoder")

    # Test representability only, not the sum of two separately rounded dot products.
    bands = []
    combined = torch.zeros_like(source)
    for mask in (magnitude < threshold, magnitude >= threshold):
        try:
            packed, inverse, actual = scaled_hc_weight(_pad(weight.masked_fill(mask, 0)))
        except ValueError:
            break
        bands.append(int(actual.max()))
        combined.add_(packed[:260].float() * inverse[:260, None])
    return dict(
        digest=hashlib.blake2b(padded.view(torch.uint8).numpy(), digest_size=16).hexdigest(),
        min_nonzero=float(minimum.min()) if minimum.isfinite().any() else None,
        max_abs=float(magnitude.max()),
        direct_loss=int((source.half().float() != source).sum()),
        shift=[int(shifts.min()), int(shifts.max())],
        bad_rows=(~ok).nonzero().flatten().tolist(),
        band_exponents=bands,
        bands_exact=len(bands) == 2 and torch.equal(combined, source),
    )


def audit(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    # Validate all target keys before reading any weights. Do not include the draft model.
    plan = [(i, b, list(_paths(index, i, b))) for i in range(40) for b in BRANCHES]
    return [dict(layer=i, branch=b, **inspect_site(_load(root, paths))) for i, b, paths in plan]


def summarize(rows):
    if len(rows) != 80 or {(r["layer"], r["branch"]) for r in rows} != {
        (i, b) for i in range(40) for b in BRANCHES
    }:
        raise ValueError("Expected exactly 80 distinct HC projections")
    return dict(
        sites=len(rows),
        direct_exact=sum(r["direct_loss"] == 0 for r in rows),
        direct_loss=sum(r["direct_loss"] for r in rows),
        scaled_exact=sum(not r["bad_rows"] for r in rows),
        rejected={f"{r['layer']}.{r['branch']}": r["bad_rows"] for r in rows if r["bad_rows"]},
        two_band_exact=sum(r["bands_exact"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Trusted local checkpoint directory")
    args = parser.parse_args()
    rows = audit(args.model.resolve(strict=True))
    print(json.dumps(dict(summary=summarize(rows), projections=rows), allow_nan=False))


if __name__ == "__main__":
    main()
