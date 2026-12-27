# SPDX-License-Identifier: Apache-2.0
"""Isolate the first Qwen4 HC RMS reduction, without starting a TP group."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

if __package__:
    from .qwen4_drift import _digest
else:
    from qwen4_drift import _digest


def load_example(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.language_model."
    key = prefix + "embed_tokens.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as reader:
        data = reader.get_slice(key)
        if data.get_shape() != [248320, 2048]:
            raise ValueError("Expected Qwen4-35B-A3B token embedding")
        x = torch.cat([data[i : i + 1] for i in (760, 6511, 314, 9338, 369)]).half()
    key = prefix + "layers.0.attn_hyper_connection.hc_norm.weight"
    with safe_open(model / index[key], framework="pt", device="cpu") as reader:
        weight = reader.get_tensor(key).half().reshape(1, 4, 2048)
    return x.repeat(1, 4).view(5, 4, 2048), weight


def check_mean(x, weight, reduce, repeats, device):
    # The input and weights stay fixed for all calls. All error
    # measurements and digest comparisons run on CPU after device execution.
    gt = x.double().square().mean(-1, keepdim=True)
    reference = (x.double() * torch.rsqrt(gt + 1e-6) * (1 + weight.double())).half()
    xf, w = x.to(device).float(), weight.to(device).float()
    means, norms = set(), set()
    max_rel_mean = max_abs = 0.0
    for _ in range(repeats):
        mu = reduce(xf)
        y = xf * torch.rsqrt(mu + 1e-6)
        out = (y + y * w).half().cpu()
        mu = mu.cpu()
        torch.testing.assert_close(mu.double(), gt, rtol=1e-6, atol=0)
        torch.testing.assert_close(out, reference, rtol=0.0011, atol=2e-6)
        means.add(_digest(mu))
        norms.add(_digest(out))
        max_rel_mean = max(max_rel_mean, float(((mu.double() - gt).abs() / gt.clamp_min(1e-30)).max()))
        max_abs = max(max_abs, float((out - reference).abs().max()))
    return dict(mean_variants=len(means), norm_variants=len(norms), max_rel_mean=max_rel_mean, max_fp16_err=max_abs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 5, 8, 9, 16])
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 512 or any(not 1 <= n <= 128 for n in args.rows):
        parser.error("Require 1..128 rows and 2..512 repeats")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.models.qwen4_exp.hc_910a import _mean_square

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated Ascend 910A")
    torch.npu.set_device(0)
    x, weight = load_example(args.model)
    print("HC_INPUT", _digest(x), flush=True)
    methods = {"original": lambda t: t.square().mean(-1, keepdim=True), "candidate": _mean_square}
    failed = []
    for n in args.rows:
        data = x.repeat((n + 4) // 5, 1, 1)[:n]
        for name, method in methods.items():
            summary = check_mean(data, weight, method, args.repeats, "npu:0")
            print("HC_RESULT", json.dumps(dict(method=name, rows=n, repeats=args.repeats, **summary)), flush=True)
            if name == "candidate" and (summary["mean_variants"] != 1 or summary["norm_variants"] != 1):
                failed.append(n)
    if failed:
        raise RuntimeError(f"Candidate HC normalization varied at row counts {failed}")


if __name__ == "__main__":
    main()
