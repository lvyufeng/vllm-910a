# SPDX-License-Identifier: Apache-2.0
"""Replay one real layer-0 TP8 GDN shard with fixed QKVZ and BA, without HCCL."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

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
        name: dict(variants=len(v), max_abs=max_abs[name], first=_digest(first[name])) for name, v in variants.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), default=4)
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 128:
        parser.error("Use 2..128 repeats")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.attention import gdn_910a as gdn
    from vllm_ascend.models.qwen4_exp import hc_910a as hc

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated 910A")
    torch.npu.set_device(0)
    layer, h, packed, ba = load_inputs(args.model, args.rank, hc)
    for n in (5, 4, 1):
        inputs = {name: _digest(x[:n].cpu()) for name, x in (("input", h), ("qkvz", packed), ("ba", ba))}
        stats = repeat(lambda: stages(gdn, layer, packed[:n], ba[:n]), args.repeats)
        result = dict(rank=args.rank, rows=n, repeats=args.repeats, inputs=inputs, stages=stats)
        print("GDN_RESULT", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
