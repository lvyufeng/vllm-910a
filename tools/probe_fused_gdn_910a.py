# SPDX-License-Identifier: Apache-2.0
"""Compare the optional fused GDN recurrence with the original path on 910A.

The probe uses real Qwen4 GDN shapes (KV heads=2/4, K=V=128, FP16 projections
and gates, FP32 SSM states) and executes the existing ``forward_core_910a``
twice on cloned layers: once with the original FP32 recurrence and once with
the fused native path installed.  It covers dynamic state slots, state
updates across a prefill/decode pair and a consecutive k=1 speculative
accept/reject pair.

Usage:
    python tools/probe_fused_gdn_910a.py --library build/fused_gdn
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_layer(
    seed=0,
    tp_size=8,
    key_heads=16,
    value_heads=32,
    dk=128,
    dv=128,
    conv_kernel=4,
    slots=6,
    wide_conv=False,
    num_spec=0,
    device="cpu",
    dtype=torch.float16,
):
    local_k = key_heads // tp_size
    local_v = value_heads // tp_size
    channels = 2 * local_k * dk + local_v * dv
    gen = torch.Generator().manual_seed(seed)

    def weight(*shape):
        return torch.randn(*shape, generator=gen).to(dtype=dtype, device=device)

    conv = weight(slots, conv_kernel if wide_conv else conv_kernel - 1, channels)
    ssm = (torch.randn(slots, local_v, dv, dk, generator=gen) * 0.1).to(device)
    return SimpleNamespace(
        prefix="gdn",
        num_k_heads=key_heads,
        num_v_heads=value_heads,
        tp_size=tp_size,
        head_k_dim=dk,
        head_v_dim=dv,
        conv_kernel_size=conv_kernel,
        num_spec=num_spec,
        activation="silu",
        beta_scale=1.0,
        A_log=(torch.randn(local_v, generator=gen) * 0.25 - 1.5).to(device),
        dt_bias=(torch.randn(local_v, generator=gen) * 0.5).to(device),
        conv1d=SimpleNamespace(weight=weight(channels, 1, conv_kernel), bias=None),
        norm=SimpleNamespace(
            weight=weight(dv),
            eps=1e-6,
            activation="sigmoid",
            norm_before_gate=True,
            group_size=None,
        ),
        kv_cache=(conv, ssm),
    )


def make_metadata(**overrides):
    base = {
        "num_prefills": 0,
        "num_prefill_tokens": 0,
        "num_decodes": 0,
        "num_decode_tokens": 0,
        "num_spec_decodes": 0,
        "num_spec_decode_tokens": 0,
        "num_actual_tokens": 0,
        "checkpoint": None,
        "has_initial_state": None,
        "spec_sequence_masks": None,
        "spec_query_start_loc": None,
        "non_spec_query_start_loc": None,
        "spec_state_indices_tensor": None,
        "non_spec_state_indices_tensor": None,
        "spec_token_indx": None,
        "non_spec_token_indx": None,
        "num_accepted_tokens": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _inputs(layer, tokens, gen, device, dtype):
    local_k = layer.num_k_heads // layer.tp_size
    local_v = layer.num_v_heads // layer.tp_size
    channels = 2 * local_k * layer.head_k_dim + local_v * layer.head_v_dim

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=dtype)

    return (
        rand(tokens, channels),
        rand(tokens, local_v),
        rand(tokens, local_v),
        rand(tokens, local_v, layer.head_v_dim),
    )


def non_spec_script(device="cpu", dtype=torch.float16):
    """One prefill of two requests followed by a two-request decode step."""
    layer = make_layer(seed=3, device=device, dtype=dtype)
    gen = torch.Generator().manual_seed(101)
    x1, a1, b1, z1 = _inputs(layer, 5, gen, device, dtype)
    x2, a2, b2, z2 = _inputs(layer, 2, gen, device, dtype)
    prefill = make_metadata(
        num_prefills=2,
        num_prefill_tokens=5,
        num_actual_tokens=5,
        has_initial_state=torch.tensor([False, True]),
        prefill_state_indices=torch.tensor([3, 5]),
        prefill_query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([False, True]),
        non_spec_state_indices_tensor=torch.tensor([3, 5]),
        non_spec_query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
    )
    decode = make_metadata(
        num_decodes=2,
        num_decode_tokens=2,
        num_actual_tokens=2,
        non_spec_state_indices_tensor=torch.tensor([3, 5]),
        non_spec_query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    return layer, [(prefill, x1, b1, a1, z1), (decode, x2, b2, a2, z2)]


def spec_script(device="cpu", dtype=torch.float16):
    """k=1 spec: (accept 1, accept both), (accept both, reject), then a 1-token row."""
    layer = make_layer(seed=21, wide_conv=True, num_spec=1, device=device, dtype=dtype)
    gen = torch.Generator().manual_seed(202)
    steps = []
    for accepted in ([1, 2], [2, 1]):
        x, a, b, z = _inputs(layer, 4, gen, device, dtype)
        md = make_metadata(
            num_spec_decodes=2,
            num_spec_decode_tokens=4,
            num_actual_tokens=4,
            spec_sequence_masks=torch.tensor([True, True]),
            spec_query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
            spec_state_indices_tensor=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
            num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32),
            spec_token_indx=torch.arange(4, dtype=torch.int32),
            non_spec_token_indx=torch.empty(0, dtype=torch.int32),
        )
        steps.append((md, x, b, a, z))
        if len(steps) == 2:
            x, a, b, z = _inputs(layer, 1, gen, device, dtype)
            steps.append(
                (
                    make_metadata(
                        num_spec_decodes=1,
                        num_spec_decode_tokens=1,
                        num_actual_tokens=1,
                        spec_sequence_masks=torch.tensor([True]),
                        spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                        spec_state_indices_tensor=torch.tensor([[1, 2]], dtype=torch.int32),
                        num_accepted_tokens=torch.tensor([2], dtype=torch.int32),
                        spec_token_indx=torch.arange(1, dtype=torch.int32),
                        non_spec_token_indx=torch.empty(0, dtype=torch.int32),
                    ),
                    x,
                    b,
                    a,
                    z,
                )
            )
    return layer, steps


def run_forward(gdn, layer, md, x, b, a, z=None):
    out = torch.full(
        (x.shape[0], layer.num_v_heads // layer.tp_size, layer.head_v_dim),
        float("nan"),
        dtype=x.dtype,
        device=x.device,
    )
    gdn.forward_core_910a(layer, x, b, a, out, z=z, metadata=md)
    return out


def run_script(gdn, layer, steps):
    return [run_forward(gdn, layer, md, x, b, a, z) for md, x, b, a, z in steps]


def _diff(actual, expected):
    a = actual.detach().to("cpu", torch.float64)
    e = expected.detach().to("cpu", torch.float64)
    if a.shape != e.shape:
        raise RuntimeError(f"shape mismatch: {tuple(a.shape)} != {tuple(e.shape)}")
    if not torch.isfinite(a).all():
        raise RuntimeError("non-finite fused output")
    return a, e


def compare_script(gdn, fused, library, layer, steps, atol=2e-3, rtol=1e-2):
    """Run the script on cloned layers, with and without the fused hook."""
    reference_layer = copy.deepcopy(layer)
    fused_layer = copy.deepcopy(layer)
    initial_conv = [t.clone() for t in layer.kv_cache[0]]
    initial_ssm = [t.clone() for t in layer.kv_cache[1]]
    # Keep references to the state tensors: forward_core_910a updates them in
    # place, so these hold the post-execution values once both scripts finish.
    conv_ref = reference_layer.kv_cache[0]
    ssm_ref = reference_layer.kv_cache[1]
    conv_fused = fused_layer.kv_cache[0]
    ssm_fused = fused_layer.kv_cache[1]
    saved_hook = getattr(gdn, "_fused_ssm", None)
    old_controller = getattr(fused, "_controller", None)
    try:
        gdn._fused_ssm = None
        reference_outs = run_script(gdn, reference_layer, steps)
        fused.install(library)
        fused_outs = run_script(gdn, fused_layer, steps)
        stats = fused.stats()
    finally:
        fused.uninstall()
        if old_controller is not None:
            fused._controller = old_controller
        gdn._fused_ssm = saved_hook

    max_out = 0.0
    close = True
    for actual, expected in zip(fused_outs, reference_outs):
        a, e = _diff(actual, expected)
        max_out = max(max_out, (a - e).abs().max().item())
        close = close and torch.allclose(a, e, atol=atol, rtol=rtol)
    max_conv = 0.0
    max_ssm = 0.0
    for a, e in zip(conv_fused, conv_ref):
        x, y = _diff(a, e)
        max_conv = max(max_conv, (x - y).abs().max().item())
        close = close and torch.allclose(x, y, atol=atol, rtol=rtol)
    for a, e in zip(ssm_fused, ssm_ref):
        x, y = _diff(a, e)
        max_ssm = max(max_ssm, (x - y).abs().max().item())
        close = close and torch.allclose(x, y, atol=atol, rtol=rtol)
    state_changed = any(
        not torch.equal(before, after)
        for before, after in zip(initial_conv + initial_ssm, list(conv_fused) + list(ssm_fused))
    )
    return {
        "ok": bool(close),
        "state_changed": state_changed,
        "max_abs_output": max_out,
        "max_abs_conv": max_conv,
        "max_abs_ssm": max_ssm,
        "stats": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=REPO_ROOT / "build" / "fused_gdn",
        help="lib910a_gdn.so or its build directory",
    )
    parser.add_argument("--atol", type=float, default=2e-3)
    parser.add_argument("--rtol", type=float, default=1e-2)
    args = parser.parse_args()

    from check_environment import check

    check(device=True)
    import torch_npu  # noqa: F401
    from vllm_ascend.attention import fused_gdn_910a, gdn_910a

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("Select one allocated 910A")
    device = torch.device("npu", 0)
    torch.npu.set_device(0)

    installed = fused_gdn_910a.install(args.library, verify=True)
    print("VERIFY", json.dumps(installed["verify"], allow_nan=False), flush=True)
    fused_gdn_910a.uninstall()

    results = {}
    for name, builder in (("non_spec", non_spec_script), ("spec_k1", spec_script)):
        layer, steps = builder(device=device)
        metrics = compare_script(
            gdn_910a,
            fused_gdn_910a,
            args.library,
            layer,
            steps,
            atol=args.atol,
            rtol=args.rtol,
        )
        results[name] = metrics
        print(name.upper(), json.dumps(metrics, allow_nan=False), flush=True)
    if not all(
        metrics["ok"]
        and metrics["state_changed"]
        and metrics["stats"]["calls"] > 0
        and not metrics["stats"]["fallbacks"]
        for metrics in results.values()
    ):
        raise SystemExit("fused GDN output mismatch")


if __name__ == "__main__":
    main()
