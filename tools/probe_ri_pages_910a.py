# SPDX-License-Identifier: Apache-2.0
"""Exercise physical GDN addressing on synthetic padded pools, without an engine."""

import argparse
import json
import os
from functools import partial
from types import SimpleNamespace as NS

import torch

if __package__:
    from .ri_pages_910a import PagedGdn, _bitwise_equal, library
else:
    from ri_pages_910a import PagedGdn, _bitwise_equal, library


def pool(tp, spec, dim_first, dtype, device):
    """Shared allocation with canaries before, between and after the components."""
    heads, width = 32 // tp, 8192 // tp
    span = 3 + int(spec)
    row_bytes = span * width * 2
    depth = torch.empty((), device="cpu", dtype=dtype).element_size()
    page = row_bytes + heads * 128**2 * depth + 128
    raw = torch.full((7, page), 91, dtype=torch.uint8, device=device)
    conv = raw[:, 32 : 32 + row_bytes].view(torch.float16)
    conv = conv.view(7, width, span) if dim_first else conv.view(7, span, width)
    state = raw[:, 64 + row_bytes : -64].view(dtype).view(7, heads, 128, 128)
    return raw, conv, state


def forward(gdn, owner, tensors, slots, resume, *, fresh=False):
    x, b, a, z = tensors
    n, spec = len(x), len(slots) == 2
    md = NS(
        num_actual_tokens=n,
        checkpoint=None,
        num_prefills=int(fresh),
        num_decodes=int(not spec and not fresh),
        num_spec_decodes=int(spec),
        num_spec_decode_tokens=n if spec else 0,
        non_spec_query_start_loc=[0, n],
        non_spec_state_indices_tensor=slots,
        has_initial_state=[not fresh],
        spec_state_indices_tensor=[slots] if spec else None,
        spec_query_start_loc=[0, n] if spec else None,
        num_accepted_tokens=[resume],
    )
    result = torch.full_like(z, float("nan"))
    gdn.forward_core_910a(owner, x, b, a, result, z=z, metadata=md)
    return result


def _case(tp, spec, dim_first, dtype, device, *, seed=36):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    heads, width = 32 // tp, 8192 // tp

    def rand(*shape):
        return torch.randn(shape, device="cpu", generator=rng).mul_(0.1).half().to(device)

    def inputs(n):
        return rand(n, width + 128)[:, :width], *rand(n, 2 * heads).chunk(2, -1), rand(n, heads, 128)

    raw, conv, state = pool(tp, spec, dim_first, dtype, device)
    expected, ref_conv, ref_state = pool(tp, spec, dim_first, dtype, device)
    conv.copy_(rand(*conv.shape))
    state.copy_(rand(*state.shape))
    expected.copy_(raw)
    layer = NS(
        num_k_heads=16,
        num_v_heads=32,
        tp_size=tp,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        conv1d=NS(weight=rand(width, 1, 4), bias=None),
        activation="silu",
        A_log=rand(heads).float(),
        dt_bias=rand(heads),
        num_spec=int(spec),
        kv_cache=(conv, state),
        norm=NS(group_size=None, activation="sigmoid", norm_before_gate=True, eps=1e-6, weight=rand(128)),
    )
    reference = NS(**dict(vars(layer), kv_cache=(ref_conv, ref_state)))
    return raw, layer, expected, reference, inputs


def _schedule(spec):
    # A tail writes only the first column. Reassign its first page to a
    # fresh prompt and reuse the already recorded two-row graph.
    for slots, resume, n in (
        ((5, 2), 1, 2),
        ((3, 6), 1, 2),
        ((5, 2), 2, 2),
        ((3, 6), 1, 2),
        ((5, 2), 2, 1),
        ((5,), 1, 3),
        ((5, 4), 1, 2),
        ((5, 4), 2, 1),
    ):
        if not spec and n != 3:
            slots, resume, n = slots[:1], 1, 1
        yield slots, resume, n


@torch.inference_mode()
def verify(gdn, lib, tp, spec, dim_first, dtype, device, *, factory=PagedGdn, check=True):
    raw, layer, expected, reference, inputs = _case(tp, spec, dim_first, dtype, device)
    op = factory(gdn, lib, verify=check)
    layer._ri_pages_910a = partial(op, layer)
    try:
        for i, (slots, resume, n) in enumerate(_schedule(spec)):
            fresh = n == 3
            operands = inputs(n)
            target = forward(gdn, reference, operands, slots, resume, fresh=fresh)
            got = forward(gdn, layer, operands, slots, resume, fresh=fresh)
            if not _bitwise_equal(target, got) or not _bitwise_equal(expected, raw):
                raise AssertionError(f"Page pool, padding or gated output differs at step {i}")
        report = op.stats()
        count = 2 if spec else 1
        if report != dict(
            calls=7,
            verify_calls=7 if check else count,
            sites=1,
            rows=12 if spec else 7,
            graphs=count,
            second_column=3 if spec else 0,
            remaps=5 if spec else 4,
        ):
            raise AssertionError(f"Incomplete physical page exercise: {report}")
        return report
    finally:
        op.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, help="Locally built trusted lib910a_pages.so")
    args = parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("Set TASK_QUEUE_ENABLE=0 before starting this probe")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.attention import gdn_910a

    if torch_npu.npu.get_soc_version() != 102 or torch.npu.device_count() != 1:
        parser.error("Select one allocated Ascend 910A")
    torch.npu.set_device(0)
    lib = library(args.library)
    for tp in (8, 4):
        for spec in (True, False):
            for ds in (False, True):
                for dtype in (torch.float32, torch.float16):
                    result = verify(gdn_910a, lib, tp, spec, ds, dtype, "npu:0", check=not ds)
                    print(
                        "RI_PAGES_OK",
                        json.dumps(dict(tp=tp, spec=spec, ds=ds, dtype=str(dtype), **result)),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
