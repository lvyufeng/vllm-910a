# SPDX-License-Identifier: Apache-2.0
"""Independent CPU checks of the fixed-order shadow path, not a device benchmark."""

from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from tools import ri_order_910a as order
from tools import ri_segment_910a as segment


def _sum_last(values):
    while values.size(-1) > 1:
        left, right = values.chunk(2, dim=-1)
        values = left + right
    return values.squeeze(-1)


def _reference(x, weight):
    return torch.stack([_sum_last(row.float() * weight.float()) for row in x])


@pytest.mark.parametrize("width", [64, 128, 256, 512, 1024, 2048, 8192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_matrix_tree_preserves_alignment_and_source(width, dtype):
    gen = torch.Generator().manual_seed(201)
    x = torch.randn(2, 2 * width, generator=gen).half()[:, ::2]
    w = torch.randn(23, width, generator=gen).to(dtype)
    w[11:].fill_(float("nan"))
    expected = _reference(x, w[:11])
    op = order._Linear(NS(weight=w), 11, width, padding=12)
    assert op.matrix.dtype == torch.float32 and torch.equal(op.matrix.T, w[:11].float())
    assert torch.isnan(w[11:]).all()
    w.zero_()
    for n in [1, 2, 1]:
        assert segment._bitwise_equal(op(x[:n]), expected[:n].half())


def test_router_precast_is_read_instead_of_half_weight():
    x = torch.tensor([[1, 0, 0, 1]], dtype=torch.float16)
    w = torch.tensor([[1.0001, 0, 0, 1]])
    op = order._Linear(NS(weight=torch.zeros(1, 4).half(), weight_fp32=w), 1, 4, router=True)
    result = op(x)
    assert result.dtype == torch.float32 and torch.equal(result, _reference(x, w))
    assert not torch.equal(result, result.half().float())


def test_reject_bad_tree_geometry_or_invalid_weights():
    for t in [torch.zeros(0, 2), torch.zeros(7, 2), torch.zeros(2, 2).half()]:
        with pytest.raises(ValueError, match="power-of-two"):
            order._tree(t)
    with pytest.raises(ValueError, match="Non-finite"):
        order._Linear(NS(weight=torch.tensor([[float("inf")]])), 1, 1)
    with pytest.raises(ValueError, match="Unexpected"):
        order._Linear(NS(weight=torch.ones(4, 2), bias=torch.ones(4)), 4, 2)
    with pytest.raises(ValueError, match="one or two"):
        order._Linear(NS(weight=torch.ones(4, 2)), 4, 2)(torch.ones(3, 2).half())


@pytest.mark.parametrize("rows", [1, 2])
def test_expert_selection_is_not_frozen(rows):
    gen = torch.Generator().manual_seed(134)
    rand = partial(torch.randn, generator=gen)
    x = rand(rows, 32).half()
    layer = NS(w13_weight=rand(16, 16, 32).half(), w2_weight=rand(16, 32, 8).half())
    weights = rand(rows, 8).softmax(-1)
    ids = torch.arange(8 * rows).view(rows, 8).int()
    results = []
    for routes in (ids, 15 - ids, ids):
        expected = []
        for row, row_ids, row_weights in zip(x, routes, weights, strict=True):
            partials = []
            for idx, w in zip(row_ids, row_weights, strict=True):
                gate, up = _reference(row[None], layer.w13_weight[idx]).half().chunk(2, dim=-1)
                act = torch.nn.functional.silu(gate) * up
                partials.append(_reference(act, layer.w2_weight[idx])[0].half() * w.half())
            expected.append(_sum_last(torch.stack(partials, dim=-1).float()).half())
        got = order._routed(layer, x, weights, routes)
        assert segment._bitwise_equal(got, torch.stack(expected))
        results.append(got)
    assert not torch.equal(results[0], results[1]) and torch.equal(results[0], results[2])


@pytest.mark.parametrize("tp,rows", [(4, 1), (8, 2)])
def test_ordered_body_uses_real_geometry_and_private_history(tp, rows):
    from test_ri_segment import _layer

    hc = load_overlay("models/qwen4_exp/hc_910a.py")
    gdn = load_overlay("attention/gdn_910a.py")
    gen = torch.Generator().manual_seed(135)

    def weight(out, width, dtype=torch.float16):
        return NS(weight=(torch.randn(out, width, generator=gen) * 0.01).to(dtype))

    mix = NS(
        hc_lowrank=256,
        hc_count=4,
        pad_size=12,
        use_combine=True,
        config=NS(rms_norm_eps=1e-6),
        hc_norm=NS(weight=torch.zeros(8192)),
        input_mix_weight_down_block_inject=weight(272, 8192, torch.bfloat16),
        input_mix_weight_up=weight(8192, 256, torch.bfloat16),
    )
    attn = _layer(tp, rows == 2, 0, torch.float32, False)
    attn.in_proj_qkvz = weight(12288 // tp, 2048)
    attn.in_proj_ba = weight(64 // tp, 2048)
    attn.out_proj = weight(2048, 4096 // tp)
    size = 512 // tp
    shared = NS(gate_up_proj=weight(2 * size, 2048), down_proj=weight(2048, size), expert_gate=weight(1, 2048))

    def select(x, logits, enable_force_load_balance):
        assert not enable_force_load_balance and logits.shape == (rows, 256)
        return torch.full((rows, 8), 0.125), torch.arange(8).expand(rows, 8)

    routed = NS(
        _select_experts=select,
        w13_weight=weight(2 * size, 2048).weight.expand(256, -1, -1),
        w2_weight=weight(2048, size).weight.expand(256, -1, -1),
    )
    mlp = NS(
        experts=NS(gate=weight(256, 2048), routed_experts=routed),
        replicate_shared_expert=False,
        shared_expert=shared,
    )
    block = NS(attn_hyper_connection=mix, mlp_hyper_connection=mix, linear_attn=attn, mlp=mlp)
    execute = order.ordered_executor([block], hc, partial(segment._attention_core, gdn))
    pending = tuple(torch.randn(rows, width, generator=gen).half() for width in (8192, 2048, 4))
    conv, state = attn.kv_cache
    saved = [t.clone() for t in (*pending, conv, state)]
    sums = []

    def reduce(t):
        sums.append(t)
        return t * tp

    a, aw = execute(block, pending, conv[2, :3], state[2], reduce)
    b, bw = execute(block, pending, conv[2, :3], state[2], reduce)
    assert len(sums) == 4 and all(t.shape == (rows, 2048) for t in sums)
    assert len(aw) == rows + 1 and aw[0].shape == (rows + 2, 8192 // tp)
    assert not segment._measure([(*a, *aw)], [(*b, *bw)])
    assert all(torch.equal(t, s) for t, s in zip((*pending, conv, state), saved, strict=True))
