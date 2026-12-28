# SPDX-License-Identifier: Apache-2.0
"""A CPU stand-in for the two-layer RI verification boundary, not an ACL test."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from tools import fast_worker_910a as fast
from tools import ri_segment_910a as ri


def _metadata(n, slots, resume):
    spec = len(slots) == 2
    return NS(
        num_prefills=0,
        num_decodes=int(not spec),
        num_spec_decodes=int(spec),
        num_actual_tokens=n,
        num_spec_decode_tokens=n if spec else 0,
        non_spec_query_start_loc=torch.tensor([0, n]),
        non_spec_state_indices_tensor=torch.tensor(slots),
        spec_state_indices_tensor=torch.tensor([slots]),
        spec_query_start_loc=torch.tensor([0, n]),
        num_accepted_tokens=torch.tensor([resume]),
        checkpoint=None,
    )


def test_only_checked_isolated_segments(monkeypatch):
    import argparse

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    parser = argparse.ArgumentParser()
    fast.add_options(parser)
    args = parser.parse_args(["--check-segment", "--check-fast"])
    vars(args).update(
        real=True,
        init_only=False,
        kv_cache_mib=256,
        max_tokens=8,
        mtp=True,
        tp_size=8,
        trace=None,
        trace_steps=None,
        trace_prefill=None,
        pd_role=None,
        pd_dir=None,
        int8_head=None,
        int8_moe=None,
    )
    assert fast.configuration(args) == {"segment": True}
    args.ri_gdn = True
    with pytest.raises(ValueError, match="alone"):
        fast.configuration(args)
    args.ri_gdn = args.check_fast = False
    with pytest.raises(ValueError, match="alone"):
        fast.configuration(args)
    with pytest.raises(ValueError, match="alone"):
        fast.FastWorker().install_fast_910a({"segment": True}, False)
    data = dict(calls=5, verify_calls=5, graphs=1, rows=10, prefills=1, second_column=3, remaps=0)
    reports = [(i, {"segment": dict(data)}) for i in range(8)]
    fast.validate_reports(reports, 8, {"segment": True}, True)
    reports[-1][1]["segment"]["second_column"] = 1
    with pytest.raises(RuntimeError, match="coverage"):
        fast.validate_reports(reports, 8, {"segment": True}, True)


def _layer(tp, spec, index, dtype, dim_first):
    width, heads = 8192 // tp, 32 // tp
    gen = torch.Generator().manual_seed(401 + index)

    def rand(*shape):
        return (torch.randn(shape, generator=gen) * 0.1).half()

    conv = rand(7, 3 + int(spec), width)
    if dim_first:
        conv = conv.transpose(1, 2).contiguous()
    return NS(
        tp_size=tp,
        prefix=str(index),
        conv_kernel_size=4,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        activation="silu",
        conv1d=NS(weight=rand(width, 1, 4), bias=None),
        A_log=rand(heads).float(),
        dt_bias=rand(heads),
        num_spec=int(spec),
        kv_cache=(conv, rand(7, heads, 128, 128).to(dtype)),
        norm=NS(group_size=None, activation="sigmoid", norm_before_gate=True, eps=1e-6, weight=rand(128)),
        in_proj_qkvz=lambda x: (x[:, : width + 128 * heads], None),
        in_proj_ba=lambda x: (x[:, : 2 * heads], None),
        _split_ba_for_tp=lambda ba: ba.chunk(2, -1),
        out_proj=NS(weight=rand(8, heads * 128)),
    )


@pytest.mark.parametrize("tp,dim_first", [(8, False), (4, True)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("n,slots,resume", [(1, (2,), 1), (1, (2, 5), 2), (2, (4, 3), 1), (2, (3, 4), 2)])
def test_segment_core_matches_upstream_without_writing_pages(tp, dim_first, dtype, n, slots, resume):
    gdn = load_overlay("attention/gdn_910a.py")
    layer = _layer(tp, len(slots) == 2, 0, dtype, dim_first)
    md = _metadata(n, slots, resume)
    if len(slots) == 1:
        md.spec_state_indices_tensor = md.spec_query_start_loc = None
    x = torch.randn(n, 12288 // tp, generator=torch.Generator().manual_seed(1)).half()
    saved = [t.clone() for t in layer.kv_cache]
    selected, offset, inputs, refs = ri._slots(gdn, layer, md, n)
    assert (selected, offset) == (slots, resume - 1)
    result, updates = ri._attention(gdn, layer, x, *inputs, lambda t: t * 2)
    assert all(torch.equal(a, b) for a, b in zip(saved, layer.kv_cache, strict=True))
    core = torch.empty(n, 32 // tp, 128).half()
    b, a = layer.in_proj_ba(x)[0].chunk(2, -1)
    qkv, z = x.split([8192 // tp, 4096 // tp], dim=-1)
    gdn.forward_core_910a(layer, qkv, b, a, core, z=z, metadata=md)
    expected = torch.nn.functional.linear(core.reshape(n, -1), layer.out_proj.weight) * 2
    assert ri._bitwise_equal(result, expected)
    assert all(ri._bitwise_equal(val, ref) for val, ref in zip(updates, refs, strict=True))


@pytest.mark.parametrize("replicate", [True, False])
def test_exactly_one_reduce_for_sharded_or_replicated_shared_expert(replicate):
    def route(x, logits, enable_force_load_balance):
        assert torch.equal(logits, x.float() * 2) and not enable_force_load_balance
        return torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long)

    routed = NS(_select_experts=route)
    owner = NS(routed_experts=routed, _compute_router_logits=lambda x, y: x.float() + y.float())
    mlp = NS(experts=owner, shared_expert=lambda x: x + 10, replicate_shared_expert=replicate)
    moe = NS(_apply_unquantized_moe_fp16=lambda owner, x, w, ids: x + 2)
    x = torch.ones(2, 3).half()
    calls = []

    def reduce(local):
        calls.append(local)
        return local * 4

    out = ri._experts(moe, mlp, x, reduce)
    assert len(calls) == 1 and torch.all(out == (23 if replicate else 56))


def _fake_block(weight, layer):
    return NS(linear_attn=layer, parameters=lambda: iter([weight]), mlp=NS(experts=NS(gate=NS())))


def _execute(block, pending, history, state, reduce):
    x, y, z = pending
    n = len(x)
    w = next(block.parameters())
    combined = x + y + z + history[0, 0] + state[0, 0, 0]
    return (combined, reduce(combined * w), z + 1), (
        torch.cat([history[1:], combined[:, :1].to(history.dtype).expand(-1, history.shape[1])]),
        *(state + combined[i, 0] for i in range(n)),
    )


@contextmanager
def _record(region, corrupt=None):
    region.compute()
    fixed = region.outputs

    def replay():
        assert all(torch.isnan(t).all() for layer in fixed for t in layer)
        region.compute()
        for recorded, output in zip(fixed, region.outputs, strict=True):
            for dst, src in zip(recorded, output, strict=True):
                dst.copy_(src)
        region.outputs = fixed
        if corrupt:
            fixed[corrupt[0]][corrupt[1]].add_(1)

    yield replay


def _control(corrupt=None):
    gdn = load_overlay("attention/gdn_910a.py")
    ctx = NS(attn_metadata={})
    blocks = tuple(_fake_block(torch.tensor(0.25), _layer(8, True, i, torch.float32, i == 1)) for i in range(2))
    op = ri.SegmentCheck(
        blocks,
        gdn,
        lambda: ctx,
        lambda md, ctx: md,
        lambda x: x * 2,
        _execute,
        lambda errors: errors,
        record=partial(_record, corrupt=corrupt),
    )
    return op, ctx


def _run(op, ctx, n, slots, resume, *, wrong_boundary=False):
    saved = []
    for index, pair in enumerate(slots):
        ctx.attn_metadata[str(index)] = _metadata(n, pair, resume)

    def eager(i, **kwargs):
        block = op.blocks[i]
        layer = block.linear_attn
        _, _, inputs, refs = ri._slots(op.gdn, layer, ctx.attn_metadata[layer.prefix], n)
        result, updates = _execute(block, ri._inputs(kwargs), *inputs, op.reduce)
        for ref, update in zip(refs, updates, strict=True):
            ref.copy_(update)
        saved.append(tuple(t.clone() for t in layer.kv_cache))
        return result

    start = dict(zip(ri._FIELDS, [torch.ones(n, 3) for _ in range(3)], strict=True))
    boundary = op.enter(partial(eager, 0), **start)
    with pytest.raises(RuntimeError, match="Unconsumed"):
        op.stats()
    if wrong_boundary:
        boundary = (boundary[0].clone(), *boundary[1:])
    try:
        return op.leave(partial(eager, 1), **dict(zip(ri._FIELDS, boundary, strict=True)))
    finally:
        # Neither successful nor failed verification may publish any pages.
        for i, pages in enumerate(saved):
            assert all(torch.equal(a, b) for a, b in zip(pages, op.blocks[i].linear_attn.kv_cache, strict=True))


def test_pair_boundaries_follow_each_cache_group_and_rollback():
    op, ctx = _control()
    ctx.attn_metadata = dict.fromkeys(("0", "1"), NS(num_prefills=1))
    assert op.enter(lambda: 10) == 10 and op.leave(lambda: 11) == 11
    _run(op, ctx, 2, [(2, 3), (5, 6)], 1)
    _run(op, ctx, 2, [(4, 1), (3, 2)], 2)
    _run(op, ctx, 1, [(4, 1), (3, 2)], 2)
    assert op.stats() == dict(calls=3, verify_calls=3, rows=5, graphs=2, second_column=2, remaps=1, prefills=1)
    next(op.blocks[0].parameters()).data = torch.tensor(2.0)
    with pytest.raises(RuntimeError, match="weight storage"):
        _run(op, ctx, 2, [(2, 3), (5, 6)], 1)
    op.close()
    assert not op.graphs
    with pytest.raises(RuntimeError, match="Inactive"):
        op.enter(lambda: None)


@pytest.mark.parametrize("corrupt", [(0, 0), (0, 2), (1, 1), (1, 3), (0, 4), (1, 5)])
def test_pair_rejects_any_boundary_or_state_drift(corrupt):
    op, ctx = _control(corrupt)
    with pytest.raises(RuntimeError, match="differs from eager"):
        _run(op, ctx, 2, [(1, 3), (4, 2)], 2)
    assert op.calls == 0 and not op.graphs
    op.close()


def test_stop_for_replaced_tuple_peer_failure_or_reused_slots():
    op, ctx = _control()
    with pytest.raises(RuntimeError, match="tuple or context"):
        _run(op, ctx, 2, [(1, 3), (4, 2)], 1, wrong_boundary=True)
    with pytest.raises(ValueError, match="slots"):
        _run(op, ctx, 2, [(1, 1), (5, 6)], 1)
    op.agree = lambda errors: {1: ["peer mismatch"]}
    with pytest.raises(RuntimeError, match="peer mismatch"):
        _run(op, ctx, 2, [(1, 3), (4, 2)], 1)
    op.close()


def test_observe_does_not_qualify_drift_or_publish_any_graph_results():
    op, ctx = _control((0, 1))
    op.observe = True
    _run(op, ctx, 2, [(2, 3), (5, 6)], 1)
    _run(op, ctx, 2, [(3, 4), (6, 1)], 2)
    stats = op.stats()
    assert stats["verify_calls"] == 0 and stats["calls"] == 2
    for pair in ("live_eager", "eager_repeat", "ri_repeat"):
        assert stats["drift"][pair] == {"changed": 0, "components": {}, "max_abs": 0.0}
    for pair in ("live_ri", "eager_ri"):
        d = stats["drift"][pair]
        assert d["changed"] == 2 and d["components"] == {"4.mlp": 2}
    reports = [(i, {"segment_drift": stats}) for i in range(4)]
    fast.validate_reports(reports, 4, {"segment_drift": True}, False)
    with pytest.raises(RuntimeError, match="Unchecked"):
        fast.validate_reports(reports, 4, {"segment_drift": True}, True)
    op.close()


def test_measurement_must_reject_nonfinite_or_different_precision():
    for value in (torch.tensor([float("nan")]), torch.ones(1).half()):
        with pytest.raises(RuntimeError, match="Invalid segment sample"):
            ri._measure([(torch.ones(1),)], [(value,)])


def test_ordered_rejects_private_drift_even_when_replays_match_each_other():
    op, ctx = _control((1, 3))
    op.ordered = True
    with pytest.raises(RuntimeError, match="not repeatable.*eager_ri"):
        _run(op, ctx, 2, [(2, 3), (4, 6)], 1)
    assert op.calls == 0 and not op.graphs
    op.close()


def test_ordered_measures_live_drift_without_returning_private_results():
    op, ctx = _control()
    op.ordered = True
    op.prefills = 1

    def changed(*args):
        (x, y, z), writes = _execute(*args)
        return (x, y, z + 8), writes

    op.execute = changed
    result = _run(op, ctx, 2, [(2, 3), (4, 6)], 1)
    assert (result[2] == 3).all()
    stats = op.stats()
    assert stats["drift"]["live_ri"]["changed"] == 1
    assert stats["drift"]["live_eager"] == stats["drift"]["live_ri"]
    reports = [(i, {"ordered_segment": stats}) for i in range(4)]
    fast.validate_reports(reports, 4, {"ordered_segment": True}, True)
    stats["drift"]["ri_repeat"]["changed"] = 1
    with pytest.raises(RuntimeError, match="ordered segment coverage"):
        fast.validate_reports(reports, 4, {"ordered_segment": True}, True)
    op.close()
