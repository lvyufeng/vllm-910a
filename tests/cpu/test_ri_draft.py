# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the private draft suffix, without a device runtime."""

from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from test_ri_segment import _record
from tools import fast_worker_910a as fast
from tools import ri_draft_910a as draft


class _Projection:
    def forward(self, x):
        self.result = x.repeat(1, 4), None
        return self.result


class _Mixer:
    def __init__(self, final):
        self.final = final

    def parameters(self):
        return ()

    def combine_and_mix(self, residual, output, injection):
        hidden = residual + output.repeat(1, 4)
        self.result = hidden, hidden[:, :2048], None if self.final else injection + 1
        return self.result


def _private(gated, residual, injection, reduce):
    attn = reduce(gated.repeat(1, 4))
    hidden = residual + attn.repeat(1, 4)
    x = hidden[:, :2048]
    mlp = reduce(x + 1)
    multi = hidden + mlp.repeat(1, 4)
    # A repeatable, deliberate discrepancy must never become the proposal.
    return attn, hidden, x, injection + 1, mlp, multi, multi[:, :2048] + 1


def _control(corrupt=None):
    weight = torch.ones(1)
    block = NS(
        parameters=lambda: (weight,),
        self_attn=NS(o_proj=_Projection()),
        mlp=NS(experts=NS(gate=NS())),
        mlp_hyper_connection=_Mixer(False),
    )
    ctx = object()
    return draft.DraftCheck(
        block,
        _Mixer(True),
        _private,
        lambda x: x,
        lambda: ctx,
        lambda e: e,
        record=partial(_record, corrupt=corrupt),
    )


def _call(op, n, value=1):
    proj, mix = op.block.self_attn.o_proj, op.block.mlp_hyper_connection
    gated = torch.full((n, 512), value, dtype=torch.float16)
    residual = torch.zeros(n, 8192).half()
    inj = torch.ones(n, 16).half()[:, :4]
    before = tuple(t.clone() for t in (gated, residual, inj))
    p = proj.forward(gated)
    assert p is proj.result
    m = mix.combine_and_mix(residual, p[0], inj)
    assert m is mix.result
    r = op.final.combine_and_mix(m[0], m[1] + 1, m[2])
    assert r is op.final.result and (r[1] == 2 * value + 1).all()
    assert all(torch.equal(x, y) for x, y in zip(before, (gated, residual, inj), strict=True))


def test_no_substitution_and_restore_all_hooks():
    op = _control()
    with ExitStack() as stack:
        op.install(stack)
        for value, n in enumerate([5, 2, 2, 1, 3, 2], 1):
            _call(op, n, value)
        stats = op.stats()
        assert stats["calls"] == stats["verify_calls"] == 4
        assert stats["rows"] == 7 and stats["graphs"] == stats["prefills"] == 2
        assert stats["drift"]["live_ri"] == dict(changed=4, max_abs=1, components={"40.sample": 4})
        reports = [(i, {"draft_suffix": deepcopy(stats)}) for i in range(8)]
        fast.validate_reports(reports, 8, {"draft_suffix": True}, True)
        for key, val in [("graphs", 1), ("prefills", 0), ("rows", 8)]:
            invalid = deepcopy(reports)
            for _, report in invalid:
                report["draft_suffix"][key] = val
            with pytest.raises(RuntimeError, match="draft suffix coverage"):
                fast.validate_reports(invalid, 8, {"draft_suffix": True}, True)
        reports[3][1]["draft_suffix"]["drift"]["eager_repeat"]["changed"] = 1
        with pytest.raises(RuntimeError, match="rank 3"):
            fast.validate_reports(reports, 8, {"draft_suffix": True}, True)
    assert not op.graphs and op.closed
    assert "forward" not in vars(op.block.self_attn.o_proj)
    assert all("combine_and_mix" not in vars(m) for m in (op.final, op.block.mlp_hyper_connection))


@pytest.mark.parametrize("index", range(7))
def test_reject_any_corrupted_boundary(index):
    op = _control((0, index))
    with ExitStack() as stack:
        op.install(stack)
        with pytest.raises(RuntimeError, match="not repeatable.*eager_ri"):
            _call(op, 2)
        assert not op.graphs and not op.calls


def test_invalid_sample_and_remote_failure_are_synchronized():
    op = _control()
    events = []
    with ExitStack() as stack:
        op.install(stack)
        op.agree = lambda e: events.append(e) or e
        with pytest.raises(RuntimeError, match="Invalid segment sample"):
            _call(op, 2, float("nan"))
        assert len(events) == 1 and "invalid" in events[0]
        op.agree = lambda e: {6: "peer failure"}
        with pytest.raises(RuntimeError, match="peer failure"):
            _call(op, 1)
        assert not op.calls


def test_no_stale_draft_boundary_or_swapped_weight():
    op = _control()
    with ExitStack() as stack:
        op.install(stack)
        _call(op, 2)
        op.block.parameters()[0].data = torch.zeros(2)
        with pytest.raises(RuntimeError, match="weight storage"):
            _call(op, 2)
        with pytest.raises(RuntimeError, match="Missing draft projection"):
            op.final.combine_and_mix(None, None, None)
    op = _control()
    with ExitStack() as stack:
        op.install(stack)
        proj = op.block.self_attn.o_proj
        x = torch.ones(1, 512).half()
        result = proj.forward(x)
        with pytest.raises(RuntimeError, match="Unconsumed"):
            op.stats()
        with pytest.raises(RuntimeError, match="reentrant"):
            proj.forward(x)
        with pytest.raises(RuntimeError, match="attention boundary"):
            op.block.mlp_hyper_connection.combine_and_mix(None, result[0].clone(), None)
        op.context = object
        with pytest.raises(RuntimeError, match="changed context"):
            op.block.mlp_hyper_connection.combine_and_mix(None, result[0], None)


def test_only_isolated_tp8_speculation_with_longer_prompts(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    flag = "--check-draft-suffix"
    args = options(flag, "--check-fast")
    args.mtp, args.interleave_ids = True, [1, 2, 3, 4, 5]
    assert fast.configuration(args) == {"draft_suffix": True}
    for k, v in [
        ("mtp", False),
        ("check_fast", False),
        ("check_segment", True),
        ("ri_qsa", True),
        ("check_ordered_segment", True),
        ("interleave_ids", [1]),
        ("max_num_batched_tokens", 4),
    ]:
        invalid = deepcopy(args)
        setattr(invalid, k, v)
        with pytest.raises(ValueError):
            fast.configuration(invalid)
    with pytest.raises(ValueError, match="alone"):
        fast.FastWorker().install_fast_910a({"draft_suffix": True}, False)


@pytest.mark.parametrize("rows", [1, 2])
def test_real_tp8_geometry_final_mixer_and_two_reductions(rows):
    hc = load_overlay("models/qwen4_exp/hc_910a.py")
    gen = torch.Generator().manual_seed(75)

    def weight(n, d):
        return NS(weight=(torch.randn(n, d, generator=gen) * 0.01).half())

    def select(x, logits, enable_force_load_balance):
        assert not enable_force_load_balance and logits.shape == (rows, 256)
        return torch.full((rows, 8), 0.125), torch.arange(8).expand(rows, 8)

    routed = NS(
        _select_experts=select,
        w13_weight=weight(128, 2048).weight.expand(256, -1, -1),
        w2_weight=weight(2048, 64).weight.expand(256, -1, -1),
    )
    mlp = NS(
        experts=NS(gate=weight(256, 2048), routed_experts=routed),
        replicate_shared_expert=False,
        shared_expert=NS(gate_up_proj=weight(128, 2048), down_proj=weight(2048, 64), expert_gate=weight(1, 2048)),
    )
    common = dict(hc_lowrank=256, hc_count=4, config=NS(rms_norm_eps=1e-6), hc_norm=NS(weight=torch.zeros(8192)))
    mix = NS(
        **common,
        use_combine=True,
        pad_size=12,
        input_mix_weight_down_block_inject=weight(272, 8192),
        input_mix_weight_up=weight(8192, 256),
    )
    final = NS(
        **common,
        use_combine=False,
        pad_size=0,
        input_mix_weight_down=weight(256, 8192),
        input_mix_weight_up=weight(8192, 256),
    )
    block = NS(self_attn=NS(o_proj=weight(2048, 512)), mlp_hyper_connection=mix, mlp=mlp)
    plan = draft._Suffix(block, final, hc)
    gated, residual, inj = (weight(rows, d).weight for d in (512, 8192, 4))
    sums = []

    def reduce(t):
        sums.append(t)
        return t * 8

    attn, hidden, x, injection, mlp_out, multi, sample = plan(gated, residual, inj, reduce)
    assert len(sums) == 2 and torch.equal(sums[0] * 8, attn) and torch.equal(sums[1] * 8, mlp_out)
    assert torch.equal(hidden, hc.hc_combine(residual, attn, inj, 4))
    assert torch.equal(multi, hc.hc_combine(hidden, mlp_out, injection, 4))
    assert x.shape == sample.shape == (rows, 2048) and torch.isfinite(sample).all()
    assert multi.shape == (rows, 8192) and torch.isfinite(multi).all()
