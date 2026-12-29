# SPDX-License-Identifier: Apache-2.0
"""Exercise the two-layer cut experiment with genuine torch hooks and CPU pages."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F
from helpers import load_overlay
from test_fast_paths import options
from test_ri_segment import _layer, _metadata, _record
from tools import fast_worker_910a as fast
from tools import ri_pair_cuts_910a as cuts
from tools import ri_segment_910a as segment


class _Projection(torch.nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.width, self.kind, self.calls = width, kind, 0

    def forward(self, x):
        # Recomputing one of these products would change its value. HC padding
        # lanes intentionally contain non-finite values that must never be read.
        self.calls += 1
        if self.kind == "out":
            return F.linear(x, self.weight) * 2, None
        y = x.repeat(1, 1 + self.width // x.shape[1])[:, : self.width].contiguous() / 8 + self.calls * 0.01
        if self.kind == "down":
            y[:, 260:] = float("nan")
        return (y, None) if self.kind == "gdn" else y


class _Runner:
    def _needs_final_output_reduction(self):
        return True

    def _maybe_fused_muls_add(self, shared, routed, *, defer_add_input=None):
        return shared + routed


class _MLP(torch.nn.Module):
    replicate_shared_expert = False

    def __init__(self):
        super().__init__()
        self.experts = _Runner()
        self.experts.gate = NS()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        local = self.experts._maybe_fused_muls_add(x * 0.25, x * 0.5 + self.calls * 0.01, defer_add_input=None)
        return local.mul_(2)


def _mixer():
    return NS(
        input_mix_weight_down_block_inject=_Projection(272, "down"),
        input_mix_weight_up=_Projection(8192, "up"),
        hc_norm=NS(weight=torch.linspace(-0.1, 0.1, 8192).half()),
        config=NS(rms_norm_eps=1e-6),
        hc_count=4,
        hc_lowrank=256,
        pad_size=12,
        use_combine=True,
        hc_two_stage_max_tokens=0,
    )


def _block(tp, index):
    layer = _layer(tp, tp == 8, index, torch.float32, index == 1)
    layer.in_proj_qkvz = _Projection(12288 // tp, "gdn")
    layer.in_proj_ba = _Projection(64 // tp, "gdn")
    layer.out_proj = _Projection(2048, "out")
    layer.out_proj.weight = (
        torch.randn(2048, 4096 // tp, generator=torch.Generator().manual_seed(index)).half() * 0.01
    )
    return NS(
        linear_attn=layer,
        attn_hyper_connection=_mixer(),
        mlp_hyper_connection=_mixer(),
        mlp=_MLP(),
        parameters=lambda: iter([layer.out_proj.weight]),
    )


def _control(tp=8, record=_record):
    hc, gdn = load_overlay("models/qwen4_exp/hc_910a.py"), load_overlay("attention/gdn_910a.py")
    blocks = tuple(_block(tp, i) for i in range(2))
    ctx = NS(attn_metadata={})
    op = cuts.CutCheck(
        blocks,
        gdn,
        lambda: ctx,
        lambda md, _: md,
        lambda x: x * 2,
        partial(cuts.cut_block, hc, gdn),
        lambda errors: errors,
        record=record,
    )
    op.hc = hc
    return op


def _mix(hc, module, pending):
    hidden, norm = hc.hc_combine_norm(*pending, module.hc_norm.weight, 1e-6, 4)
    low, inj, _ = module.input_mix_weight_down_block_inject(norm).split((256, 4, 12), -1)
    gate = module.input_mix_weight_up(hc.hc_silu(low, 4))
    return hidden, hc.hc_gate_mix(norm, gate, 4), inj


def _step(op, n, resume=1, swap=False):
    ctx = op.context()
    hooks = {module: dict(module._forward_hooks) for b in op.blocks for module, *_ in cuts._projections(b)}
    for i, block in enumerate(op.blocks):
        pair = (1 + i, 5 + i)
        if swap:
            pair = pair[::-1]
        if block.linear_attn.tp_size == 4:
            pair = pair[:1]
        md = _metadata(n, pair, resume)
        if len(pair) == 1:
            md.spec_state_indices_tensor = md.spec_query_start_loc = None
        ctx.attn_metadata[str(i)] = md
    snapshots = []
    results = []

    def live(i, **kwargs):
        block = op.blocks[i]
        layer = block.linear_attn
        hidden, x, inj = _mix(op.hc, block.attn_hyper_connection, segment._inputs(kwargs))
        qkvz, _ = layer.in_proj_qkvz(x)
        ba, _ = layer.in_proj_ba(x)
        width = 8192 // layer.tp_size
        qkv, z = qkvz.split((width, width // 2), -1)
        core = x.new_empty((n, 32 // layer.tp_size, 128))
        op.gdn.forward_core_910a(
            layer, qkv, *ba.chunk(2, -1), core, z=z.view_as(core), metadata=ctx.attn_metadata[layer.prefix]
        )
        attention, _ = layer.out_proj(core.flatten(1))
        hidden, x, inj = _mix(op.hc, block.mlp_hyper_connection, (hidden, attention, inj))
        result = hidden, block.mlp(x), inj
        results.append(result)
        snapshots.append([v.clone() for v in layer.kv_cache])
        return result

    gen = torch.Generator().manual_seed(170 + op.calls)
    start = {
        name: torch.randn(n, width, generator=gen).half() for name, width in zip(segment._FIELDS, (8192, 2048, 4))
    }
    try:
        first = op.enter(partial(live, 0), **start)
        assert first is results[0]
        second = op.leave(partial(live, 1), **dict(zip(segment._FIELDS, first, strict=True)))
        assert second is results[1]
    finally:
        for i, saved in enumerate(snapshots):
            block = op.blocks[i]
            assert all(segment._bitwise_equal(a, b) for a, b in zip(saved, block.linear_attn.kv_cache, strict=True))
            assert "_maybe_fused_muls_add" not in vars(block.mlp.experts)
            assert not block.mlp._forward_pre_hooks
            assert all(module._forward_hooks == hooks[module] for module, *_ in cuts._projections(block))


@pytest.mark.parametrize("tp", (4, 8))
def test_one_real_call_per_projection_two_checked_replays_and_no_publication(tp):
    op = _control(tp)
    try:
        op.context().attn_metadata = dict.fromkeys(("0", "1"), NS(num_prefills=1))
        assert op.enter(lambda: 10) == 10 and op.leave(lambda: 11) == 11
        n = 2 if tp == 8 else 1
        _step(op, n)
        _step(op, n, n, swap=True)
        _step(op, 1, n, swap=True)
        stats = op.stats()
        assert stats == dict(
            calls=3,
            verify_calls=3,
            rows=2 * n + 1,
            prefills=1,
            graphs=n,
            remaps=1,
            second_column=2 * (n - 1),
            internal_checks=120,
            state_checks=4 * (2 * n + 1),
            frozen=48,
            replays=6,
        )
        for block in op.blocks:
            assert block.mlp.calls == 3
            assert all(p.calls == 3 for p, *_ in cuts._projections(block))
        reports = [(i, {"pair_cuts": stats}) for i in range(tp)]
        fast.validate_reports(reports, tp, {"pair_cuts": True}, True)
        for field in ("internal_checks", "replays", "state_checks", "frozen", "graphs"):
            invalid = [(i, {"pair_cuts": dict(stats, **{field: 0})}) for i in range(tp)]
            with pytest.raises(RuntimeError, match="coverage|comparison"):
                fast.validate_reports(invalid, tp, {"pair_cuts": True}, True)
    finally:
        op.close()
    assert not op.graphs


@pytest.mark.parametrize("label", cuts._CutPair.labels)
def test_second_replay_checks_each_internal_input_output_and_state(label):
    @contextmanager
    def record(region):
        with _record(region) as run:
            count = 0

            def replay():
                nonlocal count
                run()
                count += 1
                if count == 2:
                    region.outputs[1][region.labels.index(label)].add_(1)

            yield replay

    op = _control(record=record)
    try:
        with pytest.raises(RuntimeError, match=f"block=5 {label}"):
            _step(op, 2)
        assert not op.calls and not op.graphs
    finally:
        op.close()


def test_missing_observation_exception_and_merge_override_cleanup():
    block = _block(8, 0)
    sample = cuts._Sample(block, torch.zeros(1, 8192).half())
    with pytest.raises(RuntimeError, match="Incomplete"):
        sample.observe(block, lambda: None, {})
    with pytest.raises(ZeroDivisionError):
        sample.observe(block, lambda: 1 / 0, {})
    assert not block.mlp._forward_pre_hooks
    assert all(not module._forward_hooks for module, *_ in cuts._projections(block))
    assert "_maybe_fused_muls_add" not in vars(block.mlp.experts)
    block.mlp.experts._maybe_fused_muls_add = 1
    with pytest.raises(ValueError, match="override"):
        sample.observe(block, lambda: None, {})
    assert block.mlp.experts._maybe_fused_muls_add == 1
    sample._save("attn.down", torch.zeros(1, 272).half())
    with pytest.raises(RuntimeError, match="repeated"):
        sample._save("attn.down", torch.zeros(1, 272).half())
    with pytest.raises(ValueError, match="layout"):
        sample._save("qkvz", torch.zeros(1, 1536))


@pytest.mark.parametrize("fault", ["local", "remote"])
def test_stop_before_private_collectives_on_nonfinite_product(fault):
    op = _control()
    try:
        if fault == "local":
            module = op.blocks[0].mlp_hyper_connection.input_mix_weight_down_block_inject

            def corrupt(_, args, output):
                output[0, 0] = float("inf")

            handle = module.register_forward_hook(corrupt)
        else:
            op.agree = lambda errors: {3: ["attn.up"]}
        try:
            with pytest.raises(RuntimeError, match="Invalid live products at block 4"):
                _step(op, 2)
        finally:
            if fault == "local":
                handle.remove()
        assert not op.calls and not op.graphs
    finally:
        op.close()


def test_requires_standalone_verification(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    args = options("--check-pair-cuts", "--check-fast")
    with pytest.raises(ValueError, match="3..16"):
        fast.configuration(args)
    args.interleave_ids = [7, 8, 9]
    assert fast.configuration(args) == {"pair_cuts": True}
    for name, value in (
        ("check_fast", False),
        ("ri_gdn", True),
        ("check_segment", True),
        ("check_ordered_segment", True),
    ):
        with pytest.raises(ValueError, match="alone"):
            fast.configuration(NS(**dict(vars(args), **{name: value})))
    with pytest.raises(ValueError, match="alone"):
        fast.FastWorker().install_fast_910a({"pair_cuts": True}, False)
