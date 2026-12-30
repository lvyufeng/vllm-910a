# SPDX-License-Identifier: Apache-2.0
"""Synthetic gated-QSA-to-HC control for a single TP8 draft block, not MTP."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS

import torch

if __package__:
    from . import (
        probe_ri_pair_tp8_910a as synth,
        ri_draft_910a as suffix,
        ri_draft_int8_910a as draft,
        ri_int8_910a as int8,
    )
else:
    import probe_ri_pair_tp8_910a as synth
    import ri_draft_910a as suffix
    import ri_draft_int8_910a as draft
    import ri_int8_910a as int8


_STEPS = (3, 2, 1, 2, 1, 2, 1)
EXPECTED = dict(
    calls=6,
    verify_calls=6,
    rows=9,
    graphs=2,
    prefills=1,
    prefill_rows=3,
    route_snapshots=6,
    eager_experts=12,
    replays=12,
    injection_checks=12,
    drift={
        name: dict(changed=0, components={}, max_abs=0.0)
        for name in ("live_eager", "eager_repeat", "eager_ri", "ri_repeat", "live_ri")
    },
)


class _Mixer:
    def __init__(self, hc, draw, device, *, final):
        self.hc = hc
        self.hc_lowrank, self.hc_count = 256, 4
        self.pad_size, self.use_combine = (0, False) if final else (12, True)
        self.config = NS(rms_norm_eps=1e-6)
        self.hc_norm = NS(weight=draw(8192))
        self.down = synth._Matrix(draw, device, 256 if final else 272, 8192, hc=True)
        if final:
            self.input_mix_weight_down = self.down
        else:
            self.input_mix_weight_down_block_inject = self.down
        self.input_mix_weight_up = synth._Matrix(draw, device, 8192, 256, hc=True)

    def parameters(self):
        return self.hc_norm.weight, self.down.weight, self.input_mix_weight_up.weight

    def combine_and_mix(self, residual, output, injection):
        hidden, norm = self.hc.hc_combine_norm(residual, output, injection, self.hc_norm.weight, 1e-6, 4)
        low = self.down(norm)[:, :256]
        gate = self.input_mix_weight_up(self.hc.hc_silu(low, 4))
        inj = self.down.injection.to(norm.device, copy=True) if self.use_combine else None
        self.result = hidden, self.hc.hc_gate_mix(norm, gate, 4), inj
        return self.result


def _model(hc, rank, reader, eager):
    device = reader.op.device
    draw, replicated = synth._random(device, 4500 + rank), synth._random(device, 4600)
    out = synth._Matrix(draw, device, 2048, 512)
    projection = synth._Output(out.weight, eager, out)
    mix = _Mixer(hc, replicated, device, final=False)
    shared = synth._Shared(draw, replicated, device)
    mlp = synth._Experts(1, draw, reader, eager, shared)

    def parameters():
        yield projection.weight
        yield from mix.parameters()
        yield shared.gate_up_proj.weight
        yield shared.down_proj.weight
        yield shared.expert_gate.weight

    block = NS(self_attn=NS(o_proj=projection), mlp_hyper_connection=mix, mlp=mlp, parameters=parameters)
    return block, _Mixer(hc, replicated, device, final=True)


@contextmanager
def _isolated(region):
    with suffix._record(region) as replay:

        def run():
            # Active reader scratch and routes must never be graph operands.
            graph = region.expert.command.graph
            graph.x.zero_()
            graph.ids.zero_()
            graph.weights.zero_()
            graph.out.fill_(float("nan"))
            replay()

        yield run


def _step(check, draw, replicated, n):
    block, final = check.block, check.final
    # Only gated QSA rows are head-sharded. Both HC arguments must be
    # replicated, or the second sum would combine different activations.
    gated, residual = draw(n, 512), replicated(n, 8192)
    host = replicated(n, 272, host=True)
    clean = host[:, 256:260].clone(memory_format=torch.contiguous_format)
    injection = host.to(gated.device, copy=True)[:, 256:260]
    attn, _ = block.self_attn.o_proj(gated)
    mixed = block.mlp_hyper_connection.combine_and_mix(residual, attn, injection)
    hidden, x, inj = mixed
    mlp = block.mlp(x)
    result = final.combine_and_mix(hidden, mlp, inj)
    errors = []
    if result is not final.result or mixed is not block.mlp_hyper_connection.result:
        errors.append("draft result replaced")
    if n <= 2:
        region = check.graphs[n][0]
        cmd = region.expert.command
        if not int8._bitwise_equal(region.inputs[2], clean) or not int8._bitwise_equal(
            region.outputs[0][3], block.mlp_hyper_connection.down.injection
        ):
            errors.append("draft injection changed")
        if not all(int8._bitwise_equal(a, b) for a, b in zip((cmd.ids, cmd.weights), block.mlp.last, strict=True)):
            errors.append("private draft routes changed")
        if check.drift["live_ri"]["changed"]:
            errors.append(f"synthetic draft drift: {sorted(check.drift['live_ri']['components'])}")
    failed = check.agree(errors)
    if errors or failed:
        raise RuntimeError(f"Draft isolation failed: {failed or errors}")
    return 2 if n <= 2 else 0


def verify(hc, rank, op, reduce, eager, agree):
    if op.width != 64 or not 0 <= rank < 8 or hc._hook is not None:
        raise ValueError("Expected a standalone TP8 draft control")
    with ExitStack() as stack:
        bank = int8.DeviceRoutes(op.device)
        stack.callback(bank.close)
        reader = int8.ExpertReplay(op, verify=True, routes=bank)
        stack.callback(reader.close)
        block, final = _model(hc, rank, reader, eager)
        hook = block.mlp.experts.routed_experts.quant_method.apply
        plan = draft.make_plan(block, final, hc)
        ctx = object()
        check = draft.Int8DraftCheck(block, final, plan, reduce, lambda: ctx, agree, hook=hook, record=_isolated)
        check.install(stack)
        draw, replicated = synth._random(op.device, 4700 + rank), synth._random(op.device, 4800)
        checks = sum(_step(check, draw, replicated, n) for n in _STEPS)
        stats = dict(check.stats(), injection_checks=checks)
        if (
            stats != EXPECTED
            or reader.stats() != dict(calls=7, rows=12, verify_calls=7, graphs=3, first_checks=3, fallbacks=0)
            or bank.stats() != dict(route_checks=7, route_audits=7, route_rows=12, route_graphs=3)
        ):
            raise RuntimeError(f"Incomplete synthetic draft coverage: {stats}")
        return stats
