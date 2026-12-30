# SPDX-License-Identifier: Apache-2.0
"""Synthetic two-block control for the TP8 probe, never a model replacement.

The eager path generates projection products, shared contributions and routes.
It runs the actual GDN page update, HC math, output projection, checked expert
readers and c10d sums. The existing Int8Check observes that path and compares
two replays of the *same* two-block recording against every eager boundary.
"""

from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

if __package__:
    from . import ri_pair_int8_910a as pair
    from .probe_ri_pages_910a import pool
else:
    import ri_pair_int8_910a as pair
    from probe_ri_pages_910a import pool


# Two requests with different page pairs. A second-column recovery is always
# preceded by a two-row update for that request. Include tails on both columns.
_STEPS = ((2, 0, 1), (2, 1, 1), (2, 0, 2), (1, 1, 2), (1, 0, 1), (2, 1, 1), (1, 1, 2), (1, 0, 1))


def _random(device, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def draw(*shape, scale=0.1, host=False):
        value = torch.randn(shape, generator=generator, device="cpu").mul_(scale).half()
        return value if host else value.to(device)

    return draw


class _Product(torch.nn.Module):
    """A synthetic tap observed through the normal projection forward hook."""

    def __init__(self, draw, width):
        super().__init__()
        self.draw, self.width = draw, width

    def forward(self, x):
        if self.width == 272:
            # The graph sees lanes 256:260 of a 260-wide device buffer. Make
            # an independent, zero-offset oracle before the device transfer.
            merged = self.draw(len(x), self.width, host=True)
            merged[:, 260:].fill_(float("nan"))  # HC alignment lanes are never live
            self.injection = merged[:, 256:260].clone(memory_format=torch.contiguous_format)
            return merged.to(x.device, copy=True)
        return self.draw(len(x), self.width)


class _Output(torch.nn.Module):
    def __init__(self, weight, eager):
        super().__init__()
        self.weight, self.eager = weight, eager

    def forward(self, core):
        return self.eager(F.linear(core, self.weight)), None


class _Merge:
    def __init__(self, reader):
        self.gate = NS()
        layer = self.routed_experts = NS(quant_method=NS(apply=None))
        layer.quant_method.apply = pair.int8._RoutedCall(layer, reader, NS)

    def _needs_final_output_reduction(self):
        return True

    def _maybe_fused_muls_add(self, shared, routed):
        return shared + routed


class _Experts(torch.nn.Module):
    replicate_shared_expert = False

    def __init__(self, index, draw, reader, eager):
        super().__init__()
        self.draw, self.eager = draw, eager
        self.experts = _Merge(reader)
        self.index, self.calls = index, 0

    def forward(self, x):
        n = len(x)
        # Disjoint ID ranges for the two layers, identical routes across ranks.
        grid = torch.arange(n * 8, device="cpu", dtype=torch.int32).view(n, 8)
        ids = (grid * 13 + self.calls * 7) % 128 + 128 * self.index
        weights = ((grid.float() + self.calls + self.index) % 5).softmax(-1)
        self.calls += 1
        self.last = ids, weights.half()
        layer = self.experts.routed_experts
        routed = layer.quant_method.apply(layer, x, weights.to(x.device), ids.to(x.device)).routed_out
        local = self.experts._maybe_fused_muls_add(self.draw(n, 2048), routed)
        return self.eager(local)


def _block(index, rank, reader, eager):
    device = reader.op.device
    draw = _random(device, 800 + rank * 2 + index)
    replicated = _random(device, 250 + index)
    raw, conv, state = pool(8, True, bool(index), torch.float32, device)
    conv.copy_(draw(*conv.shape))
    state.copy_(draw(*state.shape))
    layer = NS(
        prefix=str(index),
        tp_size=8,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_size=4,
        activation="silu",
        num_spec=1,
        kv_cache=(conv, state),
        conv1d=NS(weight=draw(1024, 1, 4), bias=None),
        A_log=draw(4).float(),
        dt_bias=draw(4),
        norm=NS(group_size=None, activation="sigmoid", norm_before_gate=True, eps=1e-6, weight=draw(128)),
        in_proj_qkvz=_Product(draw, 1536),
        in_proj_ba=_Product(draw, 8),
        _split_ba_for_tp=lambda ba: ba.chunk(2, -1),
        out_proj=_Output(draw(2048, 512, scale=0.02), eager),
    )

    def mixer():
        return NS(
            input_mix_weight_down_block_inject=_Product(replicated, 272),
            input_mix_weight_up=_Product(replicated, 8192),
            hc_norm=NS(weight=replicated(8192)),
            config=NS(rms_norm_eps=1e-6),
            hc_count=4,
            hc_lowrank=256,
            pad_size=12,
            use_combine=True,
            hc_two_stage_max_tokens=0,
        )

    attn, mlp = mixer(), mixer()
    return NS(
        linear_attn=layer,
        raw=raw,
        mlp=_Experts(index, draw, reader, eager),
        attn_hyper_connection=attn,
        mlp_hyper_connection=mlp,
        parameters=lambda: iter(
            (
                attn.hc_norm.weight,
                mlp.hc_norm.weight,
                layer.conv1d.weight,
                layer.A_log,
                layer.dt_bias,
                layer.norm.weight,
                layer.out_proj.weight,
            )
        ),
    )


def _live(hc, gdn, block, md, snapshots, **kwargs):
    def mix(mixer, pending):
        hidden, norm = hc.hc_combine_norm(*pending, mixer.hc_norm.weight, 1e-6, 4)
        down = mixer.input_mix_weight_down_block_inject
        low = down(norm)[:, :256]
        injection = down.injection.to(norm.device, copy=True)
        if injection.storage_offset() or not injection.is_contiguous():
            raise RuntimeError("Expected compact HC reference")
        gate = mixer.input_mix_weight_up(hc.hc_silu(low, 4))
        return hidden, hc.hc_gate_mix(norm, gate, 4), injection

    layer = block.linear_attn
    hidden, x, inj = mix(block.attn_hyper_connection, pair.segment._inputs(kwargs))
    qkv, z = layer.in_proj_qkvz(x).split((1024, 512), -1)
    b, a = layer.in_proj_ba(x).chunk(2, -1)
    core = x.new_empty((len(x), 4, 128))
    gdn.forward_core_910a(layer, qkv, b, a, core, z=z.view_as(core), metadata=md)
    attention, _ = layer.out_proj(core.flatten(1))
    hidden, x, inj = mix(block.mlp_hyper_connection, (hidden, attention, inj))
    result = hidden, block.mlp(x), inj
    snapshots.append((result, block.raw.to("cpu", copy=True)))
    return result


@contextmanager
def _isolated(region):
    with pair.segment._record(region) as replay:

        def run():
            # The reader's buffers are disposable now. Keep IDs in range even
            # in the event of a regression which retained a live pointer.
            for sample in region.samples:
                graph = sample.command.graph
                graph.x.zero_()
                graph.out.fill_(-1024)
                graph.ids.zero_()
                graph.weights.zero_()
            replay()

        yield run


def _step(check, hc, gdn, draw, n, request, resume):
    ctx, snapshots = check.context(), []
    steps = []
    for i, block in enumerate(check.blocks):
        slots = (1 + request + i, 4 + request + i)
        md = NS(
            num_actual_tokens=n,
            num_spec_decode_tokens=n,
            num_prefills=0,
            num_decodes=0,
            num_spec_decodes=1,
            checkpoint=None,
            spec_state_indices_tensor=torch.tensor([slots], device="cpu"),
            spec_query_start_loc=torch.tensor([0, n], device="cpu"),
            num_accepted_tokens=torch.tensor([resume], device="cpu"),
        )
        ctx.attn_metadata[block.linear_attn.prefix] = md
        steps.append(partial(_live, hc, gdn, block, md, snapshots))
    first = check.enter(
        steps[0], hidden_states=draw(n, 8192), prev_block_output=draw(n, 2048), prev_injection=draw(n, 4)
    )
    second = check.leave(steps[1], **dict(zip(pair.segment._FIELDS, first, strict=True)))
    errors = []
    injection_checks = 0
    for block, actual, (result, saved), sample in zip(
        check.blocks, (first, second), snapshots, check.graphs[n][0].samples, strict=True
    ):
        if result is not actual or not torch.equal(saved, block.raw.cpu()):
            errors.append("live boundary or page pool changed")
        for name, mixer in (("attn", block.attn_hyper_connection), ("mlp", block.mlp_hyper_connection)):
            # Slice after transfer so the comparator never reads an offset
            # device view using the same operation it is meant to validate.
            staged = sample.products[name + ".down"].cpu()[:, 256:260]
            if not pair.int8._bitwise_equal(staged, mixer.input_mix_weight_down_block_inject.injection):
                errors.append(f"{name} injection changed")
            injection_checks += 1
        cmd = sample.command
        if not all(
            pair.int8._bitwise_equal(a, b) for a, b in zip((cmd.ids, cmd.weights), block.mlp.last, strict=True)
        ):
            errors.append("private routes changed")
    failed = check.agree(errors)
    if errors or failed:
        raise RuntimeError(f"Two-block isolation failed: {failed or errors}")
    return injection_checks


def verify(hc, gdn, rank, ops, reduce, eager, agree):
    ctx = NS(attn_metadata={})
    device = ops[0].device
    with ExitStack() as stack:
        bank = pair.int8.DeviceRoutes(device)
        stack.callback(bank.close)
        readers = [pair.int8.ExpertReplay(op, verify=True, routes=bank) for op in ops]
        for reader in readers:
            stack.callback(reader.close)
        blocks = tuple(_block(i, rank, reader, eager) for i, reader in enumerate(readers))
        hooks = tuple(block.mlp.experts.routed_experts.quant_method.apply for block in blocks)
        check = pair.Int8Check(
            blocks,
            gdn,
            lambda: ctx,
            lambda md, _: md,
            reduce,
            partial(pair.cuts.cut_block, hc, gdn),
            agree,
            hooks=hooks,
            record=_isolated,
        )
        stack.callback(check.close)
        draw = _random(device, 364)
        checks = sum(_step(check, hc, gdn, draw, *step) for step in _STEPS)
        stats = check.stats()
        stats["injection_checks"] = checks
        if stats != EXPECTED or bank.stats() != dict(
            route_checks=16, route_audits=16, route_rows=24, route_graphs=2
        ):
            raise RuntimeError(f"Incomplete two-block coverage: {stats}, {bank.stats()}")
        return stats


EXPECTED = dict(
    calls=8,
    verify_calls=8,
    rows=12,
    second_column=3,
    remaps=6,
    prefills=0,
    graphs=2,
    frozen=112,
    internal_checks=352,
    injection_checks=32,
    replays=16,
    state_checks=48,
    route_snapshots=16,
    routed_checks=32,
)
