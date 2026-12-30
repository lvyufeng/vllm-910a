# SPDX-License-Identifier: Apache-2.0
"""Synthetic two-block control for the TP8 probe, never a model replacement.

The eager path generates projection products, shared contributions and routes.
It runs the actual GDN page update, HC math, output projection, checked expert
readers and c10d sums. The existing Int8Check observes that path and compares
two replays of the *same* two-block recording against every eager boundary.
"""

from contextlib import ExitStack, contextmanager
from functools import partial
from math import isfinite
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

if __package__:
    from . import ri_ordered_pair_910a as ordered_pair
    from . import ri_pair_gdn_910a as fused_pair
    from . import ri_pair_hc_910a as fused_hc
    from . import ri_pair_int8_910a as pair
    from .probe_ri_pages_910a import pool
else:
    import ri_ordered_pair_910a as ordered_pair
    import ri_pair_gdn_910a as fused_pair
    import ri_pair_hc_910a as fused_hc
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


class _Matrix(torch.nn.Module):
    """Independent row-major CPU tree. Never called from the device graph."""

    def __init__(self, draw, device, out, width, *, hc=False):
        super().__init__()
        weight = draw(out, width, scale=width**-0.5, host=True)
        if hc:
            weight = weight.bfloat16()
        self.padding = 12 if out == 272 else 0
        if self.padding:
            weight[-self.padding :].fill_(float("nan"))
        # The reference never reads the device weights. Transport HC as
        # expanded FP32 so even the test setup needs no BF16 device kernel.
        self.host = weight[: out - self.padding].float().clone()
        self.weight = (weight.float() if hc else weight).to(device, copy=True)

    def forward(self, x):
        rows = []
        for row in x.detach().cpu().float():
            terms = self.host * row
            while terms.shape[-1] > 1:
                first, second = terms.chunk(2, dim=-1)
                terms = first + second
            rows.append(terms[:, 0])
        result = torch.stack(rows).half()
        if self.padding:
            self.injection = result[:, 256:260].clone(memory_format=torch.contiguous_format)
            result = F.pad(result, (0, self.padding), value=float("nan"))
        return result.to(x.device, copy=True)


class _Shared(torch.nn.Module):
    def __init__(self, draw, replicated, device):
        super().__init__()
        self.gate_up_proj = _Matrix(draw, device, 128, 2048)
        self.down_proj = _Matrix(draw, device, 2048, 64)
        self.expert_gate = _Matrix(replicated, device, 1, 2048)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).split(64, dim=-1)
        return torch.sigmoid(self.expert_gate(x)) * self.down_proj(F.silu(gate) * up)


class _Output(torch.nn.Module):
    def __init__(self, weight, eager, matrix=None):
        super().__init__()
        self.weight, self.eager, self.matrix = weight, eager, matrix

    def forward(self, core):
        local = F.linear(core, self.weight) if self.matrix is None else self.matrix(core)
        return self.eager(local), None


class _Merge:
    def __init__(self, reader):
        self.gate = NS()
        layer = self.routed_experts = NS(quant_method=NS(apply=None))
        layer.quant_method.apply = pair.int8._RoutedCall(layer, reader, NS)

    def _needs_final_output_reduction(self):
        return True

    def _maybe_fused_muls_add(self, shared, routed, *, defer_add_input=None):
        if defer_add_input is not None:
            raise ValueError("Synthetic TP8 requires a local add before reduction")
        return shared + routed


class _Experts(torch.nn.Module):
    replicate_shared_expert = False

    def __init__(self, index, draw, reader, eager, shared=None):
        super().__init__()
        self.draw, self.eager = draw, eager
        self.shared_expert = shared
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
        shared = self.draw(n, 2048) if self.shared_expert is None else self.shared_expert(x)
        local = self.experts._maybe_fused_muls_add(shared, routed)
        return self.eager(local)


def _block(index, rank, reader, eager, *, ordered=False):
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
    shared = None
    if ordered:
        for owner in (attn, mlp):
            owner.input_mix_weight_down_block_inject = _Matrix(replicated, device, 272, 8192, hc=True)
            owner.input_mix_weight_up = _Matrix(replicated, device, 8192, 256, hc=True)
        layer.in_proj_qkvz = _Matrix(draw, device, 1536, 2048)
        layer.in_proj_ba = _Matrix(draw, device, 8, 2048)
        out = _Matrix(draw, device, 2048, 512)
        layer.out_proj = _Output(out.weight, eager, out)
        shared = _Shared(draw, replicated, device)

    def parameters():
        yield from (attn.hc_norm.weight, mlp.hc_norm.weight, layer.conv1d.weight, layer.A_log, layer.dt_bias)
        yield layer.norm.weight
        yield layer.out_proj.weight
        if ordered:
            for owner in (attn, mlp):
                yield owner.input_mix_weight_down_block_inject.weight
                yield owner.input_mix_weight_up.weight
            yield layer.in_proj_qkvz.weight
            yield layer.in_proj_ba.weight
            yield shared.gate_up_proj.weight
            yield shared.down_proj.weight
            yield shared.expert_gate.weight

    return NS(
        linear_attn=layer,
        raw=raw,
        mlp=_Experts(index, draw, reader, eager, shared),
        attn_hyper_connection=attn,
        mlp_hyper_connection=mlp,
        parameters=parameters,
    )


def _live(hc, gdn, block, md, snapshots, *, combines=(None, None), **kwargs):
    def mix(mixer, pending, combine):
        if combine is None:
            hidden, norm = hc.hc_combine_norm(*pending, mixer.hc_norm.weight, 1e-6, 4)
        else:
            hidden, norm = combine(pending)
        down = mixer.input_mix_weight_down_block_inject
        low = down(norm)[:, :256]
        injection = down.injection.to(norm.device, copy=True)
        if injection.storage_offset() or not injection.is_contiguous():
            raise RuntimeError("Expected compact HC reference")
        gate = mixer.input_mix_weight_up(hc.hc_silu(low, 4))
        return hidden, hc.hc_gate_mix(norm, gate, 4), injection

    layer = block.linear_attn
    hidden, x, inj = mix(block.attn_hyper_connection, pair.segment._inputs(kwargs), combines[0])
    qkv, z = layer.in_proj_qkvz(x).split((1024, 512), -1)
    b, a = layer.in_proj_ba(x).chunk(2, -1)
    core = x.new_empty((len(x), 4, 128))
    gdn.forward_core_910a(layer, qkv, b, a, core, z=z.view_as(core), metadata=md)
    attention, _ = layer.out_proj(core.flatten(1))
    hidden, x, inj = mix(block.mlp_hyper_connection, (hidden, attention, inj), combines[1])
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
    if check.ordered and check.drift["live_ri"]["changed"]:
        # Here the live path is an independent implementation of exactly the
        # same arithmetic. Unlike the vLLM observation it must agree too.
        errors.append(f"synthetic reference changed: {sorted(check.drift['live_ri']['components'])}")
    injection_checks = 0
    region = check.graphs[n][0]
    for block, actual, (result, saved), sample, outputs in zip(
        check.blocks, (first, second), snapshots, region.samples, region.outputs, strict=True
    ):
        if result is not actual or not torch.equal(saved, block.raw.cpu()):
            errors.append("live boundary or page pool changed")
        for name, mixer in (("attn", block.attn_hyper_connection), ("mlp", block.mlp_hyper_connection)):
            # Slice after transfer so the comparator never reads an offset
            # device view using the same operation it is meant to validate.
            if check.ordered:
                down = outputs[region.labels.index(name + ".down")]
            else:
                down = sample.products[name + ".down"]
            staged = down.cpu()[:, 256:260]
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


def verify(hc, gdn, rank, ops, reduce, eager, agree, *, ordered=False, driver=None, hc_driver=None):
    if driver is not None and (not ordered or driver.gdn is not gdn):
        raise ValueError("Fused GDN requires the synthetic ordered pair and the matching GDN module")
    if hc_driver is not None and (driver is None or hc_driver.hc is not hc):
        raise ValueError("Fused HC requires the synthetic fused GDN pair and the matching HC module")
    ctx = NS(attn_metadata={})
    device = ops[0].device
    with ExitStack() as stack:
        bank = pair.int8.DeviceRoutes(device)
        stack.callback(bank.close)
        readers = [pair.int8.ExpertReplay(op, verify=True, routes=bank) for op in ops]
        for reader in readers:
            stack.callback(reader.close)
        blocks = tuple(_block(i, rank, reader, eager, ordered=ordered) for i, reader in enumerate(readers))
        hooks = tuple(block.mlp.experts.routed_experts.quant_method.apply for block in blocks)
        checker = ordered_pair.OrderedInt8Check if ordered else pair.Int8Check
        if driver is not None:
            stack.enter_context(driver.synthetic_reference(agree))
            checker = partial(fused_pair.FusedCheck, driver=driver)
        if hc_driver is not None:
            checker = partial(fused_hc.CombinedCheck, driver=driver, hc_driver=hc_driver)
        execute = (
            ordered_pair.ordered_pair_executor(blocks, hc, gdn)
            if ordered
            else partial(pair.cuts.cut_block, hc, gdn)
        )
        check = checker(
            blocks,
            gdn,
            lambda: ctx,
            lambda md, _: md,
            reduce,
            execute,
            agree,
            hooks=hooks,
            record=_isolated,
        )
        stack.callback(check.close)
        draw = _random(device, 364)
        checks = sum(_step(check, hc, gdn, draw, *step) for step in _STEPS)
        stats = check.stats()
        stats["injection_checks"] = checks
        if not complete(stats, ordered, driver is not None, hc_driver is not None) or bank.stats() != dict(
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

# Unlike the live-worker diagnostic, the synthetic CPU projection oracle
# implements the same arithmetic order. All five comparisons must be exact.
ORDERED_EXPECTED = dict(
    EXPECTED,
    frozen=0,
    internal_checks=576,
    eager_experts=32,
    drift={
        name: dict(changed=0, components={}, max_abs=0.0)
        for name in ("live_eager", "eager_repeat", "eager_ri", "ri_repeat", "live_ri")
    },
)

GDN_EXPECTED = dict(
    ORDERED_EXPECTED,
    gdn_descriptors=6,
    gdn_live_segments=16,
    gdn_live_rows=24,
    gdn_eager_rows=48,
    gdn_raw_checks=48,
)
GDN_ERRORS = ("gdn_max_abs_raw", "gdn_max_abs_prefix")
COMBINED_EXPECTED = dict(
    GDN_EXPECTED,
    hc_descriptors=8,
    hc_live_calls=32,
    hc_ordinary_checks=32,
    hc_eager_calls=64,
    hc_replay_checks=64,
)
COMBINED_ERRORS = (*GDN_ERRORS, "hc_pair_max_abs")


def complete(stats, ordered, fused, combined=False):
    if combined and not fused:
        return False
    if not fused:
        return stats == (ORDERED_EXPECTED if ordered else EXPECTED)
    if not ordered or not isinstance(stats, dict):
        return False
    counts = stats.copy()
    for key in GDN_ERRORS:
        value = counts.pop(key, None)
        if type(value) not in (float, int) or not 0 <= value <= fused_pair.MAX_ABS or not isfinite(value):
            return False
    if combined:
        value = counts.pop("hc_pair_max_abs", None)
        if type(value) not in (float, int) or not 0 <= value <= fused_hc.MAX_ABS or not isfinite(value):
            return False
        return counts == COMBINED_EXPECTED
    return counts == GDN_EXPECTED
