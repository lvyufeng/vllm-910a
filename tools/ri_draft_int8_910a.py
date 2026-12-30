# SPDX-License-Identifier: Apache-2.0
"""Read-only TP8 k=1 draft suffix using the checked draft reader's Top-K.

Private projection, shared expert, W8A8, two sums and final HC never supply
proposals to vLLM. The only live expert inputs copied into the recording are
this step's checked IDs and weights. The live merge is a reference, not an input.
"""

from functools import partial

import torch

if __package__:
    from . import ri_draft_910a as draft, ri_ordered_pair_910a as ordered, ri_pair_int8_910a as pair
else:
    import ri_draft_910a as draft
    import ri_ordered_pair_910a as ordered
    import ri_pair_int8_910a as pair


_LABELS = (*draft._LABELS, "shared", "routed", "merge.local")
_INPUT, _ROUTED = _LABELS.index("mlp_input"), _LABELS.index("routed")
_measure = partial(draft.segment._measure, labels=_LABELS, start=40)


def checked_hook(block, live):
    owner = block.mlp.experts
    if (
        live.closed
        or len(live.hooks) != 1
        or len(live.graphs) != 1
        or not pair.checked_reader(owner.routed_experts, live.hooks[0], live.graphs[0])
        or live.graphs[0].graphs
        or block.mlp.replicate_shared_expert
        or getattr(block.mlp, "defer_shared_add", False)
        or not owner._needs_final_output_reduction()
        or owner._shared_gate_add_enabled
        or owner._megamoe_shared_expert_fused
        or owner.ascend_shared_experts is None
        or owner.ascend_shared_experts.multistream_overlap
        or owner.moe_config.tp_group.world_size != 8
        or owner.moe_config.pcp_size != 1
        or owner.moe_config.dp_size != 1
    ):
        raise ValueError("Expected one unused verified TP8 draft reader with sharded shared experts")
    return live.hooks[0]


def make_plan(block, final, hc):
    return draft._Suffix(block, final, hc, experts=ordered.order._OrderedShared)


class _Region(draft._Region):
    def __init__(self, plan, reduce, gated):
        super().__init__(plan, reduce, gated)
        self.expert = ordered.OrderedExpert(len(gated))
        self.replays = 0

    def evaluate(self, *, eager=False):
        expert = self.expert.eager if eager else partial(self.expert.routed, self)
        values = self.plan(*self.inputs, self.reduce, expert=expert)
        return [tuple(t.contiguous().clone() for t in values)]

    def poison(self):
        super().poison()
        self.expert.command.x.fill_(float("nan"))
        self.expert.command.out.fill_(float("nan"))


class Int8DraftCheck(draft.DraftCheck):
    region_type = _Region

    def __init__(self, *args, hook, **kwargs):
        super().__init__(*args, **kwargs)
        self.hook = hook
        self.reader = hook.graph
        self.routes = self.reader.routes
        self.prefill_rows = 0
        self.merge = self.checked = None

    def _hooks(self):
        return (
            *super()._hooks(),
            (self.routes, "stage", self._routes),
            (self.block.mlp.experts, "_maybe_fused_muls_add", self._merge),
        )

    def mix(self, original, residual, attn, injection):
        result = super().mix(original, residual, attn, injection)
        if self.pending[1] is not None:
            self.before = pair._progress(self.hook)
            self.merge = self.checked = None
        return result

    def _routes(self, original, ids, weights, check):
        _, region, _, _, boundary = self._boundary()
        if region is None:
            return original(ids, weights, check)
        if boundary is None or self.checked is not None or not check:
            raise RuntimeError("Expected one checked draft route per decode step")
        result = original(ids, weights, check)
        # The live route bank can change in place after dispatch. Preserve
        # the audited upstream values independently, not a view of the bank.
        self.checked = tuple(t.detach().to("cpu", copy=True) for t in (ids, weights.half()))
        return result

    def _merge(self, original, shared_output, fused_output, *, defer_add_input=None):
        _, region, _, _, boundary = self._boundary()
        if region is None:
            return original(shared_output, fused_output, defer_add_input=defer_add_input)
        region.bind_stream()
        if boundary is None or self.merge is not None or defer_add_input is not None:
            raise RuntimeError("Unexpected draft expert merge order")
        n = len(region.inputs[0])
        for t in (shared_output, fused_output):
            if (
                not torch.is_tensor(t)
                or t.shape != (n, 2048)
                or t.dtype != torch.float16
                or t.device != region.device
            ):
                raise ValueError("Expected two unpadded FP16 draft contributions")
        shared, routed = shared_output.detach().clone(), fused_output.detach().clone()
        local = original(shared_output, fused_output, defer_add_input=None)
        # The next operation reduces local in place. Keep its pre-sum value.
        self.merge = shared, routed, local.detach().clone()
        return local

    def finish(self, original, hidden, mlp, inj):
        try:
            result = super().finish(original, hidden, mlp, inj)
            if len(mlp) > 2:
                self.prefill_rows += len(mlp)
            return result
        finally:
            self.merge = self.checked = None

    def _vote(self, errors):
        failed = self.agree(errors)
        if errors or failed:
            raise RuntimeError(f"Private INT8 draft check failed: {failed or errors}")

    def _validate_route(self, expert):
        expert.validate()
        cmd = expert.command
        if self.checked is None or not all(
            pair.int8._bitwise_equal(got, want)
            for got, want in zip((cmd.ids, cmd.weights), self.checked, strict=True)
        ):
            raise RuntimeError("Private draft route differs from the checked dispatch")

    def _check(self, region, replay, live):
        errors = []
        try:
            region.bind_stream()
            layer = self.block.mlp.experts.routed_experts
            if (
                self.merge is None
                or not pair.checked_reader(layer, self.hook, self.reader)
                or self.reader.routes is not self.routes
            ):
                raise RuntimeError("Missing draft merge or changed reader")
            shared, routed, local = self.merge
            if not pair.int8._bitwise_equal(local, shared + routed):
                raise RuntimeError("Draft merge is not the unscaled local sum")
            region.expert.stage_route(self.hook, self.before, live[0][_INPUT], routed)
            self._validate_route(region.expert)
        except (RuntimeError, ValueError) as exc:
            errors.append(str(exc))
        # No private launch until every rank has validated the copied routes.
        self._vote(errors)
        if replay is None:
            replay = self.stack.enter_context(self.record(region))

        def audited():
            # Recheck after warm-up/recording and before *each* replay. No
            # untrusted graph-generated ID can reach the unchecked native ABI.
            local_errors = []
            try:
                self._validate_route(region.expert)
            except (RuntimeError, ValueError) as exc:
                local_errors.append(str(exc))
            self._vote(local_errors)
            replay()
            cmd = region.expert.command
            if not pair.int8._bitwise_equal(cmd.x, region.outputs[0][_INPUT]) or not pair.int8._bitwise_equal(
                cmd.out, region.outputs[0][_ROUTED]
            ):
                errors.append("private W8A8 activation or output changed")
            region.replays += 1

        checks = draft.segment._check_private(
            region,
            audited,
            [(*live[0], *self.merge)],
            self.agree,
            measure=_measure,
            reference=partial(region.evaluate, eager=True),
        )
        try:
            self._validate_route(region.expert)
        except (RuntimeError, ValueError) as exc:
            errors.append(str(exc))
        self._vote(errors)
        return replay, checks

    def stats(self):
        result = super().stats()
        regions = [r for r, _ in self.graphs.values()]
        result.update(
            prefill_rows=self.prefill_rows,
            route_snapshots=sum(r.expert.snapshots for r in regions),
            eager_experts=sum(r.expert.eager_calls for r in regions),
            replays=sum(r.replays for r in regions),
        )
        return result

    def close(self):
        self.merge = self.checked = None
        super().close()
