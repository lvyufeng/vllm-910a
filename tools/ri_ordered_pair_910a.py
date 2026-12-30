# SPDX-License-Identifier: Apache-2.0
"""Read-only TP8 W8A8 pair without live projection or shared-output inputs.

Keep both checked routes. In particular, don't send unchecked in-graph
Top-K results to the raw expert ABI. Compare the private FP32 sum tree to its
own eager execution; changes relative to vLLM are observations, not passes.
"""

from copy import copy
from functools import partial

import torch

if __package__:
    from . import ri_order_910a as order, ri_pair_int8_910a as pair, ri_segment_910a as segment
else:
    import ri_order_910a as order
    import ri_pair_int8_910a as pair
    import ri_segment_910a as segment


_RECOMPUTED = ("attn.down", "attn.up", "qkvz", "ba", "mlp.down", "mlp.up", "shared")


def ordered_pair_executor(blocks, hc, gdn):
    if (
        len(blocks) != 2
        or blocks[0] is blocks[1]
        or any(b.linear_attn.tp_size != 8 or b.mlp.replicate_shared_expert for b in blocks)
    ):
        raise ValueError("Expected two different TP8 blocks with sharded shared experts")
    plans = {id(b): order._OrderedBlock(b, hc, experts=order._OrderedShared) for b in blocks}

    def execute(block, pending, history, state, reduce, expert, *, recurrence=None, combines=(None, None)):
        plan = plans[id(block)]
        hidden, x, inj, norm, activated, down, up = plan.attn_mix.components(pending, combine=combines[0])
        qkvz, ba = plan.qkvz(x), plan.ba(x)
        core, updates = segment._attention_core(
            gdn, block.linear_attn, history, state, qkvz, ba, x.dtype, recurrence=recurrence
        )
        attn = reduce(plan.out(core))
        hidden, mlp, inj, norm2, activated2, down2, up2 = plan.mlp_mix.components(
            (hidden, attn, inj), combine=combines[1]
        )
        shared = plan.experts.shared(mlp)
        routed = expert(mlp)
        local = shared + routed
        # Match _Sample.internal, including both original input taps. All
        # seven former inputs now travel out of the graph for comparison.
        internal = (norm, activated, x, x, core, attn, norm2, activated2, mlp, local, routed)
        return (hidden, reduce(local), inj), (*internal, down, up, qkvz, ba, down2, up2, shared, *updates)

    return execute


class OrderedExpert(pair.CheckedExpert):
    def __init__(self, rows):
        super().__init__(rows)
        self.oracle = None
        self.eager_calls = 0

    def stage_route(self, hook, before, mixed, routed):
        super().stage_route(hook, before, mixed, routed)
        cmd = self.command
        if self.oracle is None:
            # Use moe_run with separate scratch, not moe_record or the live
            # reader's workspace. Only packed parameters are shared by design.
            self.oracle = copy(cmd.graph.op)
            self.oracle.params = {}
            for name in ("xz", "sx", "act", "az", "sa"):
                setattr(self.oracle, name, torch.zeros_like(getattr(cmd.graph.op, name)))
        self.ids = cmd.ids.detach().clone()
        self.weights = cmd.weights.detach().clone()

    def validate(self):
        cmd = self.command
        cmd.check_storage()
        if not segment._bitwise_equal(cmd.ids, self.ids) or not segment._bitwise_equal(cmd.weights, self.weights):
            raise RuntimeError("Changed private route before ordered replay")

    def eager(self, x):
        out = self.oracle(x, self.weights, self.ids)
        self.eager_calls += 1
        return out


class _Sample(pair._Sample):
    internal = (*pair._Sample.internal, *_RECOMPUTED)
    expert_type = OrderedExpert

    def __init__(self, block, x):
        super().__init__(block, x)
        if self.products:
            raise RuntimeError("Ordered pair must not consume live products")

    def eager(self, x):
        return self.expert.eager(x)


class _Pair(pair._Pair):
    sample_type = _Sample
    labels = (*_Sample.internal, *segment._LABELS)

    def _execute(self, block, pending, history, state, sample, *, eager=False):
        expert = sample.eager if eager else partial(sample.routed, self)
        return self.execute(block, pending, history, state, self.reduce, expert)

    def reference(self):
        return self.evaluate(execute=partial(self._execute, eager=True))


class OrderedInt8Check(pair.Int8Check):
    region_type = _Pair

    def __init__(self, *args, ordered=True, **kwargs):
        if not ordered:
            raise ValueError("Ordered INT8 requires private repeatability checks")
        super().__init__(*args, ordered=True, **kwargs)

    def _live(self, region, index, original, kwargs):
        result = super()._live(region, index, original, kwargs)
        if index == 1:
            # The second layer just reused the live route bank. Recheck both
            # private tables together before the warm-up or any replay.
            errors = []
            for sample in region.samples:
                try:
                    sample.expert.validate()
                except (RuntimeError, ValueError) as exc:
                    errors.append(str(exc))
            failed = self.agree(errors)
            if errors or failed:
                raise RuntimeError(f"Ordered pair staging failed: {failed or errors}")
        return result

    def _check_ordered(self, region, replay, expected):
        comparisons = segment._check_private(
            region,
            replay,
            region.references(expected),
            self.agree,
            measure=partial(segment._measure, labels=region.labels),
            reference=region.reference,
        )
        segment._accumulate(self.drift, comparisons)
        region.credit(expected, 2)

    def stats(self):
        stats = super().stats()
        stats["eager_experts"] = sum(s.expert.eager_calls for r, _ in self.graphs.values() for s in r.samples)
        return stats
