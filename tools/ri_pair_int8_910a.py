# SPDX-License-Identifier: Apache-2.0
"""Read-only TP8 pair control with two actual W8A8 experts in the recording.

Capture a private copy of each checked route before the next layer overwrites
the shared route bank. Never record the reader's activation, scratch, output
or a live page as an operand. The ordinary INT8 worker owns generation.
"""

from functools import partial

import torch

if __package__:
    from . import ri_int8_910a as int8, ri_pair_cuts_910a as cuts, ri_segment_910a as segment
else:
    import ri_int8_910a as int8
    import ri_pair_cuts_910a as cuts
    import ri_segment_910a as segment


def checked_hooks(blocks, live):
    hooks = live.hooks[4:6]
    if live.closed or len(live.hooks) != 40 or len(blocks) != 2 or hooks[0] is hooks[1]:
        raise ValueError("Expected a live TP8 target with separate layer 4/5 hooks")
    for i, (block, hook) in enumerate(zip(blocks, hooks, strict=True), 4):
        layer = block.mlp.experts.routed_experts
        if (
            not isinstance(hook, int8._RoutedCall)
            or not hook.installed
            or hook.layer is not layer
            or layer.quant_method.apply is not hook
            or hook.graph is not live.graphs[i]
            or hook.graph.join is not None
            or hook.graph.closed
            or not hook.graph.verify
            or not isinstance(hook.graph.routes, int8.DeviceRoutes)
            or hook.graph.routes.closed
            or hook.graph.op.width != 64
            or block.linear_attn.tp_size != 8
        ):
            raise ValueError("The INT8 pair requires checked standalone TP8 device routes")
    if hooks[0].graph.op is hooks[1].graph.op or hooks[0].graph.routes is not hooks[1].graph.routes:
        raise ValueError("Expected distinct expert shards and one target route bank")
    return hooks


def _progress(hook):
    reader = hook.graph
    routes = reader.routes
    return (
        hook.calls,
        reader.calls,
        reader.checked,
        routes.calls,
        routes.audits,
        hook.rows,
        reader.rows,
        routes.rows,
    )


class _Sample(cuts._Sample):
    internal = (*cuts._INTERNAL, "routed")

    def __init__(self, block, x):
        super().__init__(block, x)
        # Make the contribution reference-only. _Sample._merge saves a clone
        # in refs instead of copying the value into a recorded input.
        del self.products["routed"]
        self.command = None
        self.snapshots = 0

    def snapshot(self, hook, before):
        reader = hook.graph
        int8._check_stream(reader.op, reader.stream)
        n = len(self.products["shared"])
        graph = reader.graphs.get(n)
        advance = tuple(now - last for last, now in zip(before, _progress(hook), strict=True))
        if (
            graph is None
            or not hook.installed
            or hook.layer.quant_method.apply is not hook
            or reader.closed
            or not reader.verify
            or reader.join is not None
            or reader.fallbacks
            or reader.routes.closed
            or advance != (1, 1, 1, 1, 1, n, n, n)
            or not int8._bitwise_equal(graph.x, self.refs["mlp.input"])
            or not int8._bitwise_equal(graph.out, self.refs["routed"])
        ):
            raise RuntimeError("Missing checked expert contribution at this layer")
        if self.command is None:
            self.command = int8.ExpertCommands(
                graph, *(torch.empty_like(t) for t in (graph.x, graph.ids, graph.weights, graph.out))
            )
        cmd = self.command
        if cmd.graph is not graph:
            raise RuntimeError("Live expert reader changed under the private recording")
        cmd.check_storage()
        cmd.ids.copy_(graph.ids)
        cmd.weights.copy_(graph.weights)
        # The two snapshots are small. Validate the actual private memory,
        # not just the shared bank, before any private native launch.
        ids = cmd.ids.detach().cpu()
        weights = cmd.weights.detach().cpu()
        if (
            ((ids < 0) | (ids >= 256)).any()
            or not torch.isfinite(weights).all()
            or not int8._bitwise_equal(ids, graph.ids)
            or not int8._bitwise_equal(weights, graph.weights)
        ):
            raise RuntimeError("Invalid private W8A8 route snapshot")
        self.snapshots += 1

    def routed(self, region, mixed):
        # This copy must be part of the enclosing two-layer graph. The live
        # activation from graph.x is used only in snapshot() as a reference.
        cmd = self.command
        cmd.x.copy_(mixed)
        return cmd.submit(region)


class _Pair(cuts._CutPair):
    sample_type = _Sample
    labels = (*_Sample.internal, *segment._LABELS)

    def _execute(self, block, pending, history, state, sample):
        return self.execute(
            block, pending, history, state, self.reduce, sample.products, expert=partial(sample.routed, self)
        )

    def poison(self):
        super().poison()
        for sample in self.samples:
            sample.command.x.fill_(float("nan"))
            sample.command.out.fill_(float("nan"))


class Int8Check(cuts.CutCheck):
    region_type = _Pair

    def __init__(self, *args, hooks, **kwargs):
        super().__init__(*args, **kwargs)
        self.hooks = hooks

    def _live(self, region, index, original, kwargs):
        hook = self.hooks[index]
        before = _progress(hook)
        result = super()._live(region, index, original, kwargs)
        errors = []
        try:
            region.samples[index].snapshot(hook, before)
        except (RuntimeError, ValueError) as exc:
            errors.append(str(exc))
        failed = self.agree(errors)
        if errors or failed:
            raise RuntimeError(f"Private expert staging failed at layer {index + 4}: {failed or errors}")
        return result

    def stats(self):
        result = super().stats()
        result["route_snapshots"] = sum(s.snapshots for r, _ in self.graphs.values() for s in r.samples)
        result["routed_checks"] = sum(r.checked * len(r.samples) for r, _ in self.graphs.values())
        return result
