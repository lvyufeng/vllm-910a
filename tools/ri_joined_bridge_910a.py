# SPDX-License-Identifier: Apache-2.0
"""Single-stream TP8: routed W8A8, local merge, TP sum and delayed HC in one RI.

The 0.36 runner still prepares the shared input, selects the routes and
finalizes two real outputs. On decode, execute its original shared expert
once, just before the recorded routed launches. Only the validated, unpadded
TP-only path is eligible: no events, early reductions or output transforms.
"""

from functools import partial

import torch

if __package__:
    from . import ri_bridge_910a as bridge, ri_fused_bridge_910a as native, ri_int8_910a as int8
else:
    import ri_bridge_910a as bridge
    import ri_fused_bridge_910a as native
    import ri_int8_910a as int8


def _same_view(left, right):
    return torch.is_tensor(left) and bridge.segment._signature(left) == bridge.segment._signature(right)


class JoinedRegion(native.FusedRegion):
    """Keep the ABI, two command blocks and independent expert scratch alive."""

    def __init__(self, hc, reduce, receiver, shared, *, oracle, graph):
        super().__init__(hc, reduce, receiver, shared, oracle=oracle)
        self.graph = graph
        op = graph.op
        if graph.n != self.n or op.device != self.device:
            raise ValueError("Expected TP8 W8A8 expert storage for this bridge")
        self.local = torch.empty_like(self.inputs[0])
        self.expert = int8.ExpertCommands(graph, graph.x, graph.ids, graph.weights, graph.out)
        self.saved = tuple(map(bridge.segment._signature, (self.local, self.inputs[0])))

    def stage(self, receiver, shared, hidden, injection):
        self.expert.check_storage()
        if tuple(map(bridge.segment._signature, (self.local, self.inputs[0]))) != self.saved:
            raise RuntimeError("Joined expert storage changed after recording")
        super().stage(receiver, shared, hidden, injection)

    def local_shard(self):
        torch.add(self.inputs[0], self.expert.submit(self), out=self.local)
        return self.local

    def check_join(self, replay, merge, original, agree, shared, reference, hidden, injection):
        # Use the upstream merge with the independent eager expert, not a
        # replay output. The parent copies this shard before in-place reduction.
        expected = merge(shared, reference, defer_add_input=None)
        self.graph.out.fill_(float("nan"))
        self.local.fill_(float("nan"))

        def vote(errors):
            for label, got, want in (
                ("routed", self.graph.out, reference),
                ("shared", self.inputs[0], shared),
                ("local", self.local, expected),
            ):
                if not torch.isfinite(want.detach().cpu()).all() or not int8._bitwise_equal(got, want):
                    errors.append(label)
            return agree(errors)

        self.checked(replay, original, vote, expected, None, False, hidden, injection)


def _validate(owner):
    shared = owner.ascend_shared_experts
    cfg = owner.moe_config
    if (
        shared is None
        or shared.multistream_overlap
        or shared.parallel_mode().name != "TENSOR_PARALLEL"
        or not owner.is_internal_router
        or owner.routed_input_transform is not None
        or owner.routed_output_transform is not None
        or owner.routed_scaling_factor != 1
        or owner._shared_gate_add_enabled
        or owner._megamoe_shared_expert_fused
        or not owner._needs_final_output_reduction()
        or cfg.is_sequence_parallel
        or cfg.hidden_dim != 2048
        or cfg.tp_group.world_size != 8
        or cfg.pcp_size != 1
        or cfg.dp_size != 1
        or owner.routed_experts.use_ep
        or getattr(shared, "lora_context", None) is not None
    ):
        raise ValueError("Joined bridge requires single-stream untransformed TP8 experts")


class _Site:
    """One consumer at each step: prepare -> routed -> shared -> merge -> sum."""

    def __init__(self, bridge_op, index, reader):
        self.parent, self.index, self.reader = bridge_op, index, reader
        owner = self.owner = bridge_op.links[index].runner
        _validate(owner)
        hook = owner.routed_experts.quant_method.apply
        if (
            not isinstance(hook, int8._RoutedCall)
            or hook.layer is not owner.routed_experts
            or hook.graph is not reader
            or not hook.installed
            or reader.routes is None
            or reader.closed
            or reader.graphs
            or reader.join is not None
            or reader.verify != bridge_op.verify
        ):
            raise ValueError("Expected an unused INT8 expert with matching device route checks")
        self.shared = owner.ascend_shared_experts
        self.prepare = self.shared.prepare_input_before_routed
        self.forward = self.shared.forward
        self.merge = owner._maybe_fused_muls_add
        self.reduce = owner._maybe_reduce_final_output
        self._clear()

    def _clear(self):
        self.phase = self.prepared = self.shared_out = self.routed_out = self.local = self.region = None

    def install(self, stack):
        for obj, attr, fn in (
            (self.shared, "prepare_input_before_routed", self._prepare),
            (self.shared, "forward", self._forward),
            (self.owner, "_maybe_fused_muls_add", self._merge),
        ):
            if attr in vars(obj):
                raise ValueError(f"Existing joined expert override: {attr}")
            setattr(obj, attr, fn)
            stack.callback(delattr, obj, attr)
        if self.reader.fixed_prompt:
            self.reader.bind_decode(stack, self.index + 1, self._run)
        else:
            self.reader.join = self._run
            stack.callback(setattr, self.reader, "join", None)
        stack.callback(self._clear)

    def _expect(self, phase, n):
        parent = self.parent
        if parent.closed or parent.hc._hook is not parent or self.phase != phase:
            raise RuntimeError("Out-of-order joined expert call")
        if parent.pending is None:
            if phase is not None or not 3 <= n <= 16:
                raise RuntimeError("Missing joined expert input")
            return False
        index, ctx, hidden, _ = parent.pending
        if index != self.index or ctx is not parent.context() or len(hidden) != n:
            raise RuntimeError("Joined expert source or context changed")
        return True

    def _prepare(self, hidden_states):
        try:
            return self._prepare_shared(hidden_states)
        except BaseException:
            if self.reader.fixed_prompt:
                self.reader.reject()
            elif self.parent.warm is not None:
                self.parent.warm.reject("shared preparation")
            raise

    def _prepare_shared(self, hidden_states):
        active = self._expect(None, len(hidden_states))
        result = self.prepare(hidden_states)
        if active:
            if (
                result.is_gathered
                or result.ready_event is not None
                or not _same_view(result.hidden_states, hidden_states)
            ):
                raise RuntimeError("Unexpected shared expert preparation")
            self.prepared = result
            self.phase = "routed"
        return result

    def _record_checked(self, region, check):
        # First-use recording itself submits two sums. Fence deferred errors
        # between them, and again before the ordinary TP comparison.
        control = self.parent.attention
        guard = partial(control._check, "expert warm-up", check)
        try:
            replay = self.parent.stack.enter_context(self.parent.record(region, before_capture=guard))
        except Exception as exc:
            if control.closed:
                raise
            control._reject("expert recording", exc)
        control._check("expert capture", check)
        return replay

    def _run(self, graph, x, reference):
        self._expect("routed", len(x))
        _validate(self.owner)
        parent = self.parent
        _, ctx, hidden, injection = parent.pending
        key = self.index, len(x)
        first = key not in parent.graphs
        if (
            ctx.no_compile_layers[self.owner.layer_name] is not self.owner
            or self.owner._fused_output_is_reduced
            or not _same_view(x, self.prepared.hidden_states)
            or graph.op is not self.reader.op
            or (reference is not None) != (first or parent.verify)
        ):
            raise RuntimeError("Unexpected joined dispatch or missing expert reference")
        # No dependent events in this configuration. Execute exactly once on
        # the original stream after routing. Return it at the usual call site.
        self.phase = "executing"
        shared = self.forward(self.prepared, parent.milestones())
        receiver = parent.links[self.index].receiver
        if first:
            region = JoinedRegion(parent.hc, parent.reduce, receiver, shared, oracle=parent.oracle, graph=graph)
        else:
            region, replay = parent.graphs[key]
            if region.graph is not graph:
                raise RuntimeError("Joined expert graph changed")
        region.stage(receiver, shared, hidden, injection)
        if self.reader.fixed_prompt:
            if parent.attention is None or self.reader.site != self.index + 1:
                raise RuntimeError("Missing fixed INT8 attention owner or wrong site")
            staged = self.reader.before_sum(region, first)
            if first:
                replay = self._record_checked(region, partial(self.reader.check_recording, region, staged))
        elif parent.warm is not None:
            check = parent.warm.before_sum(self, region, first)
            if first:
                replay = self._record_checked(region, check)
        elif first:
            replay = parent.stack.enter_context(parent.record(region))
        if reference is not None:
            region.check_join(replay, self.merge, self.reduce, parent.agree, shared, reference, hidden, injection)
            parent.checked += 1
        elif parent.warm is not None:
            parent.warm.repeat("expert", self.index, region, replay)
        else:
            replay()
        self.shared_out, self.routed_out = shared, graph.out.clone()
        self.region = region
        if first:
            parent.graphs[key] = region, replay
        self.phase = "shared"
        return self.routed_out

    def _forward(self, prepared_input, milestones, **kwargs):
        if self.parent.pending is None:
            self._expect(None, len(prepared_input.hidden_states))
            return self.forward(prepared_input, milestones, **kwargs)
        self._expect("shared", len(prepared_input.hidden_states))
        if (
            prepared_input is not self.prepared
            or not isinstance(milestones, self.parent.milestones)
            or any(v is not None for v in vars(milestones).values())
            or kwargs.keys() - {"defer_output_wait"}
            or kwargs.get("defer_output_wait", False)
        ):
            raise RuntimeError("Unexpected shared expert consumer or stream event")
        self.phase = "merge"
        return self.shared_out

    def _merge(self, shared_output, fused_output, *, defer_add_input=None):
        if self.parent.pending is None:
            self._expect(None, len(fused_output))
            return self.merge(shared_output, fused_output, defer_add_input=defer_add_input)
        self._expect("merge", len(fused_output))
        self.region.bind_stream()
        if (
            defer_add_input is not None
            or not _same_view(shared_output, self.shared_out)
            or not _same_view(fused_output, self.routed_out)
        ):
            raise RuntimeError("Unexpected shared or routed output at merge")
        self.phase = "reduce"
        self.local = self.region.local.clone()
        return self.local

    def consume(self, states):
        if self.phase != "reduce" or states is not self.local:
            raise RuntimeError("Unexpected local shard at joined TP reduction")
        region = self.region
        region.bind_stream()
        if self.parent.verify or self.parent.warm is not None:
            # A custom op can mutate data without changing the pointer or
            # strides. Check what actually came back from finalize, not only
            # the values that went into the recording before finalize ran.
            errors = [
                label
                for label, got, want in (
                    ("shared", self.shared_out, region.inputs[0]),
                    ("routed", self.routed_out, region.graph.out),
                    ("local", states, region.local),
                )
                if not int8._bitwise_equal(got, want)
            ]
            failed = self.parent.agree(errors)
            if failed or errors:
                raise RuntimeError(f"Joined expert handoff changed after finalize: {failed or errors}")
            self.parent.handoff_checks += 1
        self._clear()
        return region


class JoinedBridge(native.FusedBridge):
    def __init__(self, *args, readers, milestones, **kwargs):
        super().__init__(*args, **kwargs)
        self.milestones = milestones
        if len(readers) != len(self.links) or len(set(map(id, readers))) != len(readers):
            raise ValueError("Expected a different INT8 reader at every joined site")
        self.sites = [_Site(self, i, reader) for i, reader in enumerate(readers)]
        self.joins = self.handoff_checks = 0
        self.warm = None

    def install(self, stack):
        super().install(stack)
        for site in self.sites:
            site.install(stack)

    def _resolve(self, key, receiver, states, hidden, injection, original, trunc_size, output_is_reduced):
        region = self.sites[key[0]].consume(states)
        if region is not self.graphs[key][0] or bridge._affine(receiver) != region.layout:
            raise RuntimeError("Unexpected joined bridge binding")
        self.joins += 1
        return region

    def stats(self):
        stats = super().stats()
        if self.joins != stats["calls"] or any(s.phase is not None for s in self.sites):
            raise RuntimeError("Incomplete joined expert handoff")
        if any(site.reader.fixed_prompt for site in self.sites):
            for i, site in enumerate(self.sites):
                reader = site.reader
                if (
                    not reader.fixed_prompt
                    or reader.closed
                    or reader.join is None
                    or reader.preflights != self.counts[i, 1] + self.counts[i, 2]
                    or reader.transitions != self.prompts[i]
                    or reader.prompt_replays != self.prompts[i]
                ):
                    raise RuntimeError("Incomplete fixed INT8 to joined decode transition")
            stats.update(
                route_preflights=sum(s.reader.preflights for s in self.sites),
                prompt_transitions=sum(s.reader.transitions for s in self.sites),
            )
        return dict(stats, joined=self.joins, handoff_checks=self.handoff_checks)


def attach(stack, runner, verify, path, live):
    if not verify:
        raise ValueError("Joined expert replay requires --check-fast")
    from vllm_ascend.models.qwen4_exp import fused_hc_910a
    from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones

    # Layer zero feeds PLE, so it keeps its original standalone expert graph.
    if runner.speculator is None:
        readers = live.graphs[1:]
    else:
        readers = live.target.graphs[1:] + live.draft.graphs
    eager, oracle = native.runtimes(fused_hc_910a, path, verify)
    factory = partial(JoinedBridge, eager=eager, oracle=oracle, readers=readers, milestones=RoutedMoEMilestones)
    return bridge.attach(stack, runner, verify, factory=factory)
