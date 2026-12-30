# SPDX-License-Identifier: Apache-2.0
"""Checked TP8 paged GDN through the MLP mixer's residual and norm.

GDN positions own exactly one recording per row count, including the page
transfers. QSA and the draft still use ordinary attention-bridge recordings.
The transaction covers only this GDN site's selected pages through its HC
handoff, not earlier layers, the rest of the MLP or external connector saves.
"""

import hashlib
from contextlib import ExitStack
from functools import partial

import torch

if __package__:
    from . import ri_attention_bridge_910a as attention, ri_fused_tail_910a as fused
else:
    import ri_attention_bridge_910a as attention
    import ri_fused_tail_910a as fused


equal = attention._bitwise_equal


def _stamp(*tensors):
    # Rank-local evidence only. Never save outputs for a later request, nor
    # compare physical addresses or bytes outside the live history across runs.
    digest = hashlib.sha256()
    for tensor in tensors:
        t = tensor.detach().cpu().contiguous()
        digest.update(str((t.dtype, tuple(t.shape))).encode())
        digest.update(t.reshape(-1).view(torch.uint8).numpy())
    return digest.digest()


class _Region(fused._Region):
    def __init__(self, gdn, layer, *args, join, **kwargs):
        super().__init__(gdn, layer, *args, **kwargs)
        self.join = join
        self.owner = layer
        self.index = join.indices[id(layer)]
        block, projection, _ = join.sites[self.index]
        # Share the static gate and sum directly between both halves. The
        # graph captures neither the caller's core nor a view of a single page.
        self.hc = attention._Region(
            join, projection, block.mlp_hyper_connection, self.core.view(self.n, -1), static=True
        )
        self.result = self.hc.outputs[0]
        self.layout_at_capture = self._layout()
        self.reference_hc = None
        self.hc_checks = self.reuses = 0

    def _project(self):
        self.result.copy_(self.reduce(self.hc.local_shard()))
        self.hc.submit_hc(self)

    def _check_storage(self):
        super()._check_storage()
        self.hc.guard()
        if (
            self.signatures != tuple(map(self.signature, self.owner.kv_cache))
            or self.owner.out_proj is not self.hc.layer
            or self.signature(self.hc.inputs[0]) != self.signature(self.core.view(self.n, -1))
            or self.result is not self.hc.outputs[0]
        ):
            raise RuntimeError("Changed GDN page pool, projection or HC graph buffers")

    def stage_hc(self):
        join = self.join
        join.parent._pass_through()
        index, ctx, hidden, injection = join.pending
        if (
            index != self.index
            or ctx is not join.parent.context()
            or join.ready is not None
            or join.tail.receipt is not None
            or self.reference_hc is not None
        ):
            raise RuntimeError("Mismatched GDN and attention mixer")
        for dst, src in zip(self.hc.inputs[1:], (hidden, injection), strict=True):
            if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
                raise ValueError("Invalid GDN residual or injection")
            dst.copy_(src)
        return self.index, self.n

    def checked(self, replay, layer, original, agree, slots, offset, *args, record):
        def oracle(core):
            # The original projection includes the upstream TP collective.
            # Only one independent eager HC reference serves *both* passes.
            output = None

            def prepare():
                nonlocal output
                output = original(core)
                _, _, hidden, injection = self.join.pending
                expected = self.hc.expected(core, hidden, injection, *output)
                self.reference_hc = tuple(t.detach().to("cpu", copy=True) for t in expected)
                return self.index, self.n

            self.join._check("GDN reference", prepare)
            return output

        def retain(prior, saved, committed):
            self.join.tail.receipt = self, slots, offset, prior, saved, committed

        return super().checked(replay, layer, oracle, agree, slots, offset, *args, record=record, retain=retain)

    def _poison(self):
        for value in (self.hc.scale, *self.hc.outputs[1:]):
            value.fill_(float("nan"))
        super()._poison()

    def history_stamp(self, prior, offset):
        conv, *states = prior
        history = conv if conv.shape[1] == self.inputs[2].shape[1] else conv.T
        return _stamp(history[offset : offset + 3], states[offset], *self.inputs[2:], self.z, *self.hc.inputs[1:])

    def result_stamp(self):
        # Include the actual gathered history, unrounded native prefixes and
        # packed writes. A correct FP16 page can conceal a damaged FP32 column.
        return _stamp(
            *self.inputs[:2],
            self.ssm.steps[0].source,
            *(t for step in self.ssm.steps for t in (*step.args[:5], step.column, step.raw)),
            *self.states,
            self.out,
            self.window,
            self.updates,
            *self.hc.inputs,
            self.hc.scale,
            *self.hc.outputs,
        )

    def prepare_repeat(self, slots, offset, prior, expected):
        self._check_route(slots, offset, False)
        if self.history_stamp(prior, offset) != expected:
            raise RuntimeError("Changed GDN history or operands")
        saved = tuple(t.clone() for t in prior)
        # Arm rollback *before* granting write access. All setup, including
        # poison, is inside the pre-sum vote, not the collective launch.
        self.join.tail.receipt = self, slots, offset, prior, saved, None
        self.ssm.poison()
        self._poison()
        self.route(slots, offset, True)
        self._check_route(slots, offset, True)

    def check_repeat(self, expected):
        tail = self.join.tail
        _, slots, offset, prior, saved, _ = tail.receipt
        self._check_route(slots, offset, True)
        if self.result_stamp() != expected:
            raise RuntimeError("GDN replay differs from checked request")
        # Use this request's untouched conv suffix and unused SSM column, not
        # those of the original request. They can contain arbitrary bytes.
        conv = saved[0].clone()
        wide = conv if conv.shape[1] == self.window.shape[1] else conv.T
        wide[: len(self.window)].copy_(self.window)
        if not equal(self.physical, conv):
            raise RuntimeError("Changed GDN packed window")
        committed = (conv, *self.updates.clone().unbind(), *saved[1 + self.n :])
        tail.receipt = self, slots, offset, prior, saved, committed
        # A short-lived independent copy protects the gap between the custom
        # op, the projection call and actual consumption by the HC mixer.
        self.reference_hc = tuple(
            t.detach().to("cpu", copy=True) for t in (*self.hc.inputs, self.hc.scale, *self.hc.outputs)
        )
        return tail.validate(self)

    def _compare(self, *args):
        errors = super()._compare(*args)
        self.hc.audit(self.reference_hc)
        self.hc_checks += 1
        return errors


class _Tail(fused.FusedGdnTail):
    def __init__(self, join, driver, lib):
        super().__init__(driver.gdn, lib, True, join.parent.reduce, join.parent.agree, driver=driver)
        self.join = join
        self.region_type = partial(_Region, driver=driver, agree=self.agree, join=join)
        self.receipt = None
        self.handoffs = 0
        self.proofs = {}

    def _prepare(self, layer, slots, offset, *args):
        region, replay = super()._prepare(layer, slots, offset, *args)

        def stage():
            warm = self.join.warm
            tag = region.stage_hc()
            if self.join.qsa is not None:
                self.join.qsa.gdn_step(region.index, region.n, offset)
                return tag, offset
            if warm is None:
                return tag
            warm.page(region.index, region.n, len(slots), offset)
            # Qualification and reuse have different collective sequences.
            return tag, warm.request, warm.steps, warm.reusing

        self.join._check("GDN operands", stage)
        return region, replay

    def _execute(self, region, replay, layer, original, slots, offset, *inputs):
        warm = self.join.warm
        if warm is None:
            return super()._execute(region, replay, layer, original, slots, offset, *inputs)
        key = warm.steps, region.index
        if not warm.reusing:
            replay = super()._execute(region, replay, layer, original, slots, offset, *inputs)

            def qualify():
                if key in self.proofs:
                    raise RuntimeError("Duplicate GDN qualification")
                saved = self.receipt[4]
                self.proofs[key] = (
                    id(region),
                    id(replay),
                    region.history_stamp(saved, offset),
                    region.result_stamp(),
                )
                return key

            self.join._check("GDN qualification", qualify)
            return replay

        def prepare():
            owner, call, history, _ = self.proofs[key]
            if replay is None or owner != id(region) or call != id(replay):
                raise RuntimeError("Unqualified GDN recording")
            conv, ssm = region.pools
            prior = (conv[slots[0]], *(ssm[i] for i in slots))
            region.prepare_repeat(slots, offset, prior, history)
            return key

        def submit():
            replay()
            return region.check_repeat(self.proofs[key][3])

        self.join._check("GDN before repeat", prepare)
        self.join._check("GDN repeat", submit)
        region.replays += 1
        region.reuses += 1
        return replay

    def _record(self, region):
        # Warm-up also submits a sum. A deferred error after that sum must
        # not let any peer proceed to the capture collective alone.
        guard = partial(self.join._check, "GDN before capture", region._check_storage)
        try:
            return self.stack.enter_context(self.record(region, before_capture=guard))
        except Exception as exc:
            if self.join.closed:
                raise
            self.join._reject("GDN recording", exc)

    def validate(self, region):
        owner, slots, offset, prior, _, committed = self.receipt
        if owner is not region or any(not equal(a, b) for a, b in zip(prior, committed, strict=True)):
            raise RuntimeError("Changed GDN page at handoff")
        region._check_route(slots, offset, True)
        region.hc.audit(region.reference_hc)
        return region.index, region.n

    def _copy_core(self, core, region):
        def copy():
            core.copy_(region.core)
            if not equal(core, region.core):
                raise RuntimeError("Changed GDN core after copy")
            return self.validate(region)

        self.join._check("GDN core", copy)

    def project(self, layer, original, input_):
        join = self.join
        if self.pending is None and len(input_) > 2:
            result = join.project(join.indices[id(layer)], original, input_)
            self.prefills += 1
            self.prompts[id(layer), len(input_)] += 1
            return result

        output = None

        def boundary():
            nonlocal output
            owner, core, region = self.pending
            index, ctx, _, _ = join.pending
            if (
                owner is not layer
                or index != region.index
                or ctx is not join.parent.context()
                or region.signature(input_) != region.signature(core.view(region.n, -1))
                or not equal(input_, region.hc.inputs[0])
            ):
                raise RuntimeError("Changed GDN core view at projection")
            output = region.result.clone()
            if not equal(output, region.reference_hc[4]):
                raise RuntimeError("Changed GDN projection copy")
            return self.validate(region)

        join._check("GDN projection", boundary)
        _, _, region = self.pending
        index, ctx, hidden, injection = join.pending
        join.ready = index, ctx, hidden, output, injection, region.hc
        join.pending = self.pending = None
        self.projections += 1
        if join.warm is not None and join.warm.reusing:
            join.reused += 1
        else:
            join.checked += 1
        return output, None

    def finish(self, *, rollback):
        if self.receipt is not None:
            region, _, _, prior, saved, _ = self.receipt
            if rollback:
                # release_fast_910a can run outside the generation inference
                # scope even when the pool itself is an inference tensor.
                with torch.inference_mode():
                    for dst, src in zip(prior, saved, strict=True):
                        dst.copy_(src)
            else:
                self.handoffs += 1
            region.reference_hc = self.receipt = None

    def stats(self):
        if (
            self.receipt is not None
            or self.calls != self.handoffs
            or any(region.replays != region.hc_checks + region.reuses for region, _ in self.graphs.values())
        ):
            raise RuntimeError("Incomplete paged GDN/HC handoff")
        return dict(
            super().stats(),
            hc_handoffs=self.handoffs,
            hc_checks=sum(region.hc_checks for region, _ in self.graphs.values()),
        )

    def close(self):
        self.proofs.clear()
        try:
            self.finish(rollback=True)
        finally:
            super().close()


class _Attention(attention.AttentionBridge):
    def install_chain(self, scope, driver, lib):
        layers = {
            i: block.linear_attn
            for i, (block, _, _) in enumerate(self.sites)
            if hasattr(block, "linear_attn") and block.linear_attn is not None
        }
        self.indices = {id(layer): i for i, layer in layers.items()}
        if len(self.indices) != 30:
            raise ValueError("Expected thirty independent GDN sites")
        self.tail = _Tail(self, driver, lib)
        self.install(scope, external_projections=layers)
        self.tail.install(scope, list(layers.values()))

    def _graph_keys(self):
        return super()._graph_keys() | {(self.indices[owner], n) for owner, n in self.tail.graphs}

    def _guard_consumer(self, index, region):
        super()._guard_consumer(index, region)
        if index in self.indices.values():
            owner = self.tail.receipt[0]
            if owner.index != index or owner.hc is not region:
                raise RuntimeError("Wrong GDN consumer")
            self.tail.validate(owner)
        elif self.tail.receipt is not None:
            raise RuntimeError("QSA cannot consume a GDN page")

    def consume(self, *args):
        pair = super().consume(*args)
        self.tail.finish(rollback=False)
        return pair

    def close(self):
        try:
            self.tail.close()
        finally:
            super().close()


def attach(stack, runner, parent, paths):
    from vllm.distributed import get_tp_group
    from vllm_ascend.attention import gdn_910a

    tp = get_tp_group()
    with ExitStack() as scope:
        try:
            if tp.world_size != 8 or not parent.verify or gdn_910a._fused_ssm is not None:
                raise ValueError("Combined GDN/HC requires verified TP8 without another GDN hook")
            sites = attention._sites(runner, tp, parent)
            join = _Attention(parent, sites, tp.world_size)
            pages, recurrence = paths
            join.install_chain(scope, fused.load(gdn_910a, recurrence), fused.tail.pages.library(pages))
        except Exception:
            parent.agree(["GDN/HC install"])
            raise
        if parent.agree([]):
            raise RuntimeError("A peer rejected GDN/HC installation")
        stack.enter_context(scope.pop_all())
        return join, join.tail
