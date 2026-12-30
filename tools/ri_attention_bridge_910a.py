# SPDX-License-Identifier: Apache-2.0
"""One checked RI for attention output projection, TP sum and the next HC pair.

By default only the two attention mixers and plain output projection are
involved. Optional GDN and dense QSA adapters extend the local computation.
The expert bridge still owns the sole HC hook and its own recordings.
"""

import math
from collections import Counter
from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F

if __package__:
    from . import ri_fused_bridge_910a as native, ri_projection_910a as projection
    from .ri_segment_910a import _bitwise_equal, _record, _signature
else:
    import ri_fused_bridge_910a as native
    import ri_projection_910a as projection
    from ri_segment_910a import _bitwise_equal, _record, _signature


class _Region(native.FusedRegion):
    def __init__(self, bridge, layer, mixer, x, *, static=False):
        super().__init__(
            bridge.parent.hc, bridge.parent.reduce, mixer, x.new_empty(len(x), 2048), oracle=bridge.oracle
        )
        # The HC ABI takes the *reduced* output. Replace only the local shard
        # input with a static copy of the gated attention activation.
        # A larger graph can supply its own static gate buffer, never a
        # per-call vLLM tensor. No extra copy between the gate and projection.
        self.inputs = (x if static else x.new_empty(x.shape), *self.inputs[1:])
        self.layer, self.projection, self.mixer = layer, layer.weight, mixer
        self.fixed = self._layout()
        self.parameters = self.params.cpu().tolist()

    def local_shard(self):
        return F.linear(self.inputs[0], self.projection)

    def poison(self):
        for t in (*self.outputs, self.scale):
            t.fill_(float("nan"))

    def _layout(self):
        return tuple(map(_signature, (self.layer.weight, *self.inputs, *self.buffers())))

    def guard(self):
        self.bind_stream()
        if (
            self.layer.weight is not self.projection
            or self.weight is not self.mixer.hc_norm.weight
            or native.bridge._affine(self.mixer) != self.layout
            or self.fixed != self._layout()
            or tuple(self.pointers) != self.addresses
            or self.params.cpu().tolist() != self.parameters
            or self.padded.detach().cpu()[4 * self.n :].count_nonzero()
        ):
            raise RuntimeError("Changed projection, HC operands or padding")

    def compare(self, x, residual, injection, output, bias):
        self.audit(self.expected(x, residual, injection, output, bias))

    def expected(self, x, residual, injection, output, bias):
        self.guard()
        if (
            bias is not None
            or output.shape != (self.n, 2048)
            or output.device != self.device
            or output.dtype != x.dtype
        ):
            raise RuntimeError("Unexpected upstream attention return")
        # Keep a compact, zero-offset oracle even when a one-row injection
        # happens to be contiguous at a nonzero storage offset.
        ref = self.reference(residual, output, injection.clone(memory_format=torch.contiguous_format))
        return x, residual, injection, self.weight.float(), output, *ref

    def audit(self, expected):
        actual = (*self.inputs, self.scale, *self.outputs)
        for label, got, want in zip(
            ("gated", "hidden", "injection", "scale", "sum", "residual", "norm"), actual, expected, strict=True
        ):
            host = want.detach().cpu()
            if not torch.isfinite(host).all() or not _bitwise_equal(got, host):
                raise RuntimeError(f"Attention replay mismatch: {label}")


class AttentionBridge:
    def __init__(self, parent, sites, tp, *, record=_record):
        self.parent, self.sites, self.tp, self.record = parent, sites, tp, record
        # Share the DSO but not the counters, scale, injection or output buffers.
        ref = parent.oracle
        self.oracle = type(ref)(ref.path, True, True, library=ref._lib)
        self.stack = ExitStack()
        self.counts, self.prompts = Counter(), Counter()
        self.graphs = {}
        self.pending = self.ready = None
        self.checked = self.handoffs = 0
        self.qsa = None
        self.warm = None
        self.reused = 0
        self.closed = False

    def _check(self, phase, fn):
        # Same CPU rendezvous as the owner. In particular, a stale weight,
        # missing graph or invalid shape must not split HCCL submission order.
        try:
            if (
                self.closed
                or self.parent.closed
                or self.parent.hc._hook is not self.parent
                or self.parent.attention is not self
            ):
                raise RuntimeError("Inactive attention bridge")
            tag = (phase, self.checked, self.handoffs, fn())
        except Exception as exc:
            self._reject(phase, exc)
        if self.parent.agree(tag) != dict.fromkeys(range(self.tp), tag):
            self.close()
            raise RuntimeError(f"Attention bridge {phase}: inconsistent TP step")

    def _reject(self, phase, exc):
        try:
            self.parent.agree(("failure", phase))
        finally:
            self.close()
        raise RuntimeError(f"Attention bridge {phase}: {exc}") from exc

    def install(self, stack, *, external_projections=()):
        if not self.parent.verify or self.parent.attention is not None or self.parent.hc._hook is not self.parent:
            raise ValueError("Expected one active checked fused expert bridge")
        stack.callback(self.close)
        self.parent.attention = self
        for i, (block, layer, _) in enumerate(self.sites):
            # Layer 0, the layer with PLE and the draft have no pending HC
            # combine. All other layers consume the preceding expert bridge
            # inside the original combine_and_mix before opening our site.
            source = block.attn_hyper_connection
            name = "mix" if i in (0, 1, 40) else "combine_and_mix"
            hooks = [(source, name, self.begin)]
            if i not in external_projections:
                hooks.append((layer, "forward", self.project))
            for obj, attr, hook in hooks:
                if attr in vars(obj):
                    raise ValueError(f"Existing attention override: {attr}")
                setattr(obj, attr, partial(hook, i, getattr(obj, attr)))
                stack.callback(delattr, obj, attr)

    def begin(self, index, original, *args, **kwargs):
        if self.closed or self.pending is not None or self.ready is not None:
            raise RuntimeError("Inactive or unconsumed attention bridge")
        result = original(*args, **kwargs)
        hidden, _, injection = result
        self.parent._pass_through()
        self.pending = index, self.parent.context(), hidden, injection
        return result

    def project(self, index, original, input_):
        x = input_
        block, layer, _ = self.sites[index]
        mixer = block.mlp_hyper_connection
        region = replay = None
        reuse = self.warm is not None and self.warm.reusing

        def stage():
            nonlocal region, replay
            self.parent._pass_through()
            owner, ctx, hidden, injection = self.pending
            n = len(x)
            if (
                index != owner
                or self.ready is not None
                or ctx is not self.parent.context()
                or not 1 <= n <= 16
                or layer.weight.shape != (2048, 4096 // self.tp)
                or layer.weight.dtype != torch.float16
                or x.shape != (n, 4096 // self.tp)
                or hidden.shape != (n, 8192)
                or injection.shape != (n, 4)
                or any(t.device != layer.weight.device or t.dtype != torch.float16 for t in (x, hidden, injection))
            ):
                raise RuntimeError("Wrong attention source, layout or context")
            if self.warm is not None:
                self.warm.attend(index, n)
            joined_qsa = self.qsa is not None and index in self.qsa.owners
            span = self.qsa.check_gate(index, x) if joined_qsa else None
            if n <= 2:
                region, replay = self.graphs.get((index, n), (None, None))
                if reuse and (region is None or replay is None):
                    raise RuntimeError("Unqualified attention shape")
                if region is None:
                    if joined_qsa:
                        region = self.qsa.region(index, layer, mixer, x)
                    else:
                        region = _Region(self, layer, mixer, x)
                region.guard()
                region.stage(mixer, x, hidden, injection)
                if reuse:
                    self.warm.prepare(region.outputs)
            tag = index, n, replay is not None
            return (*tag, span) if joined_qsa else tag

        self._check("staging", stage)
        _, ctx, hidden, injection = self.pending
        self.pending = None
        n = len(x)
        # The upstream projection remains the sole implementation for prompts.
        if n > 2:
            output = original(x)
            self.prompts[index, n] += 1
            return output
        if reuse:
            # No second GEMM, ordinary TP sum or eager HC. The same consumer
            # must still check ownership, contents and copy the actual outputs.
            self.warm.repeat("attention", index, region, replay)
            self.reused += 1
            reduced = region.outputs[0].clone()
            self.ready = index, ctx, hidden, reduced, injection, region
            return reduced, None
        output = original(x)
        if replay is None:
            # A deferred error after the warm-up sum must stop peers before
            # capture; a failed capture must stop them before replay. A failed
            # vote already closed the child and must not vote a second time.
            guard = partial(self._check, "before capture", region.guard)
            try:
                replay = self.stack.enter_context(self.record(region, before_capture=guard))
            except Exception as exc:
                if self.closed:
                    raise
                self._reject("recording", exc)
            self.graphs[index, n] = region, replay

        def prepare():
            region.guard()
            region.poison()
            return index, n

        def run():
            replay()
            region.compare(x, hidden, injection, *output)
            return index, n

        self._check("before replay", prepare)
        self._check("comparison", run)
        self.checked += 1
        reduced = region.outputs[0].clone()
        self.ready = index, ctx, hidden, reduced, injection, region
        return reduced, None

    def _guard_consumer(self, index, region):
        region.guard()
        if self.qsa is not None and index in self.qsa.owners:
            self.qsa.check_consumer(index, region)

    def consume(self, residual, output, injection, weight, eps, count):
        index, ctx, hidden, reduced, inj, region = self.ready
        pair = None

        def check():
            nonlocal pair
            self._guard_consumer(index, region)
            if (
                ctx is not self.parent.context()
                or residual is not hidden
                or injection is not inj
                or _signature(output) != _signature(reduced)
                or weight is not region.weight
                or (_signature(weight), eps, count) != region.layout
                or not all(
                    _bitwise_equal(got, want)
                    for got, want in zip(
                        (output, residual, injection), (region.outputs[0], *region.inputs[1:]), strict=True
                    )
                )
            ):
                raise RuntimeError("Changed attention/HC handoff")
            # Allocation or readback can also fail. Include the copies in the
            # last vote, before releasing any retained GDN page snapshot.
            pair = tuple(t.clone() for t in region.outputs[1:])
            if not all(_bitwise_equal(x, y) for x, y in zip(pair, region.outputs[1:], strict=True)):
                raise RuntimeError("Changed attention/HC result copy")
            return index, region.n

        self._check("consumer", check)
        if self.qsa is not None and index in self.qsa.owners:
            self.qsa.finish()
        self.ready = None
        self.counts[index, region.n] += 1
        self.handoffs += 1
        return pair

    def _graph_keys(self):
        return set(self.graphs)

    def stats(self):
        ref = self.oracle.stats()
        keys = self._graph_keys()
        if (
            self.closed
            or self.pending is not None
            or self.ready is not None
            or ref["calls"] != ref["verify_calls"]
            or ref["calls"] != ref["combine_norm_calls"]
            or ref["calls"] != self.checked
            or self.handoffs != self.checked + self.reused
            or sum(self.counts.values()) != self.handoffs
            or ref["errors"]
            or ref["fallbacks"]
            or ref["verify_mismatches"]
            or set(self.counts) != keys
        ):
            raise RuntimeError("Incomplete attention replay")
        stats = dict(
            calls=self.handoffs,
            rows=0,
            draft_calls=0,
            draft_rows=0,
            gdn_calls=0,
            qsa_calls=0,
            graphs=len(keys),
            sites=len(self.sites),
            verify_calls=self.checked,
            native_checked=ref["calls"],
            hc_fp16_max=ref["max_abs_error"],
            handoffs=self.handoffs,
            prefills=sum(self.prompts.values()),
            prefill_rows=sum(n * v for (_, n), v in self.prompts.items()),
        )
        for i, (_, _, draft) in enumerate(self.sites):
            if any(self.prompts[i, n] != self.prompts[0, n] for n in range(3, 17)):
                raise RuntimeError("Incomplete attention prefill")
            for n in (1, 2):
                calls = self.counts[i, n]
                if not draft and calls != self.counts[0, n]:
                    raise RuntimeError("Incomplete attention decode")
                stats["rows"] += calls * n
                stats["qsa_calls" if draft or i % 4 == 3 else "gdn_calls"] += calls
                if draft:
                    stats["draft_calls"] += calls
                    stats["draft_rows"] += calls * n
        return stats

    def close(self):
        self.closed = True
        self.pending = self.ready = None
        if self.qsa is not None:
            self.qsa.close()
        if self.parent.attention is self:
            self.parent.attention = None
        self.stack.close()
        self.graphs.clear()


def _sites(runner, tp, parent):
    projections = projection._sites(runner, tp)
    blocks = list(runner.get_model().model.layers)
    if runner.speculator is not None:
        blocks.extend(runner.speculator.model.model.layers)
    mixers = [m for b in blocks for m in (b.attn_hyper_connection, b.mlp_hyper_connection)]
    if len({id(m) for m in mixers}) != len(mixers):
        raise ValueError("Expected distinct Qwen4 HC sites")
    sites = []
    for i, (block, (layer, draft)) in enumerate(zip(blocks, projections, strict=True)):
        mixer = block.mlp_hyper_connection
        linear = getattr(block, "linear_attn", None)
        if (
            (linear is None) != (draft or i % 4 == 3)
            or (i and parent.links[i - 1].source is not mixer)
            or layer.weight.device != mixer.hc_norm.weight.device
            or getattr(layer, "pcp_group", None) is not None
            or getattr(linear, "_ri_gdn_tail_910a", None) is not None
            or mixer.hc_count != 4
            or not mixer.use_combine
            or mixer.hc_two_stage_max_tokens
            or getattr(mixer, "_textgr_enabled", False)
            or mixer.hc_norm.weight.shape != (8192,)
            or not math.isfinite(mixer.config.rms_norm_eps)
            or mixer.config.rms_norm_eps <= 0
        ):
            raise ValueError("Expected plain Qwen4 output projections and adjacent MLP mixers")
        sites.append((block, layer, draft))
    return sites


def attach(stack, runner, parent):
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    with ExitStack() as scope:
        try:
            op = AttentionBridge(parent, _sites(runner, tp, parent), tp.world_size)
            op.install(scope)
        except Exception:
            parent.agree(["attention install"])
            raise
        if parent.agree([]):
            raise RuntimeError("A peer rejected attention installation")
        stack.enter_context(scope.pop_all())
        return op
