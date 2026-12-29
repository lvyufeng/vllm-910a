# SPDX-License-Identifier: Apache-2.0
"""Replay the TP expert sum and the next delayed HC combine + normalization.

The 0.36 runner owns routing and both expert contributions. Its final reduction
is in-place; the decoder then passes a view to the next mixer. Only that exact
view and the matching residual/injection can consume our prepared HC outputs.
The next down/inject and up projections still run once in the original mixer.
"""

import math
import os
from collections import Counter
from contextlib import ExitStack
from functools import partial
from typing import NamedTuple

import torch

if __package__:
    from . import ri_segment_910a as segment
    from .ri_decode_910a import _bitwise_equal, _record, _StreamBound
else:
    import ri_segment_910a as segment
    from ri_decode_910a import _bitwise_equal, _record, _StreamBound


class Link(NamedTuple):
    source: object
    runner: object
    receiver: object
    draft: bool = False


def _affine(mixer):
    return segment._signature(mixer.hc_norm.weight), mixer.config.rms_norm_eps, mixer.hc_count


class _Region(_StreamBound):
    def __init__(self, hc, reduce, receiver, states):
        self.hc, self.reduce = hc, reduce
        self.device = states.device
        self.weight = receiver.hc_norm.weight
        self.layout = _affine(receiver)
        self.inputs = tuple(states.new_empty((len(states), width)) for width in (2048, 8192, 4))
        self.outputs = tuple(states.new_empty((len(states), width)) for width in (2048, 8192, 8192))

    def stage(self, receiver, *values):
        self.bind_stream()
        if receiver.hc_norm.weight is not self.weight or _affine(receiver) != self.layout:
            raise RuntimeError("HC bridge affine or normalization changed")
        for dst, src in zip(self.inputs, values, strict=True):
            if src.shape != dst.shape or src.device != self.device or src.dtype != dst.dtype:
                raise ValueError("HC bridge operand layout changed")
            dst.copy_(src)

    def compute(self):
        local, hidden, injection = self.inputs
        reduced, combined, normalized = self.outputs
        reduced.copy_(self.reduce(local))
        pair = self.hc._hc_combine_norm(hidden, reduced, injection, self.weight, *self.layout[1:])
        combined.copy_(pair[0])
        normalized.copy_(pair[1])

    def reference(self, hidden, ref, injection):
        return self.hc._hc_combine_norm(hidden, ref, injection, self.weight, *self.layout[1:])

    def checked(self, replay, original, agree, states, trunc_size, reduced, hidden, injection):
        # The actual Ascend runner mutates its input. Never pass the caller's
        # storage to the oracle or publish before all ranks finish comparison.
        ref = original(states.clone(), trunc_size, reduced)
        for dst in self.outputs:
            dst.fill_(float("nan"))
        replay()
        errors = []
        # Submit both collectives before a local HC verification can fail.
        try:
            pair = self.reference(hidden, ref, injection)
            for label, got, want in zip(("sum", "residual", "norm"), self.outputs, (ref, *pair), strict=True):
                if not torch.isfinite(want.detach().cpu()).all() or not _bitwise_equal(got, want):
                    errors.append(label)
        except RuntimeError as exc:
            errors.append(f"reference: {exc}")
        failed = agree(errors)
        if failed or errors:
            raise RuntimeError(f"Expert/HC bridge differs from the original path: {failed or errors}")


class Bridge:
    region_type = _Region

    def __init__(self, hc, links, verify, reduce, context, agree, *, record=_record):
        self.hc, self.links, self.verify = hc, links, verify
        self.reduce, self.context, self.agree, self.record = reduce, context, agree, record
        self.stack = ExitStack()
        self.graphs = {}
        self.counts, self.prompts = Counter(), Counter()
        self.checked = 0
        self.closed = False
        self.pending = self.ready = None

    def install(self, stack):
        if self.hc._hook is not None or not self.links:
            raise ValueError("HC bridge requires unmodified mixers")
        hooks = []
        for i, link in enumerate(self.links):
            hooks.extend(
                (
                    (link.source, "combine_and_mix", self.mix, i),
                    (link.runner, "_maybe_reduce_final_output", self.finish, i),
                )
            )
        for pos in range(3):
            if len({id(link[pos]) for link in self.links}) != len(self.links):
                raise ValueError("Aliased expert/HC bridge sites")
        if any(name in vars(obj) for obj, name, _, _ in hooks):
            raise ValueError("Existing expert/HC bridge override")
        stack.callback(self.close)
        self.hc._set_hook(self)
        for obj, name, hook, i in hooks:
            setattr(obj, name, partial(hook, i, getattr(obj, name)))
            stack.callback(delattr, obj, name)

    def mix(self, index, original, *args, **kwargs):
        if self.closed or self.pending is not None or self.ready is not None or self.hc._hook is not self:
            raise RuntimeError("Inactive or reentrant expert/HC bridge")
        result = original(*args, **kwargs)
        hidden, _, injection = result
        n = len(hidden)
        if not 1 <= n <= 16 or hidden.shape != (n, 8192) or injection.shape != (n, 4):
            raise ValueError("Expected a full delayed HC tuple")
        if n <= 2:
            self.pending = index, self.context(), hidden, injection
        return result

    def finish(self, index, original, states, trunc_size, output_is_reduced=None):
        if self.closed or self.ready is not None or self.hc._hook is not self:
            raise RuntimeError("Inactive or unconsumed expert/HC bridge")
        n = len(states)
        if self.pending is None:
            if not 3 <= n <= 16:
                raise RuntimeError("Missing expert/HC bridge inputs")
            result = original(states, trunc_size, output_is_reduced)
            self.prompts[index] += 1
            return result
        source, ctx, hidden, injection = self.pending
        self.pending = None
        if source != index or ctx is not self.context() or n != len(hidden):
            raise RuntimeError("Expert/HC bridge source or context changed")
        link = self.links[index]
        owner, receiver = link.runner, link.receiver
        if (
            os.environ.get("TASK_QUEUE_ENABLE") != "0"
            or ctx.no_compile_layers[owner.layer_name] is not owner
            or not owner._needs_final_output_reduction()
            or owner._fused_output_is_reduced
            or owner._shared_gate_add_returns_reduced_output
            or output_is_reduced
            or trunc_size not in (None, 0, 2048)
            or states.shape != (n, 2048)
            or not states.is_contiguous()
            or states.dtype != torch.float16
            or states.device != receiver.hc_norm.weight.device
        ):
            raise RuntimeError("Expected an unreduced, unpadded TP expert shard")
        key = index, n
        region = self._resolve(key, receiver, states, hidden, injection, original, trunc_size, output_is_reduced)
        # Keep the actual in-place reduction contract, including the view
        # returned by the unpadded Qwen3NextSparseMoeBlock wrapper.
        states.copy_(region.outputs[0])
        self.ready = key, ctx, hidden, states, injection, region
        return states[..., :trunc_size] if trunc_size else states

    def _resolve(self, key, receiver, states, hidden, injection, original, trunc_size, output_is_reduced):
        first = key not in self.graphs
        if first:
            region = self.region_type(self.hc, self.reduce, receiver, states)
        else:
            region, replay = self.graphs[key]
        region.stage(receiver, states, hidden, injection)
        if first:
            replay = self.stack.enter_context(self.record(region))
        if first or self.verify:
            region.checked(replay, original, self.agree, states, trunc_size, output_is_reduced, hidden, injection)
            self.checked += 1
        else:
            replay()
        if first:
            self.graphs[key] = region, replay
        return region

    def hc_combine_norm(self, residual, block_output, injection_logits, norm_weight, eps, hc_count):
        if self.ready is None:
            return self._pass_through()
        key, ctx, hidden, states, injection, region = self.ready
        if (
            self.closed
            or ctx is not self.context()
            or hidden is not residual
            or injection is not injection_logits
            or segment._signature(block_output) != segment._signature(states)
            or norm_weight is not region.weight
            or (segment._signature(norm_weight), eps, hc_count) != region.layout
        ):
            raise RuntimeError("Unexpected delayed expert/HC consumer")
        region.bind_stream()
        self.ready = None
        self.counts[key] += 1
        return region.outputs[1].clone(), region.outputs[2].clone()

    def _pass_through(self, *args):
        if self.closed or self.ready is not None or self.pending is not None:
            raise RuntimeError("Unexpected HC operation during an expert/HC bridge")
        return None  # preserve the ordinary FP16 path at every other HC site

    grouped_gemma_rmsnorm = hc_combine = hc_gate_mix = _pass_through

    def stats(self):
        if self.ready is not None or self.pending is not None:
            raise RuntimeError("Unconsumed expert/HC bridge")
        totals = dict(
            calls=0,
            rows=0,
            verify_calls=self.checked,
            graphs=len(self.graphs),
            sites=len(self.links),
            draft_calls=0,
            draft_rows=0,
            prefills=sum(self.prompts.values()),
        )
        for i, link in enumerate(self.links):
            if self.prompts[i] != self.prompts[0]:
                raise RuntimeError("Incomplete expert/HC prompt coverage")
            for n in (1, 2):
                count = self.counts[i, n]
                if not link.draft and count != self.counts[0, n]:
                    raise RuntimeError("Incomplete target bridge coverage")
                totals["calls"] += count
                totals["rows"] += n * count
                if link.draft:
                    totals["draft_calls"] += count
                    totals["draft_rows"] += n * count
        return totals

    def close(self):
        self.closed = True
        self.pending = self.ready = None
        if self.hc._hook is self:
            self.hc._set_hook(None)
        self.stack.close()
        self.graphs.clear()


def _links(model, *, draft=False):
    blocks = list(model.layers)
    if (
        len(blocks) != (1 if draft else 40)
        or {i for i, b in enumerate(blocks) if b.ple is not None} != (set() if draft else {1})
        or getattr(model, "aux_hidden_state_layers", ())
        or getattr(model, "_prefill_rows", None) is not None
        or any(b.use_hc_sequence_parallel or b.use_sequence_parallel for b in blocks)
    ):
        raise ValueError("Expected full Qwen4 HC rows without auxiliary taps or SP")
    for i, block in enumerate(blocks):
        if not draft and i == 0:
            continue  # the PLE in layer 1 materializes its residual before mix
        last = i == len(blocks) - 1
        mixer = model.hyper_connection_mixer if last else blocks[i + 1].attn_hyper_connection
        mlp = block.mlp
        if (
            mlp.replicate_shared_expert
            or mlp.is_sequence_parallel
            or not mlp.experts._needs_final_output_reduction()
            or mixer.hc_count != 4
            or mixer.use_combine == last
            or mixer.hc_norm.weight.shape != (8192,)
            or not math.isfinite(mixer.config.rms_norm_eps)
            or mixer.config.rms_norm_eps <= 0
            or getattr(mixer, "_textgr_enabled", False)
            or mixer.hc_two_stage_max_tokens
            or "combine_and_mix" in vars(mixer)
        ):
            raise ValueError("Unsupported expert reduction or HC mixer")
        yield Link(block.mlp_hyper_connection, mlp.experts, mixer, draft)


def attach(stack, runner, verify, *, factory=Bridge):
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter
    from vllm_ascend.models.qwen4_exp import hc_910a

    tp, spec = get_tp_group(), runner.speculator
    if (
        tp.world_size not in (4, 8)
        or get_pp_group().world_size != 1
        or getattr(tp.device_communicator, "quantized_ar", None) is not None
        or (spec is not None and (tp.world_size != 8 or getattr(spec, "num_speculative_steps", None) != 1))
    ):
        raise ValueError("Expert/HC bridge requires plain TP4/8 and optional TP8 k=1")
    links = list(_links(runner.get_model().model))
    if spec is not None:
        links.extend(_links(spec.model.model, draft=True))
    if any(
        isinstance(link.runner.router, ZeroExpertRouter) or link.runner.moe_config.tp_group is not tp
        for link in links
    ):
        raise ValueError("Expected the standard TP sum without a zero expert")
    op = factory(hc_910a, links, verify, *segment._domain(stack, tp))
    op.install(stack)
    return op
