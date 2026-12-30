# SPDX-License-Identifier: Apache-2.0
"""Read-only TP8 k=1 draft suffix, from gated QSA rows to both HC outputs.

vLLM owns the QSA indexer, its cache update, the ordinary forward and sampling.
Record neither the shared embedding nor any caller storage. The three taps are
on the local predictor instance only, and each returns the original object.
"""

from contextlib import ExitStack
from functools import partial

import torch

if __package__:
    from . import ri_segment_910a as segment
    from .ri_decode_910a import _record, _StreamBound
    from .ri_order_910a import _Linear, _Mix, _OrderedExperts
else:
    import ri_segment_910a as segment
    from ri_decode_910a import _record, _StreamBound
    from ri_order_910a import _Linear, _Mix, _OrderedExperts


_LABELS = ("attn", "hidden", "mlp_input", "injection", "mlp", "multi", "sample")
_measure = partial(segment._measure, labels=_LABELS, start=40)


class _Suffix:
    def __init__(self, block, final, hc, *, experts=_OrderedExperts):
        self.out = _Linear(block.self_attn.o_proj, 2048, 512)
        self.mix = _Mix(hc, block.mlp_hyper_connection)
        self.experts = experts(block.mlp, 8)
        self.final = _Mix(hc, final, final=True)

    def __call__(self, gated, residual, injection, reduce, *, expert=None):
        attn = reduce(self.out(gated))
        hidden, x, inj = self.mix((residual, attn, injection))
        extra = ()
        if expert is None:
            mlp = self.experts(x, reduce)
        else:
            shared, routed = self.experts.shared(x), expert(x)
            local = shared + routed
            mlp = reduce(local)
            extra = shared, routed, local
        multi, sample, _ = self.final((hidden, mlp, inj))
        return attn, hidden, x, inj, mlp, multi, sample, *extra


class _Region(_StreamBound):
    def __init__(self, plan, reduce, gated):
        self.plan, self.reduce = plan, reduce
        self.device = gated.device
        self.inputs = tuple(gated.new_empty((len(gated), width)) for width in (512, 8192, 4))

    def stage(self, index, src):
        self.bind_stream()
        dst = self.inputs[index]
        if src.shape != dst.shape or src.device != self.device or src.dtype != torch.float16:
            raise ValueError("Unexpected TP8 draft input layout")
        dst.copy_(src)

    def evaluate(self):
        return [tuple(t.contiguous().clone() for t in self.plan(*self.inputs, self.reduce))]

    def compute(self):
        self.outputs = self.evaluate()

    def poison(self):
        for t in self.outputs[0]:
            t.fill_(float("nan"))


class DraftCheck:
    region_type = _Region

    def __init__(self, block, final, plan, reduce, context, agree, *, record=_record):
        self.block, self.final, self.plan = block, final, plan
        self.reduce, self.context, self.agree, self.record = reduce, context, agree, record
        self.weights = tuple(self._weights())
        self.layout = tuple(map(segment._signature, self.weights))
        self.stack = ExitStack()
        self.graphs, self.drift = {}, {}
        self.calls = self.rows = self.prefills = 0
        self.pending = None
        self.closed = False

    def _weights(self):
        yield from segment._weights((self.block,))
        yield from self.final.parameters()

    def _hooks(self):
        return (
            (self.block.self_attn.o_proj, "forward", self.project),
            (self.block.mlp_hyper_connection, "combine_and_mix", self.mix),
            (self.final, "combine_and_mix", self.finish),
        )

    def install(self, stack):
        hooks = self._hooks()
        if any(name in vars(owner) for owner, name, _ in hooks):
            raise ValueError("Draft suffix conflicts with an existing hook")
        stack.callback(self.close)
        for owner, name, hook in hooks:
            setattr(owner, name, partial(hook, getattr(owner, name)))
            stack.callback(delattr, owner, name)

    def project(self, original, input_):
        if self.closed or self.pending is not None:
            raise RuntimeError("Inactive or reentrant draft suffix")
        ctx, n = self.context(), len(input_)
        if not 1 <= n <= 16 or input_.shape != (n, 512) or input_.dtype != torch.float16:
            raise ValueError("Expected unpadded TP8 QSA rows")
        if tuple(map(segment._signature, self._weights())) != self.layout:
            raise RuntimeError("Draft weight storage changed")
        region, replay = self.graphs.get(n, (None, None))
        if n <= 2:
            if region is None:
                region = self.region_type(self.plan, self.reduce, input_)
            region.stage(0, input_)
        result = original(input_)
        if result[1] is not None or result[0].shape != (n, 2048):
            raise ValueError("Expected a reduced draft projection without bias")
        self.pending = ctx, region, replay, result[0], None
        return result

    def _boundary(self):
        if self.closed or self.pending is None or self.pending[0] is not self.context():
            raise RuntimeError("Missing draft projection or changed context")
        return self.pending

    def mix(self, original, residual, attn, injection):
        ctx, region, replay, projected, previous = self._boundary()
        if previous is not None or projected is not attn:
            raise RuntimeError("Unexpected draft attention boundary")
        if region is not None:
            region.stage(1, residual)
            region.stage(2, injection)
        result = original(residual, attn, injection)
        self.pending = ctx, region, replay, attn, result
        return result

    def finish(self, original, hidden, mlp, inj):
        _, region, replay, attn, boundary = self._boundary()
        self.pending = None
        if boundary is None or boundary[0] is not hidden or boundary[2] is not inj:
            raise RuntimeError("Unexpected draft HC boundary")
        result = original(hidden, mlp, inj)
        multi, sample, extra = result
        n = len(attn)
        if extra is not None or multi.shape != (n, 8192) or sample.shape != (n, 2048):
            raise ValueError("Unexpected final draft mixer layout")
        if region is None:
            self.prefills += 1
            return result
        live = [(attn, *boundary, mlp, multi, sample)]
        replay, checks = self._check(region, replay, live)
        segment._accumulate(self.drift, checks)
        self.graphs[n] = region, replay
        self.calls += 1
        self.rows += n
        return result

    def _check(self, region, replay, live):
        if replay is None:
            replay = self.stack.enter_context(self.record(region))
        return replay, segment._check_private(region, replay, live, self.agree, measure=_measure)

    def stats(self):
        if self.pending is not None:
            raise RuntimeError("Unconsumed draft boundary")
        return dict(
            calls=self.calls,
            verify_calls=self.calls,
            rows=self.rows,
            graphs=len(self.graphs),
            prefills=self.prefills,
            drift=self.drift,
        )

    def close(self):
        self.closed = True
        self.pending = None
        self.stack.close()
        self.graphs.clear()


def attach(stack, runner, *, live_int8=None, domain=None):
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.models.qwen4_exp import hc_910a
    from vllm_ascend.ops.fused_moe import moe_910a

    tp, spec = get_tp_group(), runner.speculator
    if (
        tp.world_size != 8
        or get_pp_group().world_size != 1
        or getattr(spec, "num_speculative_steps", None) != 1
        or getattr(tp.device_communicator, "quantized_ar", None) is not None
        or get_ascend_config().enable_force_eplb
        or hc_910a._hook is not None
        or moe_910a._fused_executor is not None
    ):
        raise ValueError("Draft suffix requires unmodified TP8 k=1")
    predictor = spec.model.model
    if (
        predictor.num_mtp_layers != 1
        or len(predictor.layers) != 1
        or predictor.use_hc_sequence_parallel
        or getattr(predictor, "_prefill_rows", None) is not None
    ):
        raise ValueError("Expected a single full-row MTP predictor")
    block, final = predictor.layers[0], predictor.hyper_connection_mixer
    out = block.self_attn.o_proj
    if (
        block.layer_type != "indexed_attention"
        or block.ple is not None
        or block.use_sequence_parallel
        or block.use_hc_sequence_parallel
        or not out.input_is_parallel
        or not out.reduce_results
        or not out.return_bias
        or out.tp_size != 8
        or out.tp_rank != tp.rank_in_group
        or out.weight.dtype != torch.float16
        or getattr(out, "custom_op", None) is not None
    ):
        raise ValueError("Expected a TP8 QSA draft projection without PLE or SP")
    if live_int8 is None:
        segment._validate_mlp(block.mlp, 8)
        plan = _Suffix(block, final, hc_910a)
        checker = DraftCheck
    else:
        if __package__:
            from .ri_draft_int8_910a import Int8DraftCheck, checked_hook, make_plan
        else:
            from ri_draft_int8_910a import Int8DraftCheck, checked_hook, make_plan
        hook = checked_hook(block, live_int8)
        segment._validate_mlp(block.mlp, 8, hook=hook)
        plan = make_plan(block, final, hc_910a)
        checker = partial(Int8DraftCheck, hook=hook)
    if domain is None:
        domain = segment._domain(stack, tp)
    op = checker(block, final, plan, *domain)
    op.install(stack)
    return op
