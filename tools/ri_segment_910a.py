# SPDX-License-Identifier: Apache-2.0
"""Read-only two-block model-RI control for the offline Qwen4 worker.

Stage the pending HC tuple and the two independent GDN histories *before*
vLLM runs the pair. Compare a single recording against both original layer
boundaries and the live writes, without ever publishing the graph's values.
No cache pointers, request context, page IDs or default TP operations belong
in the recording. This is a verification tool, not a performance switch.
"""

from contextlib import ExitStack
from functools import partial

import torch
import torch.nn.functional as F

if __package__:
    from .probe_graph_910a import _bitwise_equal
    from .qwen4_gdn_replay import _selection
    from .ri_decode_910a import _record, _StreamBound
else:
    from probe_graph_910a import _bitwise_equal
    from qwen4_gdn_replay import _selection
    from ri_decode_910a import _record, _StreamBound


_FIELDS = ("hidden_states", "prev_block_output", "prev_injection")
_LABELS = ("hidden", "mlp", "injection", "conv", "ssm0", "ssm1")


def _inputs(kwargs):
    if kwargs.get("return_aux_hidden_state", False):
        raise ValueError("No auxiliary hidden-state taps inside a segment")
    return tuple(kwargs[k] for k in _FIELDS)


def _signature(x):
    return x.data_ptr(), x.shape, x.stride(), x.dtype, x.device


def _weights(blocks):
    for block in blocks:
        yield from block.parameters()
        # Ascend may use a derived, unregistered FP32 copy of the router.
        gate = block.mlp.experts.gate
        if hasattr(gate, "weight_fp32"):
            yield gate.weight_fp32


def _slots(gdn, layer, md, n):
    conv, state = layer.kv_cache
    slots, initial, offset = _selection(gdn, md, len(state))
    if md.num_actual_tokens != n or not initial or not 1 <= n <= len(slots):
        raise ValueError("Expected one live AR or k=1 GDN decode without padding")
    view = gdn._conv_layout(layer, conv, state, 8192 // layer.tp_size)[slots[0]]
    if len(slots) == 2 and len(view) != 4:
        raise ValueError("A k=1 segment requires a four-row convolution page")
    # Outputs only cover written columns. A one-row tail never writes the
    # second SSM slot or the last row of the wide convolution page.
    return (
        slots,
        offset,
        (view[offset : offset + 3], state[slots[offset]]),
        (view[: 2 + n], *(state[i] for i in slots[:n])),
    )


def _attention(gdn, layer, x, history, state, reduce):
    qkvz, _ = layer.in_proj_qkvz(x)
    ba, _ = layer.in_proj_ba(x)
    core, updates = _attention_core(gdn, layer, history, state, qkvz, ba, x.dtype)
    return reduce(F.linear(core, layer.out_proj.weight)), updates


def _attention_core(gdn, layer, history, state, qkvz, ba, dtype, *, recurrence=None):
    n, heads = len(qkvz), len(state)
    qkv, z = qkvz.split((8192 // layer.tp_size, 4096 // layer.tp_size), dim=-1)
    b, a = layer._split_ba_for_tp(ba)
    window, y = gdn._conv_output(layer, gdn._conv_module(layer), history, qkv, n)
    inputs = gdn._prepare_qkv(layer, y, b.contiguous(), a.contiguous(), heads, heads // 2, 128, 128)
    columns = []

    def save(i, s):
        columns.append(s.to(dtype=state.dtype, copy=True))

    run = gdn._ssm_eager if recurrence is None else recurrence
    raw = run(state.float().clone(), *inputs, store_prefix=save)
    core = gdn._gated_norm(layer.norm, raw, z.reshape_as(raw)).to(dtype).reshape(n, -1)
    return core, (window[1:], *columns)


def _experts(moe, mlp, x, reduce):
    # The ordinary runner owns ordinal advancement and events. Only replay
    # its stateless TP-only arithmetic, with exactly one explicit sum.
    owner = mlp.experts
    routed = owner.routed_experts
    logits = owner._compute_router_logits(x, x)
    weights, ids = routed._select_experts(x, logits, enable_force_load_balance=False)
    local = moe._apply_unquantized_moe_fp16(routed, x, weights, ids)
    shared = mlp.shared_expert(x)
    if mlp.replicate_shared_expert:
        return reduce(local) + shared
    return reduce(shared + local)


def _block(gdn, moe, block, pending, history, state, reduce):
    hidden, x, injection = block.attn_hyper_connection.combine_and_mix(*pending)
    attn, updates = _attention(gdn, block.linear_attn, x, history, state, reduce)
    hidden, x, injection = block.mlp_hyper_connection.combine_and_mix(hidden, attn, injection)
    return (hidden, _experts(moe, block.mlp, x, reduce), injection), updates


class _Pair(_StreamBound):
    labels = _LABELS

    def __init__(self, blocks, values, reduce, execute):
        self.blocks, self.reduce, self.execute = blocks, reduce, execute
        self.device = values[0].device
        self.weights = tuple(_weights(blocks))
        self.layout = tuple(map(_signature, self.weights))
        self.inputs = tuple(t.new_empty(t.shape) for t in values)
        self.outputs = []

    def stage(self, values):
        self.bind_stream()
        if tuple(map(_signature, _weights(self.blocks))) != self.layout:
            raise RuntimeError("Segment weight storage changed after recording")
        for dst, src in zip(self.inputs, values, strict=True):
            if src.shape != dst.shape or src.device != dst.device or src.dtype != dst.dtype:
                raise ValueError("Segment storage layout changed")
            dst.copy_(src)

    def evaluate(self):
        pending = self.inputs[:3]
        outputs = []
        for index, block in enumerate(self.blocks):
            history, state = self.inputs[3 + 2 * index : 5 + 2 * index]
            pending, updates = self.execute(block, pending, history, state, self.reduce)
            # Explicit copies make output poisoning independent of intermediate
            # tensor aliasing (in particular the strided injection views).
            outputs.append(tuple(t.contiguous().clone() for t in (*pending, *updates)))
        return outputs

    def compute(self):
        self.outputs = self.evaluate()

    def poison(self):
        for layer in self.outputs:
            for t in layer:
                t.fill_(float("nan"))

    def compare(self, expected):
        errors = []
        for index, (actual, refs) in enumerate(zip(self.outputs, expected, strict=True)):
            for label, value, ref in zip(self.labels[: len(refs)], actual, refs, strict=True):
                ref, value = ref.detach().cpu(), value.detach().cpu()
                if not torch.isfinite(ref).all() or not _bitwise_equal(value, ref):
                    delta = (ref.float() - value.float()).abs().max().item() if value.shape == ref.shape else None
                    errors.append(f"block={index + 4} {label} max_abs={delta}")
        return errors


def _snapshot(layers):
    return tuple(tuple(x.detach().to("cpu", copy=True) for x in layer) for layer in layers)


class _InvalidSample(RuntimeError):
    pass


def _measure(first, other, *, labels=_LABELS, start=4):
    changed = {}
    for idx, (a, b) in enumerate(zip(first, other, strict=True)):
        for name, x, y in zip(labels[: len(a)], a, b, strict=True):
            if (
                x.dtype != y.dtype
                or x.shape != y.shape
                or not torch.isfinite(x).all()
                or not torch.isfinite(y).all()
            ):
                raise _InvalidSample(f"Invalid segment sample at layer {idx + start}: {name}")
            if not _bitwise_equal(x, y):
                changed[f"{idx + start}.{name}"] = (x.float() - y.float()).abs().max().item()
    return changed


def _observe(region, replay, expected, *, measure=_measure, reference=None):
    # Compare the same staged inputs, without reading or rewriting live history
    # between replays. Snapshot before reusing buffers.
    live = _snapshot(expected)
    evaluate = region.evaluate if reference is None else reference
    eager = _snapshot(evaluate())
    eager_again = _snapshot(evaluate())
    region.poison()
    replay()
    recorded = _snapshot(region.outputs)
    region.poison()
    replay()
    again = _snapshot(region.outputs)
    return {
        "live_eager": measure(live, eager),
        "eager_repeat": measure(eager, eager_again),
        "eager_ri": measure(eager, recorded),
        "ri_repeat": measure(recorded, again),
        "live_ri": measure(live, recorded),
    }


def _accumulate(drift, measurements):
    for pair, diffs in measurements.items():
        stats = drift.setdefault(pair, dict(changed=0, components={}, max_abs=0.0))
        if diffs:
            stats["changed"] += 1
            stats["max_abs"] = max(stats["max_abs"], max(diffs.values()))
            for component in diffs:
                counts = stats["components"]
                counts[component] = counts.get(component, 0) + 1


def _check_private(region, replay, expected, agree, *, measure=_measure, reference=None):
    # The two upstream comparisons never qualify a replacement. Signal bad
    # samples after all device work so peers stop at the same boundary.
    try:
        measurements = _observe(region, replay, expected, measure=measure, reference=reference)
    except _InvalidSample as exc:
        measurements = None
        local = {"invalid": str(exc)}
    else:
        checks = ("eager_repeat", "eager_ri", "ri_repeat")
        local = {k: measurements[k] for k in checks if measurements[k]}
    errors = agree(local)
    if errors or local:
        raise RuntimeError(f"Ordered segment is not repeatable, rows={len(region.inputs[0])}: {errors or local}")
    return measurements


class SegmentCheck:
    region_type = _Pair
    replays_per_check = 1

    def __init__(
        self,
        blocks,
        gdn,
        context,
        metadata,
        reduce,
        execute,
        agree,
        *,
        record=_record,
        observe=False,
        ordered=False,
    ):
        if observe and ordered:
            raise ValueError("Select only one segment comparison")
        self.blocks, self.gdn, self.context, self.metadata = blocks, gdn, context, metadata
        self.reduce, self.execute, self.agree, self.record = reduce, execute, agree, record
        self.stack = ExitStack()
        self.graphs = {}
        self.pending = self.last = None
        self.observe = observe
        self.ordered = ordered
        self.drift = {}
        self.closed = False
        self.calls = self.rows = self.second_column = self.remaps = self.prefills = 0

    def _live(self, region, index, original, kwargs):
        return original(**kwargs)

    def _check_ordered(self, region, replay, expected):
        _accumulate(self.drift, _check_private(region, replay, expected, self.agree))

    def _stage(self, kwargs):
        if self.closed or self.pending is not None:
            raise RuntimeError("Inactive or reentrant segment verification")
        ctx = self.context()
        layers = [b.linear_attn for b in self.blocks]
        meta = [self.metadata(ctx.attn_metadata[layer.prefix], ctx) for layer in layers]
        if all(md.num_prefills for md in meta):
            return ctx, None, None, None
        inputs = _inputs(kwargs)
        n = len(inputs[0])
        if n not in (1, 2) or any(not torch.is_tensor(x) or x.ndim != 2 or len(x) != n for x in inputs):
            raise ValueError("Expected a live delayed HC tuple")
        steps = [_slots(self.gdn, layer, md, n) for layer, md in zip(layers, meta, strict=True)]
        if len({(len(slots), offset) for slots, offset, *_ in steps}) != 1:
            raise ValueError("Inconsistent GDN recovery across the segment")
        values = (*inputs, *(t for _, _, src, _ in steps for t in src))
        if n in self.graphs:
            region, replay = self.graphs[n]
        else:
            region, replay = self.region_type(self.blocks, values, self.reduce, self.execute), None
        region.stage(values)
        return ctx, steps, region, replay

    def enter(self, original, **kwargs):
        ctx, steps, region, replay = self._stage(kwargs)
        if steps is None:
            self.prefills += 1
            return original(**kwargs)
        boundary = self._live(region, 0, original, kwargs)
        self.pending = ctx, steps, region, replay, boundary
        return boundary

    def leave(self, original, **kwargs):
        if self.closed:
            raise RuntimeError("Inactive segment verification")
        if self.pending is None:
            ctx = self.context()
            md = ctx.attn_metadata[self.blocks[1].linear_attn.prefix]
            if not md.num_prefills:
                raise RuntimeError("Missing first segment boundary")
            return original(**kwargs)
        ctx, steps, region, replay, boundary = self.pending
        self.pending = None
        if ctx is not self.context() or any(a is not b for a, b in zip(boundary, _inputs(kwargs), strict=True)):
            raise RuntimeError("Delayed HC tuple or context changed between adjacent blocks")
        result = self._live(region, 1, original, kwargs)
        n = len(result[0])
        expected = [(*triple, *step[3]) for triple, step in zip((boundary, result), steps, strict=True)]
        replay = self._verify_pair(region, replay, expected, steps)
        self.graphs[n] = region, replay
        slots = tuple(s[0] for s in steps)
        self.remaps += int(self.last is not None and self.last != slots)
        self.last = slots
        self.second_column += steps[0][1]
        self.calls += 1
        self.rows += n
        return result

    def _verify_pair(self, region, replay, expected, steps):
        if replay is None:
            replay = self.stack.enter_context(self.record(region))
        if self.ordered:
            self._check_ordered(region, replay, expected)
        elif self.observe:
            _accumulate(self.drift, _observe(region, replay, expected))
        else:
            for _ in range(self.replays_per_check):
                region.poison()
                replay()
                local = region.compare(expected)
                errors = self.agree(local)
                if errors or local:
                    raise RuntimeError(
                        f"Segment replay differs from eager, rows={len(region.inputs[0])}: {errors or local}"
                    )
        return replay

    def stats(self):
        if self.pending is not None:
            raise RuntimeError("Unconsumed segment boundary")
        return dict(
            calls=self.calls,
            verify_calls=0 if self.observe else self.calls,
            **({"drift": self.drift} if self.observe or self.ordered else {}),
            graphs=len(self.graphs),
            rows=self.rows,
            second_column=self.second_column,
            remaps=self.remaps,
            prefills=self.prefills,
        )

    def close(self):
        self.closed = True
        self.pending = None
        self.stack.close()
        self.graphs.clear()


def _validate(blocks, tp, *, hooks=None):
    for i, block in enumerate(blocks):
        if (
            block.layer_type != "linear_attention"
            or block.ple is not None
            or block.use_hc_sequence_parallel
            or block.use_sequence_parallel
            or "forward" in vars(block)
        ):
            raise ValueError("Expected unmodified linear attention without PLE or SP")
        layer = block.linear_attn
        if (
            layer.tp_size != tp
            or layer.gqa_interleaved_layout
            or getattr(layer, "use_packed_gdn", False)
            or hasattr(layer, "in_proj_qkv")
            or not layer.out_proj.reduce_results
            or layer.out_proj.bias is not None
            or getattr(layer.out_proj, "pcp_group", None) is not None
            or (layer.num_v_heads, layer.num_k_heads, layer.head_k_dim, layer.head_v_dim) != (32, 16, 128, 128)
            or layer.conv_kernel_size != 4
            or hasattr(layer, "_ri_recurrent_910a")
            or hasattr(layer, "_ri_pages_910a")
        ):
            raise ValueError("Unsupported Qwen4 segment GDN layout")
        _validate_mlp(block.mlp, tp, hook=None if hooks is None else hooks[i])


def _validate_mlp(mlp, tp, *, hook=None):
    owner = mlp.experts
    routed = owner.routed_experts
    if (
        mlp.shared_expert is None
        or mlp.shared_expert.down_proj.reduce_results
        or not owner.is_internal_router
        or owner.moe_config.is_sequence_parallel
        or owner.moe_config.skip_final_all_reduce
        or owner.routed_scaling_factor != 1
        or owner.routed_input_transform is not None
        or owner.routed_output_transform is not None
        or routed.router.eplb_state is not None
        or getattr(routed.router, "capture_fn", None) is not None
        or routed.use_ep
        or routed.apply_router_weight_on_input
        or getattr(routed, "mix_placement", False)
        or routed.w13_weight.shape != (256, 1024 // tp, 2048)
        or routed.w2_weight.shape != (256, 2048, 512 // tp)
        or routed.w13_weight.dtype != torch.float16
        or routed.w2_weight.dtype != torch.float16
        or ("apply" in vars(routed.quant_method) if hook is None else routed.quant_method.apply is not hook)
    ):
        raise ValueError("Expected TP-only Qwen4 FP16 routing without extra hooks")
    if not mlp.replicate_shared_expert and owner.ascend_shared_experts.parallel_mode().name != "TENSOR_PARALLEL":
        raise ValueError("Expected TP-sharded shared experts")


def _domain(stack, tp):
    from vllm.forward_context import get_forward_context
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

    device = torch.device("npu", torch.npu.current_device())
    comm = PyHcclCommunicator(tp.cpu_group, device, library_path="libhccl.so")
    stack.callback(comm.close)
    if not comm.available or comm.disabled or (comm.world_size, comm.rank) != (tp.world_size, tp.rank_in_group):
        raise RuntimeError("Unable to establish the private segment HCCL domain")

    def reduce(x):
        return comm.all_reduce(x, stream=torch.npu.current_stream(device))

    def context():
        if _EXTRA_CTX.in_profile_run or torch.npu.is_current_stream_capturing():
            raise RuntimeError("Cannot check a segment during profiling or capture")
        return get_forward_context()

    def agree(local_errors):
        # Stop all ranks at the same boundary on any numerical mismatch.
        gathered = [None] * tp.world_size
        torch.distributed.all_gather_object(gathered, local_errors, group=tp.cpu_group)
        return {rank: err for rank, err in enumerate(gathered) if err}

    return reduce, context, agree


def attach(
    stack, runner, *, observe=False, ordered=False, cuts=False, live_int8=None, fused_pair=None, domain=None
):
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.attention import gdn_910a as gdn
    from vllm_ascend.attention.gdn import _host_gdn_metadata
    from vllm_ascend.models.qwen4_exp import hc_910a
    from vllm_ascend.ops.fused_moe import moe_910a as moe

    tp, core = get_tp_group(), runner.get_model().model
    if (
        tp.world_size not in (4, 8)
        or get_pp_group().world_size != 1
        or len(core.layers) != 40
        or getattr(core, "aux_hidden_state_layers", ())
        or getattr(tp.device_communicator, "quantized_ar", None) is not None
        or get_ascend_config().enable_force_eplb
        or hc_910a._hook is not None
        or gdn._fused_ssm is not None
        or moe._fused_executor is not None
    ):
        raise ValueError("Expected the unmodified Qwen4 TP4/TP8 target")
    blocks = core.layers[4], core.layers[5]
    hooks = None
    if live_int8 is not None:
        if cuts == ordered or observe or tp.world_size != 8:
            raise ValueError("Only the TP8 INT8 pair comparison accepts expert hooks")
        if __package__:
            from .ri_pair_int8_910a import Int8Check, checked_hooks
        else:
            from ri_pair_int8_910a import Int8Check, checked_hooks
        hooks = checked_hooks(blocks, live_int8)
    _validate(blocks, tp.world_size, hooks=hooks)
    if fused_pair is not None and not (ordered and hooks is not None):
        raise ValueError("Native pair requires an ordered check with verified TP8 routes")
    if cuts and (observe or ordered):
        raise ValueError("Live projection inputs are exclusive to the cut comparison")
    reduce, context, agree = _domain(stack, tp) if domain is None else domain
    checker = SegmentCheck
    execute = partial(_block, gdn, moe)
    if cuts:
        if __package__:
            from .ri_pair_cuts_910a import CutCheck, cut_block
        else:
            from ri_pair_cuts_910a import CutCheck, cut_block
        checker = CutCheck if hooks is None else partial(Int8Check, hooks=hooks)
        execute = partial(cut_block, hc_910a, gdn)
    elif ordered and hooks is not None:
        if __package__:
            from .ri_ordered_pair_910a import OrderedInt8Check, ordered_pair_executor
        else:
            from ri_ordered_pair_910a import OrderedInt8Check, ordered_pair_executor
        checker = partial(OrderedInt8Check, hooks=hooks)
        if fused_pair is not None:
            if __package__:
                from .ri_native_pair_910a import factory
            else:
                from ri_native_pair_910a import factory
            checker = factory(blocks, hooks, hc_910a, gdn, *fused_pair)
        execute = ordered_pair_executor(blocks, hc_910a, gdn)
    elif ordered:
        if __package__:
            from .ri_order_910a import ordered_executor
        else:
            from ri_order_910a import ordered_executor
        execute = ordered_executor(blocks, hc_910a, partial(_attention_core, gdn))
    op = checker(blocks, gdn, context, _host_gdn_metadata, reduce, execute, agree, observe=observe, ordered=ordered)
    stack.callback(op.close)
    for block, hook in zip(blocks, (op.enter, op.leave), strict=True):
        block.forward = partial(hook, block.forward)
        stack.callback(delattr, block, "forward")
    return op
