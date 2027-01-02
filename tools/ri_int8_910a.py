# SPDX-License-Identifier: Apache-2.0
"""Opt-in local model-RI replay for true INT8 experts and the vocabulary head."""

import ctypes as ct
import os
from contextlib import ExitStack, contextmanager

import torch

if __package__:
    from .probe_graph_910a import _Acl, _bitwise_equal, _record_experts, _setup_experts_lib, model_ri
    from .ri_decode_910a import _record, _StreamBound
else:
    from probe_graph_910a import _Acl, _bitwise_equal, _record_experts, _setup_experts_lib, model_ri
    from ri_decode_910a import _record, _StreamBound


def _need_task_queue():
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("INT8 model-RI requires TASK_QUEUE_ENABLE=0")


def _check_stream(op, stream):
    device = op.device
    if op.stream is not stream:
        raise RuntimeError("INT8 operator stream changed")
    if torch.npu.current_device() != device.index:
        raise RuntimeError("INT8 model-RI device changed")
    if torch.npu.current_stream(device).npu_stream != stream.npu_stream:
        raise RuntimeError("INT8 model-RI execution stream changed")
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Cannot nest INT8 model-RI in a stream capture")


# The 0.36 model does not reproduce router weights bit for bit. On ts-87 the
# selected experts were always the same set while the FP16 weights differed by
# one to eight units in the last place between the eight shards of one request,
# by up to 23 units between two requests with the same prompt, and one
# comparison saw two tied experts in swapped slot order. Route agreement
# therefore compares, per row, the selected ids exactly -- as a set, since the
# slot order of tied experts is not a routing decision and the weight belongs
# to its id -- and the weight of each id within this many units of the
# same-signed encoding, about 2.8 times the largest measured distance.
# Anything wider, and any different expert, is still a rejected disagreement.
ROUTE_ULPS = 64


class RouteTag:
    """One snapshot of the selected routes, comparable across ranks and runs."""

    def __init__(self, ids, weights):
        self.ids = ids
        self.weights = weights
        self.rows = _canonical_rows(ids, weights)

    def __eq__(self, other):
        if not isinstance(other, RouteTag):
            return NotImplemented
        if len(self.rows) != len(other.rows):
            return False
        for mine, theirs in zip(self.rows, other.rows, strict=True):
            if len(mine) != len(theirs):
                return False
            for (id_a, weight_a), (id_b, weight_b) in zip(mine, theirs, strict=True):
                if id_a != id_b or not _weight_agrees(weight_a, weight_b):
                    return False
        return True

    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    __hash__ = None


def _canonical_rows(ids, weights):
    # Sort each row by id so that a tie that swaps two slots compares equal
    # while a different expert, or a weight that moved to another id, does not.
    rows = []
    for row_ids, row_weights in zip(ids, weights, strict=True):
        if len(row_ids) != len(row_weights):
            raise ValueError("Route snapshot rows disagree")
        rows.append(tuple(sorted(zip(row_ids, row_weights, strict=True))))
    return tuple(rows)


def _weight_agrees(mine, theirs, ulps=ROUTE_ULPS):
    # ``weights`` holds the FP16 bit patterns as signed 16-bit integers.
    if mine == theirs:
        return True
    ua, ub = mine & 0xFFFF, theirs & 0xFFFF
    if not (ua & 0x7FFF) and not (ub & 0x7FFF):
        return True  # +0 and -0 carry the same weight
    if (ua >> 15) != (ub >> 15) or (ua & 0x7C00) == 0x7C00 or (ub & 0x7C00) == 0x7C00:
        return False  # opposite signs, or a non-finite value that is not identical
    return abs((ua & 0x7FFF) - (ub & 0x7FFF)) <= ulps


@contextmanager
def _record_head(graph):
    lib = graph.op.lib
    lib.head_record_bytes.argtypes = []
    lib.head_record_bytes.restype = ct.c_size_t
    lib.head_record.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.POINTER(ct.c_void_p),
        ct.c_size_t,
        ct.c_void_p,
    ]
    lib.head_record.restype = ct.c_int
    commands = ct.create_string_buffer(lib.head_record_bytes())
    pointers = (ct.c_void_p * 8)(*graph.addresses)

    def record(stream):
        rc = lib.head_record(commands, ct.sizeof(commands), len(graph.x), pointers, len(pointers), stream)
        if rc:
            raise RuntimeError(f"head_record failed: {rc}")

    graph.op.stream.synchronize()
    try:
        with model_ri(_Acl(), record, graph.op.stream, sync_each=False) as execute:
            graph.commands, graph.pointers = commands, pointers
            yield execute
    finally:
        graph.commands = graph.pointers = None


class _HeadGraph:
    def __init__(self, op, x):
        self.op = op
        self.x = x.contiguous().clone()
        self.out = torch.empty((len(x), op.vocab), device=x.device, dtype=torch.float32)
        self.tensors = self.buffers()
        self.addresses = tuple(t.data_ptr() for t in self.tensors)
        self.commands = self.pointers = None

    def buffers(self):
        op = self.op
        return self.x, op.az, op.sx, op.weight, op.scales, self.out, *op.params[len(self.x)]

    def check_storage(self):
        for saved, address, current in zip(self.tensors, self.addresses, self.buffers(), strict=True):
            if saved is not current or address != current.data_ptr():
                raise RuntimeError("INT8 head storage changed after graph recording")


class HeadReplay:
    """One graph per row count. First replay and optional later checks use eager INT8."""

    MAX_ROWS = 16

    def __init__(self, op, verify=False, *, record=None):
        _need_task_queue()
        self.op = op
        self.stream = op.stream
        self.verify = verify
        self.record = record or _record_head
        self.stack = ExitStack()
        self.graphs = {}
        self.calls = self.rows = self.checked = self.fallbacks = 0
        self.closed = False

    def __call__(self, x):
        op = self.op
        if self.closed or os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Inactive INT8 head replay or invalid task queue")
        if (
            x.device != op.device
            or x.ndim != 2
            or x.dtype != torch.float16
            or x.shape[1] != op.hidden
            or not 1 <= len(x) <= self.MAX_ROWS
        ):
            raise ValueError("Expected 1..16 FP16 rows on the INT8 head device")
        _check_stream(op, self.stream)
        n = len(x)
        first = n not in self.graphs
        try:
            if not first:
                graph, replay = self.graphs[n]
                graph.check_storage()
            if first or self.verify:
                reference = op(x)
            if first:
                graph = _HeadGraph(op, x)
                replay = self.stack.enter_context(self.record(graph))
            graph.x.copy_(x)
            if first or self.verify:
                op.az.zero_()
                op.sx.zero_()
                graph.out.fill_(float("nan"))
            replay()
            if first or self.verify:
                expected = reference.cpu()
                if not torch.isfinite(expected).all() or not _bitwise_equal(graph.out, expected):
                    raise RuntimeError("INT8 vocabulary graph differs bitwise from eager INT8")
                self.checked += 1
            if first:
                self.graphs[n] = graph, replay
            self.calls += 1
            self.rows += n
            return graph.out.clone()
        except BaseException:
            self.close()
            raise

    def stats(self):
        return dict(calls=self.calls, rows=self.rows, verify_calls=self.checked, shapes=sorted(self.graphs))

    def close(self):
        if not self.closed:
            self.closed = True
            self.stack.close()
            self.graphs.clear()


class _RouteRegion(_StreamBound):
    """Check the exact buffers later consumed by native expert kernels."""

    def __init__(self, ids, rows):
        self.device = ids.device
        self.ids = ids.new_empty((rows, 8))
        self.raw = ids.new_empty(self.ids.shape, dtype=torch.float32)
        self.weights = ids.new_empty(self.ids.shape, dtype=torch.float16)
        self.valid = ids.new_zeros((), dtype=torch.float32)
        self.layout = tuple((t, t.data_ptr(), t.shape, t.dtype) for t in self.buffers())
        if self.device.type == "npu":
            import torch_npu

            if any(
                t.data_ptr() % 32 or torch_npu.get_npu_format(t) not in (0, 2) for t in (self.ids, self.weights)
            ):
                raise ValueError("Expected aligned dense INT8 route buffers")

    def buffers(self):
        return self.ids, self.raw, self.weights, self.valid

    def stage(self, ids, weights):
        self.bind_stream()
        for t, (saved, ptr, shape, dtype) in zip(self.buffers(), self.layout, strict=True):
            if (
                t is not saved
                or t.data_ptr() != ptr
                or t.shape != shape
                or t.dtype != dtype
                or not t.is_contiguous()
            ):
                raise RuntimeError("INT8 routing storage changed after recording")
        if len(ids) == len(self.ids):
            self.ids.copy_(ids)
            self.raw.copy_(weights)
        else:
            # A short prompt following a longer one must not inherit routes.
            self.ids.zero_()
            self.raw.zero_()
            self.ids[: len(ids)].copy_(ids)
            self.raw[: len(ids)].copy_(weights)

    def compute(self):
        self.weights.copy_(self.raw)
        # 65520 rounds to infinity in binary16. Guard the source as well in
        # case the device conversion saturates to the largest finite value.
        good = (self.ids >= 0) & (self.ids < 256) & (self.raw.abs() < 65520.0) & torch.isfinite(self.weights)
        self.valid.copy_(good.float().sum())


class DeviceRoutes:
    """One guard per shape, shared across layers of one model on one stream.

    Keep this graph separate: a passing verdict must reach the host before
    any expert kernel can dereference a route-dependent address.
    """

    def __init__(self, device, *, record=None, fixed_prompt=False):
        _need_task_queue()
        self.device, self.record = device, record or _record
        self.fixed_prompt = fixed_prompt
        self.graphs = {}
        self.stack = ExitStack()
        self.calls = self.rows = self.audits = 0
        self.closed = False

    def stage(self, ids, weights, check):
        _need_task_queue()
        if self.closed:
            raise RuntimeError("Closed INT8 route validation")
        # Reject int64 rather than narrow: even a large ID could wrap to 0.
        if (
            ids.dtype != torch.int32
            or ids.ndim != 2
            or ids.shape[1] != 8
            or not 1 <= len(ids) <= 16
            or weights.shape != ids.shape
            or weights.dtype not in (torch.float32, torch.float16)
            or ids.device != self.device
            or weights.device != self.device
        ):
            raise ValueError("Device routes require [1..16,8] int32 IDs and FP16/FP32 weights")
        n = len(ids)
        capacity = 16 if self.fixed_prompt and n > 2 else n
        if self.fixed_prompt and check is not True:
            raise RuntimeError("Fixed INT8 prompt routes require verification")
        if capacity not in self.graphs:
            region = _RouteRegion(ids, capacity)
            region.stage(ids, weights)
            replay = self.stack.enter_context(self.record(region))
            self.graphs[capacity] = region, replay
        else:
            region, replay = self.graphs[capacity]
            region.stage(ids, weights)
        # A skipped replay must not reuse a previous passing verdict.
        region.valid.zero_()
        replay()
        if region.valid.item() != capacity * 8:
            raise ValueError("Invalid INT8 device route: out-of-range ID or non-finite FP16 weight")
        if check:
            checked_ids = region.ids if n == capacity else region.ids[:n]
            checked_weights = region.weights if n == capacity else region.weights[:n]
            if not _bitwise_equal(checked_ids, ids) or not _bitwise_equal(checked_weights, weights.half()):
                raise RuntimeError("Staged INT8 routes differ from the upstream tensors")
            if capacity > n and any(t.cpu()[n:].count_nonzero() for t in (region.ids, region.raw, region.weights)):
                raise RuntimeError("Nonzero fixed INT8 route padding")
            self.audits += 1
        self.calls += 1
        self.rows += n
        return region.ids, region.weights

    def stats(self):
        return dict(
            route_checks=self.calls, route_rows=self.rows, route_audits=self.audits, route_graphs=len(self.graphs)
        )

    def close(self):
        self.closed = True
        self.stack.close()
        self.graphs.clear()


class _ExpertGraph:
    def __init__(self, op, n, tensors, scratch, packed, params):
        self.op, self.n = op, n
        self.x, self.ids, self.weights = tensors[:3]
        self.out = tensors[3 + len(packed) + len(scratch)]
        self.tensors, self.scratch, self.packed, self.params = tensors, scratch, packed, params
        self.addresses = tuple(t.data_ptr() for t in tensors)
        self.replay = None

    def buffers(self):
        op = self.op
        return (
            self.x,
            self.ids,
            self.weights,
            *op.packed,
            op.xz,
            op.sx,
            op.act,
            op.az,
            op.sa,
            self.out,
            *op.params[self.n],
        )

    def check_storage(self):
        try:
            current = self.buffers()
        except KeyError as exc:
            raise RuntimeError("INT8 expert storage changed after graph recording") from exc
        if len(current) != len(self.tensors) or any(
            saved is not kept or kept.data_ptr() != address
            for saved, kept, address in zip(self.tensors, current, self.addresses, strict=True)
        ):
            raise RuntimeError("INT8 expert storage changed after graph recording")


class ExpertCommands:
    """Embed four TP8 launches in an enclosing recording, not a nested RI.

    Only packed parameters and shape metadata come from the checked reader.
    The caller chooses the input and output addresses. Scratch and the two
    ABI descriptors are private even when the eager operator is shared.
    """

    def __init__(self, graph, x, ids, weights, out):
        self.graph = graph
        op, n = graph.op, graph.n
        if (
            op.width != 64
            or n not in (1, 2)
            or len(graph.tensors) != 17
            or x.shape != (n, 2048)
            or out.shape != x.shape
            or ids.shape != (n, 8)
            or weights.shape != ids.shape
            or x.dtype != torch.float16
            or out.dtype != x.dtype
            or ids.dtype != torch.int32
            or weights.dtype != x.dtype
        ):
            raise ValueError("Expected TP8 W8A8 expert storage for one or two rows")
        self.x, self.ids, self.weights, self.out = x, ids, weights, out
        self.scratch = tuple(torch.empty_like(t) for t in graph.scratch)
        self.args = self.buffers()
        if any(t.data_ptr() % 32 or not t.is_contiguous() or t.device != op.device for t in self.args):
            raise ValueError("Expected aligned dense expert operands")
        if op.device.type == "npu":
            import torch_npu

            if any(torch_npu.get_npu_format(t) not in (0, 2) for t in self.args):
                raise ValueError("Expected base-format expert operands")
        self.saved = tuple((t.data_ptr(), t.shape, t.dtype) for t in self.args)
        self.lib = op.lib
        _setup_experts_lib(self.lib)
        size = self.lib.moe_record_bytes()
        if not 0 < size <= 4096:
            raise RuntimeError("Invalid W8A8 recording descriptor size")
        self.warmup, self.command = ct.create_string_buffer(size), ct.create_string_buffer(size)

    def buffers(self):
        op = self.graph.op
        return (self.x, self.ids, self.weights, *op.packed, *self.scratch, self.out, *op.params[self.graph.n])

    def check_storage(self):
        self.graph.check_storage()
        if self.graph.op.lib is not self.lib or any(
            t is not original or (t.data_ptr(), t.shape, t.dtype) != layout or not t.is_contiguous()
            for t, original, layout in zip(self.buffers(), self.args, self.saved, strict=True)
        ):
            raise RuntimeError("Embedded expert storage changed after recording")

    def submit(self, region):
        stream = torch.npu.current_stream(region.device).npu_stream
        if stream == region.execution.npu_stream:
            command = self.warmup
        elif stream == region.capture_stream.npu_stream:
            command = self.command
        else:
            raise RuntimeError("Unexpected embedded expert recording stream")
        for t in self.scratch:
            t.zero_()
        self.pointers = _record_experts(self.lib, command, self.graph.n, 64, self.args, stream)
        return self.out


class ExpertReplay:
    """One local expert graph per row count. First replay and optional later checks use eager INT8."""

    MAX_ROWS = 16
    fixed_prompt = False

    def __init__(self, op, verify=False, *, record=None, routes=None):
        _need_task_queue()
        if getattr(routes, "fixed_prompt", False) != self.fixed_prompt:
            raise ValueError("INT8 prompt and route bank modes must match")
        self.op = op
        self.stream = op.stream
        self.routes = routes
        self.guard_replay = False
        self.join = None  # optional owner of the combined 1/2-row recording
        self.verify = verify
        self.record = record or self._record
        self.stack = ExitStack()
        self.graphs = {}
        self.calls = self.rows = self.checked = self.first_checked = self.fallbacks = 0
        self.closed = False

    @contextmanager
    def _record(self, graph):
        op = self.op
        lib = op.lib
        if not hasattr(lib, "moe_record"):
            raise RuntimeError("INT8 expert library has no moe_record entry")
        _setup_experts_lib(lib)
        size = lib.moe_record_bytes()
        if not 0 < size <= 4096:
            raise RuntimeError("Invalid W8A8 recording descriptor size")
        commands = ct.create_string_buffer(size)

        def submit(stream):
            graph.pointers = _record_experts(lib, commands, graph.n, op.width, graph.tensors, stream)

        # Fence static routing IDs before a recording stream can touch them.
        op.stream.synchronize()
        with model_ri(_Acl(), submit, op.stream, sync_each=False) as execute:
            yield execute

    def _validate(self, x, topk_weights, topk_ids, check):
        op = self.op
        if x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.float16 or x.device != op.device:
            raise ValueError("Expected [T,2048] FP16 activations on the INT8 expert device")
        if topk_ids.shape != (len(x), 8) or topk_weights.shape != (len(x), 8):
            raise ValueError("Expected [T,8] routing IDs and weights")
        if topk_ids.dtype not in (torch.int32, torch.int64) or topk_weights.dtype not in (
            torch.float16,
            torch.float32,
        ):
            raise ValueError("Expected integer expert IDs and FP16/FP32 routing weights")
        if topk_weights.device != op.device or topk_ids.device != op.device:
            raise ValueError("all expert inputs must be on the same device")
        if self.routes is not None:
            return self.routes.stage(topk_ids, topk_weights, check)
        host_ids = topk_ids.detach().cpu()
        if ((host_ids < 0) | (host_ids >= 256)).any():
            raise ValueError("expert ID outside [0, 256)")
        if not torch.isfinite(topk_weights.detach().cpu().half()).all():
            raise ValueError("non-finite FP16 routing weights")
        return host_ids.to(torch.int32).to(op.device), None

    def __call__(self, x, topk_weights, topk_ids):
        op = self.op
        if self.closed or os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("Inactive INT8 expert replay or invalid task queue")
        _check_stream(op, self.stream)
        n = len(x) if x.ndim else 0
        if not 1 <= n <= self.MAX_ROWS:
            raise ValueError(f"INT8 expert replay supports 1..{self.MAX_ROWS} rows")
        first = n not in self.graphs
        ids, weights = self._validate(x, topk_weights, topk_ids, first or self.verify)
        join = self.join if n <= 2 else None
        try:
            if not first:
                graph = self.graphs[n]
                graph.check_storage()
                if graph.join is not join:
                    raise RuntimeError("INT8 graph owner changed after recording")
                if self.routes is not None and (graph.ids is not ids or graph.weights is not weights):
                    raise RuntimeError("INT8 route buffers no longer match the expert graph")
            reference = op(x, topk_weights, topk_ids) if first or self.verify else None
            if first:
                x_static = x.contiguous().clone()
                if self.routes is None:
                    ids_static = torch.zeros((n, 8), device=op.device, dtype=torch.int32)
                    weights_static = torch.zeros((n, 8), device=op.device, dtype=torch.float16)
                else:
                    ids_static, weights_static = ids, weights
                out = torch.empty_like(x_static)
                packed = tuple(op.packed)
                scratch = (op.xz, op.sx, op.act, op.az, op.sa)
                params = tuple(op.params[n])
                tensors = (x_static, ids_static, weights_static, *packed, *scratch, out, *params)
                graph = _ExpertGraph(op, n, tensors, scratch, packed, params)
                graph.join = join
                if join is None:
                    graph.replay = self.stack.enter_context(self.record(graph))
            graph.x.copy_(x)
            if self.routes is None:
                graph.ids.copy_(ids)
                graph.weights.copy_(topk_weights.to(torch.float16))
            if join is not None:
                # The joint recorder checks the routed shard together with
                # the local sum, TP result and HC pair before returning it.
                result = join(graph, x, reference)
            else:
                for tensor in graph.scratch:
                    tensor.zero_()
                graph.out.fill_(float("nan") if self.guard_replay else -1024)
                graph.replay()
                if first or self.verify:
                    expected = reference.cpu()
                    if not torch.isfinite(expected).all() or not _bitwise_equal(graph.out, expected):
                        raise RuntimeError(f"INT8 expert graph rows={n} differs bitwise from eager INT8")
                result = graph.out.clone()
            if first or self.verify:
                self.checked += 1
                if first:
                    self.first_checked += 1
            if first:
                self.graphs[n] = graph
            self.calls += 1
            self.rows += n
            return result
        except BaseException:
            self.close()
            raise

    def stats(self):
        return dict(
            calls=self.calls,
            rows=self.rows,
            verify_calls=self.checked,
            graphs=len(self.graphs),
            first_checks=self.first_checked,
            fallbacks=self.fallbacks,
        )

    def close(self):
        if not self.closed:
            self.closed = True
            self.stack.close()
            self.graphs.clear()


class _RoutedCall:
    def __init__(self, layer, graph, result_type):
        self.layer, self.graph, self.result_type = layer, graph, result_type
        self.calls = self.rows = 0
        self.installed = True
        self.original = layer.quant_method.apply
        self.warm = None

    def __call__(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        if self.warm is not None:
            with self.warm.dispatch(self, x):
                return self._apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        return self._apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

    def _apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if not self.installed:
            raise RuntimeError("Inactive INT8 expert hook")
        try:
            if layer is not self.layer or shared_experts is not None or shared_experts_input is not None:
                raise RuntimeError("expected only the target layer's routed contribution")
            if getattr(layer, "_ascend_moe_lora_context", None) is not None:
                raise RuntimeError("INT8 routed experts cannot run with LoRA")
        except RuntimeError:
            if self.graph.fixed_prompt:
                self.graph.reject()
            raise
        # The verified fixed-grid reader must also vote on invalid shapes;
        # never send a single rank to the fallback before that rendezvous.
        if not self.graph.fixed_prompt and (x.ndim != 2 or not 1 <= len(x) <= self.graph.MAX_ROWS):
            self.graph.fallbacks += 1
            return self.original(layer, x, topk_weights, topk_ids, None, None)
        routed = self.graph(x, topk_weights, topk_ids)
        self.calls += 1
        self.rows += len(x)
        return self.result_type(routed_out=routed, expert_tokens=None)


class _HeadProjection:
    def __init__(self, head, op):
        self.head, self.op = head, op

    def __call__(self, head, hidden, head_dtype):
        if head is not self.head:
            raise RuntimeError("the target projection must not be used for another head")
        return self.op(hidden)


class _HeadCall:
    def __init__(self, head, graph, fallback):
        self.head, self.graph, self.fallback = head, graph, fallback
        self.calls = self.rows = 0
        self.installed = True
        self.warm = None

    def __call__(self, head, hidden, head_dtype):
        if self.warm is not None:
            with self.warm.dispatch(self, hidden):
                return self._apply(head, hidden, head_dtype)
        return self._apply(head, hidden, head_dtype)

    def _apply(self, head, hidden, head_dtype):
        if not self.installed:
            raise RuntimeError("Inactive INT8 head hook")
        if head is not self.head:
            raise RuntimeError("the target projection must not be used for another head")
        if hidden.ndim != 2 or not 1 <= len(hidden) <= self.graph.MAX_ROWS:
            self.graph.fallbacks += 1
            return self.fallback(head, hidden, head_dtype)
        result = self.graph(hidden)
        self.calls += 1
        self.rows += len(hidden)
        return result


class _LiveInt8:
    def __init__(self, experts, graphs, hooks, head, head_replay, head_hook, processor, exit_stack):
        self.experts, self.graphs, self.hooks = experts, graphs, hooks
        self.head, self.head_replay, self.head_hook = head, head_replay, head_hook
        self.processor, self._exit_stack = processor, exit_stack
        self.closed = False

    def stats(self):
        stats = [graph.stats() for graph in self.graphs]
        result = dict(
            calls=sum(item["calls"] for item in stats),
            verify_calls=sum(item["verify_calls"] for item in stats),
            layers=sum(1 for item in stats if item["calls"]),
            graphs=sum(item["graphs"] for item in stats),
            first_checks=sum(item["first_checks"] for item in stats),
            head_calls=self.head_replay.calls,
            head_checked=self.head_replay.checked,
            head_graphs=len(self.head_replay.graphs),
            rows=sum(item["rows"] for item in stats),
            head_rows=self.head_replay.rows,
            fallbacks=sum(item["fallbacks"] for item in stats) + self.head_replay.fallbacks,
        )
        routes = self.graphs[0].routes
        if routes is not None:
            if any(g.routes is not routes for g in self.graphs):
                raise RuntimeError("Inconsistent INT8 route ownership")
            result.update(routes.stats())
        counts = {key: int(value) for key, value in result.items()}
        if routes is not None and routes.fixed_prompt:
            if self.closed or any(
                g.closed or not h.installed or (h.calls, h.rows) != (g.calls, g.rows)
                for g, h in zip(self.graphs, self.hooks, strict=True)
            ):
                raise RuntimeError("Missing verified fixed INT8 reader")
            counts.update(self.graphs[0].prompt_stats(self.graphs))
        return counts

    def close(self):
        if self.closed:
            return
        try:
            self._exit_stack.close()
        finally:
            self.closed = True


def _model_shards(model, count, tp):
    """Validate every shard before doing any CPU copies or touching hooks."""
    from int8_experts_910a import _check_layer
    from qwen4_trace import _dispatch_owner
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

    _need_task_queue()
    blocks = getattr(getattr(model, "model", None), "layers", None)
    if blocks is None or len(blocks) != count:
        raise ValueError(f"expected {count} Qwen4 layers")
    layers = [_dispatch_owner(block.mlp) for block in blocks]
    if any(layer is None for layer in layers) or len({id(layer) for layer in layers}) != count:
        raise ValueError(f"expected {count} distinct expert dispatch owners")
    if len({id(layer.quant_method) for layer in layers}) != count:
        raise ValueError(f"expected {count} distinct expert methods")
    processor, head = getattr(model, "logits_processor", None), getattr(model, "lm_head", None)
    if processor is None or head is None:
        raise ValueError("model requires lm_head and logits_processor")
    if not hasattr(processor, "projection_hook"):
        raise ValueError("expected an Ascend logits processor with a projection hook")
    if processor.projection_hook is not None or getattr(head, "projection_hook", None) is not None:
        raise ValueError("expected a free Ascend projection hook")
    if getattr(head, "bias", None) is not None or head.tp_size != tp:
        raise ValueError(f"INT8 model-RI requires a bias-free TP{tp} vocabulary head")
    weight = head.weight.detach()
    if tuple(weight.shape) != (248320 // tp, 2048) or weight.dtype != torch.float16:
        raise ValueError(f"unexpected Qwen4 local head shard: {tuple(weight.shape)}")
    device = weight.device
    if device.type != "npu" or device.index != torch.npu.current_device():
        raise RuntimeError("select the target NPU before installing INT8 model-RI")
    import torch_npu

    if torch_npu.npu.get_soc_version() != 102:
        raise RuntimeError("INT8 model-RI requires an Ascend 910A worker")
    for layer in layers:
        _check_layer(layer, AscendUnquantizedFusedMoEMethod, tp)
        if layer.w13_weight.device != device or layer.w2_weight.device != device:
            raise ValueError(f"expected TP{tp} routed expert weights on the target device")
    return layers, processor, head, weight


def _install_shards(
    stack,
    shards,
    expert_library,
    head_library,
    verify,
    *,
    device_routes,
    fixed_prompt,
    vote=None,
    head_call=_HeadCall,
):
    from int8_experts_910a import Int8Experts
    from int8_head_910a import Int8Head
    from vllm_ascend.ops.fused_moe.routed_experts import FusedExpertsResult

    layers, processor, head, weight = shards
    device = weight.device
    reader = ExpertReplay
    reader_args = {}
    if fixed_prompt:
        if verify is not True or device_routes is not True or not callable(vote):
            raise ValueError("Fixed INT8 prompts require verified device routes")
        if __package__:
            from .ri_int8_prompt_910a import FixedPromptExpert
        else:
            from ri_int8_prompt_910a import FixedPromptExpert
        reader = FixedPromptExpert
        reader_args.update(vote=vote, tp=head.tp_size)
    inner = ExitStack()
    try:
        head_op = Int8Head(weight.cpu(), head_library, device)
        head_replay = HeadReplay(head_op, verify)
        inner.callback(head_replay.close)
        routes = DeviceRoutes(head_op.device, fixed_prompt=fixed_prompt) if device_routes else None
        if routes is not None:
            # Unwind expert readers before releasing their shared operands.
            inner.callback(routes.close)
        experts, graphs = [], []
        for index, layer in enumerate(layers):
            op = Int8Experts(
                layer.w13_weight.detach().cpu(), layer.w2_weight.detach().cpu(), expert_library, device
            )
            experts.append(op)
            if fixed_prompt:
                reader_args["site"] = index if len(layers) == 40 else 40
            graph = reader(op, verify, routes=routes, **reader_args)
            inner.callback(graph.close)
            graphs.append(graph)
        original_hook = processor.projection_hook
        head_hook = head_call(head, head_replay, _HeadProjection(head, head_op))
        hooks = []

        def restore():
            for hook in hooks:
                method = hook.layer.quant_method
                if method.__dict__.get("apply") is hook:
                    delattr(method, "apply")
                hook.installed = False
            if processor.projection_hook is head_hook:
                processor.projection_hook = original_hook
            head_hook.installed = False

        inner.callback(restore)
        processor.projection_hook = head_hook
        for layer, graph in zip(layers, graphs, strict=True):
            hook = _RoutedCall(layer, graph, FusedExpertsResult)
            hooks.append(hook)
            layer.quant_method.apply = hook
        live = _LiveInt8(experts, graphs, hooks, head, head_replay, head_hook, processor, inner)
        stack.callback(live.close)
        return live
    except BaseException:
        inner.close()
        raise


def _attach_model(
    stack, model, expert_library, head_library, verify, count, device_routes=False, fixed_prompt=False
):
    """Attach only to this model's processor and distinct local TP8 experts."""
    _need_task_queue()
    vote = None
    if fixed_prompt:
        if verify is not True or device_routes is not True:
            raise ValueError("Fixed INT8 prompts require verified device routes")
        if __package__:
            from .ri_int8_prompt_910a import worker_vote
        else:
            from ri_int8_prompt_910a import worker_vote
        vote = worker_vote()
    return _install_shards(
        stack,
        _model_shards(model, count, 8),
        expert_library,
        head_library,
        verify,
        device_routes=device_routes,
        fixed_prompt=fixed_prompt,
        vote=vote,
    )


def attach(stack, runner, expert_library, head_library, verify, *, device_routes=False, fixed_prompt=False):
    """Install W8A8 experts and vocabulary graphs on a TP8 AR target only."""
    _need_task_queue()
    if getattr(runner, "speculator", None) is not None:
        raise ValueError("Use the paired INT8 path for speculative workers")
    return _attach_model(
        stack, runner.get_model(), expert_library, head_library, verify, 40, device_routes, fixed_prompt
    )


class _Speculative:
    def __init__(self, target, draft):
        self.target, self.draft = target, draft

    def stats(self):
        stats = self.target.stats()
        stats.update({f"draft_{k}": v for k, v in self.draft.stats().items()})
        return stats


def attach_mtp(stack, runner, expert_library, head_library, verify, *, device_routes=False, fixed_prompt=False):
    """TP8 Qwen4 k=1: share upstream parameters, never mutable replay buffers.

    Keep vLLM's sampling, draft execution, verification and all-gathers intact.
    Install on the two logits processors rather than their common LM head.
    """
    _need_task_queue()
    target = runner.get_model()
    spec = getattr(runner, "speculator", None)
    draft = getattr(spec, "model", None)
    if (
        draft is None
        or getattr(spec, "num_speculative_steps", None) != 1
        or getattr(spec, "use_local_argmax_reduction", True)
        or getattr(draft, "lm_head", None) is not target.lm_head
        or getattr(draft, "logits_processor", None) is target.logits_processor
    ):
        raise ValueError("Expected a k=1 draft with a shared vocabulary and separate logits processors")
    with ExitStack() as both:
        live = _attach_model(both, target, expert_library, head_library, verify, 40, device_routes, fixed_prompt)
        proposal = _attach_model(both, draft, expert_library, head_library, verify, 1, device_routes, fixed_prompt)
        stack.enter_context(both.pop_all())
        return _Speculative(live, proposal)
