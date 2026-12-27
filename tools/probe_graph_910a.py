# SPDX-License-Identifier: Apache-2.0
"""Explicit graph controls for one local shard. Never capture vLLM or its cache."""

import argparse
import ctypes as ct
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch


class _Acl:
    """Use the selected CANN environment, not a hardcoded legacy library path."""

    def __init__(self):
        self.lib = ct.CDLL("libascendcl.so")
        ptr, flag = ct.c_void_p, ct.c_uint32
        out = ct.POINTER(ptr)
        for name, types in {
            "aclrtCreateStreamWithConfig": [out, flag, flag],
            "aclrtDestroyStream": [ptr],
            "aclmdlRIBuildBegin": [out, flag],
            "aclmdlRIBindStream": [ptr, ptr, flag],
            "aclmdlRIEndTask": [ptr, ptr],
            "aclmdlRIBuildEnd": [ptr, ptr],
            "aclmdlRIExecuteAsync": [ptr, ptr],
            "aclmdlRIDestroy": [ptr],
        }.items():
            fn = getattr(self.lib, name)
            fn.argtypes = types
            fn.restype = ct.c_int

    def __call__(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed: {rc}")


@contextmanager
def model_ri(acl, record, execution, *, sync_each=True):
    """Build a single-stream model. Async callers must fence operand reuse."""
    persistent, model = ct.c_void_p(), ct.c_void_p()
    with ExitStack() as stack:
        acl("aclrtCreateStreamWithConfig", ct.byref(persistent), 0, 4)  # ACL_STREAM_PERSISTENT
        stack.callback(acl, "aclrtDestroyStream", persistent)
        acl("aclmdlRIBuildBegin", ct.byref(model), 0)
        stack.callback(acl, "aclmdlRIDestroy", model)
        acl("aclmdlRIBindStream", model, persistent, 0)  # HEAD
        record(persistent.value)
        acl("aclmdlRIEndTask", model, persistent)
        acl("aclmdlRIBuildEnd", model, None)

        def replay():
            acl("aclmdlRIExecuteAsync", model, execution.npu_stream)
            if sync_each:
                execution.synchronize()

        try:
            yield replay
        finally:
            if not sync_each:
                execution.synchronize()  # never destroy a model with executions outstanding


def verify_replay(x, y, out, replay, sync):
    """Poison the destination before every run, including the repeated input."""
    host = torch.arange(x.numel(), device="cpu").reshape(x.shape) % 17
    for a, b in [(1, 2), (-3, 4), (5, -7), (1, 2)]:
        left = (a * host).to(x.dtype)
        right = (b * (host + 1)).to(y.dtype)
        x.copy_(left)
        y.copy_(right)
        out.fill_(-1024)
        sync()
        replay()
        sync()
        torch.testing.assert_close(out.cpu(), left + right, rtol=0, atol=0)


def _setup_experts_lib(lib):
    signatures = {
        "moe_record_bytes": ([], ct.c_size_t),
        "moe_record": (
            [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_uint32,
                ct.c_uint32,
                ct.POINTER(ct.c_void_p),
                ct.c_size_t,
                ct.c_void_p,
            ],
            ct.c_int,
        ),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, name)
        function.argtypes = argtypes
        function.restype = restype


def _record_experts(lib, commands, n, width, tensors, stream):
    """Record one fixed-width INT8 expert graph from static operand addresses."""
    pointers = (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
    rc = lib.moe_record(commands, ct.sizeof(commands), n, width, pointers, len(tensors), stream)
    if rc:
        raise RuntimeError(f"moe_record failed: {rc}")
    return pointers


def _cases(n):
    generator = torch.Generator(device="cpu").manual_seed(910)
    x = torch.randn((n, 2048), generator=generator, device="cpu").half()
    ids = torch.arange(n * 8, device="cpu", dtype=torch.int32).reshape(n, 8)
    weights = torch.randn((n, 8), generator=generator, device="cpu").softmax(-1).half()
    return [
        (x, ids, weights),
        (x, 255 - ids, weights),
        (x, 255 - ids, weights.flip(-1)),
        (-x, 255 - ids, weights.flip(-1)),
        (x, ids, weights),
    ]


def verify_experts(op, n):
    """Keep commands and data alive; make all eager oracles before recording."""
    from int8_experts_910a import _check_routes

    cases = _cases(n)
    refs = []
    for left, indices, routing in cases:
        _check_routes(left, routing, indices, left.device)
        refs.append(op(left.to(op.device), routing.to(op.device), indices.to(op.device)).cpu())
    if any(torch.equal(a, b) for a, b in zip(refs, refs[1:])) or not torch.equal(refs[0], refs[-1]):
        raise ValueError("eager controls must change on each update and repeat exactly")
    lib = op.lib
    _setup_experts_lib(lib)
    commands = ct.create_string_buffer(lib.moe_record_bytes())
    x, ids, weights = [t.to(op.device) for t in cases[0]]
    out = torch.empty_like(x)
    scratch = op.xz, op.sx, op.act, op.az, op.sa
    buffers = x, ids, weights, *op.packed, *scratch, out, *op.params[n]
    op.stream.synchronize()

    def record(stream):
        _record_experts(lib, commands, n, op.width, buffers, stream)

    with model_ri(_Acl(), record, op.stream) as replay:
        for case, ref in zip(cases, refs, strict=True):
            for dst, src in zip((x, ids, weights), case, strict=True):
                dst.copy_(src)
            for t in scratch:
                t.zero_()
            out.fill_(-1024)
            op.stream.synchronize()
            replay()
            torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)
    print(f"GRAPH_OK mode=ri-moe rows={n} width={op.width} exact_replays={len(cases)}", flush=True)


def _bitwise_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left = left.detach().cpu().contiguous()
    right = right.detach().cpu().contiguous()
    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))


class _ExpertGraph:
    """Own one recorded graph and every static operand until it is closed."""

    __slots__ = (
        "n",
        "x",
        "ids",
        "weights",
        "out",
        "tensors",
        "scratch",
        "packed",
        "params",
        "commands",
        "pointers",
        "context",
        "replay",
    )

    def __init__(self, n, x, ids, weights, out, tensors, scratch, packed, params, commands):
        self.n = n
        self.x = x
        self.ids = ids
        self.weights = weights
        self.out = out
        self.tensors = tensors
        self.scratch = scratch
        self.packed = packed
        self.params = params
        self.commands = commands
        self.pointers = None
        self.context = None
        self.replay = None

    def release(self):
        self.x = self.ids = self.weights = self.out = None
        self.tensors = self.scratch = self.packed = self.params = None
        self.commands = self.pointers = None
        self.context = self.replay = None


class VerifiedExpertReplay:
    """Run the eager INT8 routed-expert op and an exact explicit model-RI replay.

    The original ``Int8Experts`` instance runs first on every call and remains
    the owner of its stream, packed weights, scratch and ``params``. Graphs are
    built lazily for each row count 1..16 on that same stream. Recording only
    covers the local expert kernel operands, never KV caches or TP collectives.
    Only the eager op may initialize ``params[n]`` and validate routing/streams.
    """

    MAX_ROWS = 16

    def __init__(self, op):
        self._require_eager_task_queue()
        required = ("device", "width", "packed", "xz", "sx", "act", "az", "sa", "params", "stream", "lib")
        missing = [name for name in required if not hasattr(op, name)]
        if not callable(op) or missing:
            detail = ", ".join(missing) if missing else "not callable"
            raise TypeError(f"expected an installed Int8Experts: {detail}")
        self.op = op
        self._graphs = {}
        self._last_ids = {}
        self._rows = 0
        self._replays = 0
        self._route_changes = 0
        self._by_rows = {}
        self._closed = False

    @staticmethod
    def _require_eager_task_queue():
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("set TASK_QUEUE_ENABLE=0 before using expert model-RI graphs")

    def _initialize_graph(self, n):
        op = self.op
        if n not in op.params:
            raise RuntimeError(f"eager expert call did not initialize params[{n}]")
        _setup_experts_lib(op.lib)
        commands = ct.create_string_buffer(op.lib.moe_record_bytes())
        # The persistent stream must never see uninitialized routing indexes,
        # even if a runtime executes part of the record pass immediately.
        x = torch.zeros((n, 2048), device=op.device, dtype=torch.float16)
        ids = torch.zeros((n, 8), device=op.device, dtype=torch.int32)
        weights = torch.zeros((n, 8), device=op.device, dtype=torch.float16)
        out = torch.empty_like(x)
        packed = tuple(op.packed)
        scratch = (op.xz, op.sx, op.act, op.az, op.sa)
        params = tuple(op.params[n])
        tensors = (x, ids, weights, *packed, *scratch, out, *params)
        graph = _ExpertGraph(n, x, ids, weights, out, tensors, scratch, packed, params, commands)

        def record(stream):
            graph.pointers = _record_experts(op.lib, commands, n, op.width, tensors, stream)

        op.stream.synchronize()
        context = model_ri(_Acl(), record, op.stream)
        try:
            graph.replay = context.__enter__()
        except BaseException:
            graph.release()
            raise
        graph.context = context
        return graph

    def _close_graph(self, graph):
        context = graph.context
        graph.context = None
        try:
            if context is not None:
                context.__exit__(None, None, None)
        finally:
            graph.release()

    def __call__(self, x, topk_weights, topk_ids):
        if self._closed:
            raise RuntimeError("VerifiedExpertReplay is closed")
        self._require_eager_task_queue()
        op = self.op
        reference = op(x, topk_weights, topk_ids)
        n = len(x)
        if not 1 <= n <= self.MAX_ROWS:
            raise ValueError(f"VerifiedExpertReplay supports 1..{self.MAX_ROWS} rows, got {n}")
        graph = self._graphs.get(n)
        built = graph is None
        if built:
            graph = self._initialize_graph(n)
        try:
            graph.x.copy_(x)
            graph.ids.copy_(topk_ids.int())
            graph.weights.copy_(topk_weights.half())
            for tensor in graph.scratch:
                tensor.zero_()
            graph.out.fill_(-1024)
            op.stream.synchronize()
            graph.replay()
            if not _bitwise_equal(graph.out, reference):
                raise AssertionError(f"expert graph rows={n} differs from the eager INT8 reference")
        except BaseException:
            if self._graphs.get(n) is graph:
                del self._graphs[n]
            self._close_graph(graph)
            raise
        if built:
            self._graphs[n] = graph
        self._rows += n
        self._replays += 1
        self._by_rows[n] = self._by_rows.get(n, 0) + 1
        host_ids = topk_ids.detach().to(torch.int32).cpu().clone()
        previous = self._last_ids.get(n)
        if previous is not None and not torch.equal(previous, host_ids):
            self._route_changes += 1
        self._last_ids[n] = host_ids
        return graph.out.clone()

    def stats(self):
        return {
            "rows": self._rows,
            "replays": self._replays,
            "graphs": len(self._graphs),
            "route_changes": self._route_changes,
            "by_rows": {str(n): count for n, count in sorted(self._by_rows.items())},
        }

    def close(self):
        if self._closed:
            return
        if self._graphs:
            self.op.stream.synchronize()
        self._closed = True
        graphs, self._graphs = self._graphs, {}
        self._last_ids.clear()
        error = None
        for graph in graphs.values():
            try:
                self._close_graph(graph)
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def __enter__(self):
        if self._closed:
            raise RuntimeError("VerifiedExpertReplay is closed")
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "ri", "ri-moe"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--library", type=Path, help="Trusted local lib910a_moe.so with moe_record")
    args = parser.parse_args()
    if args.mode == "ri-moe" and not (args.library and args.model):
        parser.error("ri-moe requires --model and --library")
    if args.mode != "native" and os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 before starting the explicit model-RI process")
    from check_environment import check

    check(device=True)
    import torch_npu

    if torch_npu.npu.get_soc_version() != 102 or torch.npu.device_count() != 1:
        parser.error("select one allocated 910A with ASCEND_RT_VISIBLE_DEVICES")
    torch.npu.set_device(0)
    if args.mode == "ri-moe":
        from probe_int8_moe import Int8Experts, load_shard

        w13, w2 = load_shard(args.model, 0, 8, 0)
        op = Int8Experts(w13, w2, args.library, "npu:0")
        for n in (1, 2):
            verify_experts(op, n)
        return
    execution = torch.npu.current_stream()
    x, y, out = [torch.ones((1, 2048), dtype=torch.float16, device="npu:0") for _ in range(3)]

    def add():
        torch.add(x, y, out=out)

    add()
    execution.synchronize()
    if args.mode == "native":
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            add()
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            add()
        verify_replay(x, y, out, graph.replay, torch.npu.synchronize)
    else:

        def record(handle):
            with torch.npu.stream(torch.npu.ExternalStream(handle)):
                add()

        with model_ri(_Acl(), record, execution) as replay:
            verify_replay(x, y, out, replay, execution.synchronize)
    print(f"GRAPH_OK mode={args.mode} op=add rows=1 width=2048 exact_replays=4", flush=True)


if __name__ == "__main__":
    main()
