# SPDX-License-Identifier: Apache-2.0
"""Stream-local model-RI replay of both kernels in the INT8 vocabulary head."""

import ctypes as ct
import os
from contextlib import ExitStack, contextmanager

import torch

if __package__:
    from .probe_graph_910a import _Acl, _bitwise_equal, model_ri
else:
    from probe_graph_910a import _Acl, _bitwise_equal, model_ri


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

    # Keep commands, pointer table, and every tensor live until RI destruction.
    graph.op.stream.synchronize()
    with model_ri(_Acl(), record, graph.op.stream, sync_each=False) as execute:
        yield execute


class _HeadGraph:
    def __init__(self, op, x):
        self.op = op
        self.x = x.contiguous().clone()
        self.out = torch.empty((len(x), op.vocab), device=x.device, dtype=torch.float32)
        self.tensors = self.buffers()
        self.addresses = tuple(t.data_ptr() for t in self.tensors)

    def buffers(self):
        op = self.op
        return self.x, op.az, op.sx, op.weight, op.scales, self.out, *op.params[len(self.x)]

    def check_storage(self):
        for saved, address, current in zip(self.tensors, self.addresses, self.buffers(), strict=True):
            if saved is not current or address != current.data_ptr():
                raise RuntimeError("INT8 head storage changed after graph recording")


class HeadReplay:
    """One graph per row count. First replay and optional later checks use eager INT8."""

    def __init__(self, op, verify=False, *, record=_record_head):
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            raise RuntimeError("INT8 head graph requires TASK_QUEUE_ENABLE=0")
        self.op = op
        self.stream = op.stream
        self.verify = verify
        self.record = record
        self.stack = ExitStack()
        self.graphs = {}
        self.calls = self.rows = self.checked = 0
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
            or not 1 <= len(x) <= 16
        ):
            raise ValueError("Expected 1..16 FP16 rows on the INT8 head device")
        if (
            op.stream is not self.stream
            or torch.npu.current_device() != op.device.index
            or torch.npu.current_stream(op.device).npu_stream != self.stream.npu_stream
        ):
            raise RuntimeError("INT8 head replay device or execution stream changed")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Cannot nest INT8 head replay in a stream capture")
        n = len(x)
        first = n not in self.graphs
        try:
            if not first:
                graph, replay = self.graphs[n]
                graph.check_storage()
            if first or self.verify:
                reference = op(x)  # also initializes row-specific native parameters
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
