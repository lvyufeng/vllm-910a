# SPDX-License-Identifier: Apache-2.0
"""Explicit model-RI graphs for the FP16 routed experts on 910A.

Two kernels are launched per target layer (gate/up + SiLU, then weighted down).
Each graph owns persistent native command blocks and static tensor workspace;
it strongly references, never copies, the live model expert weights and checks
their data_ptr before every replay.  Only ``T in {1, 2}`` and ``K=8`` are
recorded.  The first call for each ``(layer, T)`` is checked bitwise against
``self.eager`` (the fused eager FP16 kernel) on the same input; ``verify=True``
checks every call.  Other shapes, dtypes, devices, capture contexts or a
non-zero torch task queue return ``None`` for the plain FP16 fallback.
"""

from __future__ import annotations

import ctypes as ct
import os
import threading
from pathlib import Path

import torch

_EXPERTS = 256
_HIDDEN = 2048
_TOP_K = 8
_ROWS = (1, 2)

_LOCK = threading.Lock()
_EXECUTOR: "ExpertGraphReplay | None" = None
_ACTIVE = False


def _setup_library(lib):
    """Bind graph ABI symbols; the eager fused_moe_run ABI is untouched."""
    signatures = {
        "fused_moe_record_bytes": ([], ct.c_size_t),
        "fused_moe_record": (
            [
                ct.c_void_p,
                ct.c_size_t,
                ct.c_uint32,
                ct.c_uint32,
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
        function = getattr(lib, name, None)
        if function is None:
            raise AttributeError(f"library lacks the graph ABI symbol {name}")
        if hasattr(function, "argtypes"):
            function.argtypes = argtypes
            function.restype = restype


def _raw_library(library):
    raw = getattr(library, "_lib", library)
    _setup_library(raw)
    return raw


def _record_into_commands(lib, commands, rows, intermediate, hidden, experts, buffers, stream):
    pointers = (ct.c_void_p * len(buffers))(*(t.data_ptr() for t in buffers))
    rc = lib.fused_moe_record(
        ct.cast(commands, ct.c_void_p),
        ct.sizeof(commands),
        rows,
        intermediate,
        hidden,
        experts,
        pointers,
        len(buffers),
        ct.c_void_p(stream),
    )
    if rc:
        raise RuntimeError(f"fused_moe_record failed: {rc}")
    return pointers


def _bitwise_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    left = left.detach().cpu().contiguous()
    right = right.detach().cpu().contiguous()
    return torch.equal(left.view(torch.uint8), right.view(torch.uint8))


class _GraphContext:
    """One model_ri context, closed explicitly when its graph is dropped."""

    def __init__(self, context):
        self._context = context
        self.closed = False

    def __enter__(self):
        return self._context.__enter__()

    def __exit__(self, *exc_info):
        self.closed = True
        return self._context.__exit__(*exc_info)


class _Graph:
    """Own one recorded model and every static operand until it is closed."""

    __slots__ = (
        "layer",
        "rows",
        "top_k",
        "intermediate",
        "hidden",
        "x",
        "ids",
        "weights",
        "act",
        "out",
        "params_gu",
        "params_dn",
        "w13",
        "w2",
        "w13_ptr",
        "w2_ptr",
        "commands",
        "pointers",
        "context",
        "replay",
        "stream",
    )

    def __init__(self, layer, rows, top_k, intermediate, hidden, x, ids, weights, w13, w2, commands):
        self.layer = layer
        self.rows = rows
        self.top_k = top_k
        self.intermediate = intermediate
        self.hidden = hidden
        # Static input/workspace tensors are created once per graph.  The
        # weights are live model parameters, strongly referenced but never
        # copied (a TP4/TP8 copy would double resident expert memory).
        self.x = torch.empty_like(x)
        self.ids = torch.empty_like(ids)
        self.weights = torch.empty_like(weights)
        self.act = torch.empty((rows * top_k, intermediate), dtype=torch.float16, device=x.device)
        self.out = torch.empty((rows, hidden), dtype=torch.float16, device=x.device)
        self.params_gu = torch.tensor([rows, top_k, intermediate, hidden, 16], dtype=torch.int32, device=x.device)
        self.params_dn = torch.tensor([rows, top_k, intermediate, hidden, 128], dtype=torch.int32, device=x.device)
        self.w13 = w13
        self.w2 = w2
        self.w13_ptr = int(w13.data_ptr())
        self.w2_ptr = int(w2.data_ptr())
        self.commands = commands
        self.pointers = None
        self.context = None
        self.replay = None
        self.stream = None

    def buffers(self):
        return (
            self.x,
            self.ids,
            self.weights,
            self.w13,
            self.w2,
            self.act,
            self.out,
            self.params_gu,
            self.params_dn,
        )

    def release(self):
        self.x = self.ids = self.weights = self.act = self.out = None
        self.params_gu = self.params_dn = None
        self.w13 = self.w2 = None
        self.commands = self.pointers = None
        self.context = None
        self.replay = None
        self.stream = None
        self.layer = None


class ExpertGraphReplay:
    """Routed-expert executor using explicit model-RI graphs for T=1,2."""

    def __init__(self, library, verify=False, reference=None, path=None, *, record=None, eager_fused=None):
        self.library = library
        self.verify = bool(verify)
        self.reference = reference
        self.path = None if path is None else str(path)
        self._record = record if record is not None else self._default_record
        if eager_fused is None:
            from vllm_ascend.ops.fused_moe import fused_fp16_910a as eager_fused
        self._fused_module = eager_fused
        self.eager = eager_fused.RoutedExpertsFP16(library, verify=False, reference=reference, path=path)
        self._graphs = {}
        self._contexts = []
        self._layers = set()
        self._closed = False
        self._stats = {
            "calls": 0,
            "attempts": 0,
            "fallback": 0,
            "fallback_reasons": {},
            "errors": 0,
            "verify_calls": 0,
            "verify_mismatches": 0,
            "verify_max_abs": 0.0,
            "graphs": 0,
            "recorded": 0,
            "first_checks": 0,
            "layers": 0,
        }
        _raw_library(library)

    def _default_record(self, region, execution):
        if __package__:
            from .probe_graph_910a import _Acl, model_ri
        else:
            from probe_graph_910a import _Acl, model_ri

        return model_ri(_Acl(), region["record"], execution, sync_each=False)

    def _fallback(self, reason):
        self._stats["fallback"] += 1
        reasons = self._stats["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1

    @staticmethod
    def _stream_id(stream):
        return int(getattr(stream, "npu_stream", stream))

    def _build(self, layer, x, topk_ids, topk_weights, w13, w2, rows, top_k, intermediate, hidden):
        raw = _raw_library(self.library)
        commands = ct.create_string_buffer(int(raw.fused_moe_record_bytes()))
        ids = topk_ids.reshape(-1).to(dtype=torch.int32).contiguous()
        if ids.data_ptr() % 32:
            ids = ids.clone()
        weights = self._fused_module._pad_weights(topk_weights)
        static_x = x.contiguous()
        if static_x.data_ptr() % 32:
            static_x = static_x.clone()
        graph = _Graph(layer, rows, top_k, intermediate, hidden, static_x, ids, weights, w13, w2, commands)
        graph.x.copy_(static_x)
        graph.ids.copy_(ids)
        graph.weights.copy_(weights)
        execution = self._current_stream(x.device)
        graph.stream = execution
        execution.synchronize()
        region = {"record": None, "graph": graph}

        def record(stream):
            graph.pointers = _record_into_commands(
                raw, graph.commands, rows, intermediate, hidden, _EXPERTS, graph.buffers(), stream
            )

        region["record"] = record
        context = _GraphContext(self._record(region, execution))
        try:
            replay = context.__enter__()
        except BaseException:
            graph.release()
            raise
        graph.context = context
        graph.replay = replay
        self._contexts.append(context)
        self._stats["recorded"] += 1
        return graph

    def _stage(self, graph, x, topk_ids, topk_weights):
        ids = topk_ids.reshape(-1).to(dtype=torch.int32).contiguous()
        if ids.data_ptr() % 32:
            ids = ids.clone()
        graph.x.copy_(x)
        graph.ids.copy_(ids)
        graph.weights.copy_(self._fused_module._pad_weights(topk_weights))

    def _current_stream(self, device):
        return torch.npu.current_stream(device)

    def _close_graph(self, graph):
        context = graph.context
        if context is not None and not context.closed:
            try:
                context.__exit__(None, None, None)
            finally:
                if context in self._contexts:
                    self._contexts.remove(context)
        graph.release()

    def __call__(self, layer, x, topk_weights, topk_ids):
        if self._closed:
            raise RuntimeError("ExpertGraphReplay is closed")
        self._stats["attempts"] += 1
        reason, info = self._fused_module._inspect(layer, x, topk_weights, topk_ids)
        if reason is not None:
            self._fallback(reason)
            return None
        w13, w2, rows, top_k, intermediate, hidden = info
        if rows not in _ROWS or top_k != _TOP_K or hidden != _HIDDEN or intermediate not in (64, 128):
            self._fallback("shape")
            return None
        try:
            self._fused_module._validate_routes(topk_ids)
        except Exception:
            self._stats["errors"] += 1
            raise
        reason = self.eager._device_reason(layer, x, topk_weights, topk_ids, w13, w2)
        if reason is not None:
            self._fallback(reason)
            return None
        if os.environ.get("TASK_QUEUE_ENABLE") != "0":
            self._fallback("task_queue")
            return None
        try:
            import torch_npu  # noqa: F401
        except Exception:
            self._fallback("torch_npu")
            return None
        key = (id(layer), rows)
        graph = self._graphs.get(key)
        built = graph is None
        try:
            if built:
                # Same-input fused eager reference, built before recording so
                # its scratch/params are initialized on this worker's path.
                eager_reference = self.eager(layer, x, topk_weights, topk_ids)
                if eager_reference is None:
                    self._fallback("eager_unavailable")
                    return None
                eager_reference = torch.empty_like(eager_reference).copy_(eager_reference)
                graph = self._build(layer, x, topk_ids, topk_weights, w13, w2, rows, top_k, intermediate, hidden)
            else:
                if graph.w13 is not w13 or graph.w2 is not w2:
                    raise RuntimeError("expert weights changed identity after graph recording")
                if int(w13.data_ptr()) != graph.w13_ptr or int(w2.data_ptr()) != graph.w2_ptr:
                    raise RuntimeError("expert weights changed address after graph recording")
                current_stream = self._current_stream(x.device)
                if self._stream_id(graph.stream) != self._stream_id(current_stream):
                    raise RuntimeError("expert model-RI graph must be replayed on its recorded stream")
                self._stage(graph, x, topk_ids, topk_weights)
            if built or self.verify:
                graph.out.fill_(float("nan"))
            graph.replay()
            if built or self.verify:
                expected = eager_reference if built else self.eager(layer, x, topk_weights, topk_ids)
                if (
                    expected is None
                    or not torch.isfinite(expected.cpu()).all()
                    or not _bitwise_equal(graph.out, expected)
                ):
                    self._stats["verify_mismatches"] += 1
                    raise RuntimeError("FP16 routed-expert graph differs bitwise from the eager FP16 kernel")
                if built:
                    self._stats["first_checks"] += 1
            if self.verify:
                self._stats["verify_calls"] += 1
            if built:
                self._graphs[key] = graph
                self._layers.add(id(layer))
                self._stats["graphs"] = len(self._graphs)
                self._stats["layers"] = len(self._layers)
            self._stats["calls"] += 1
            return graph.out.clone()
        except Exception:
            self._stats["errors"] += 1
            if built and graph is not None:
                try:
                    self._close_graph(graph)
                except Exception:
                    pass
                graph = None
            raise
        finally:
            if built:
                self._stats["graphs"] = len(self._graphs)

    def close(self):
        if self._closed:
            return
        self._closed = True
        error = None
        for context in list(self._contexts):
            try:
                if not context.closed:
                    context.__exit__(None, None, None)
            except Exception as exc:
                if error is None:
                    error = exc
        self._contexts.clear()
        for graph in self._graphs.values():
            graph.release()
        self._graphs.clear()
        self._stats["graphs"] = 0
        if error is not None:
            raise error

    def stats(self):
        result = dict(self._stats)
        result["fallback_reasons"] = dict(self._stats["fallback_reasons"])
        result["path"] = self.path
        result["verify"] = self.verify
        result["installed"] = bool(_ACTIVE and _EXECUTOR is self)
        return result


def install(path, verify=False):
    """Load a trusted lib910a_fused_moe.so and register the RI expert executor."""
    global _EXECUTOR, _ACTIVE
    resolved = Path(path).expanduser().resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    with _LOCK:
        if (
            _ACTIVE
            and _EXECUTOR is not None
            and _EXECUTOR.path == str(resolved)
            and _EXECUTOR.verify == bool(verify)
        ):
            return _EXECUTOR
        if _EXECUTOR is not None:
            _EXECUTOR.close()
        from vllm_ascend.ops.fused_moe import fused_fp16_910a as fused
        from vllm_ascend.ops.fused_moe import moe_910a

        library = fused._load_library(resolved)
        _raw_library(library)
        executor = ExpertGraphReplay(
            library,
            verify=verify,
            reference=moe_910a._apply_unquantized_moe_fp16,
            path=str(resolved),
            eager_fused=fused,
        )
        moe_910a.set_fused_executor(executor)
        _EXECUTOR = executor
        _ACTIVE = True
        return executor


def uninstall():
    """Restore the plain FP16 path and close all recorded graphs."""
    global _ACTIVE
    with _LOCK:
        executor = _EXECUTOR
        _ACTIVE = False
        try:
            if executor is not None:
                executor.close()
        finally:
            if executor is not None:
                from vllm_ascend.ops.fused_moe import moe_910a

                if getattr(moe_910a, "_fused_executor", None) is executor:
                    moe_910a.set_fused_executor(None)


def stats():
    """Return a copy of the installed executor's counters."""
    executor = _EXECUTOR
    if executor is None:
        return {
            "installed": False,
            "path": None,
            "verify": False,
            "calls": 0,
            "attempts": 0,
            "fallback": 0,
            "fallback_reasons": {},
            "errors": 0,
            "verify_calls": 0,
            "verify_mismatches": 0,
            "verify_max_abs": 0.0,
            "graphs": 0,
            "recorded": 0,
            "first_checks": 0,
            "layers": 0,
        }
    result = executor.stats()
    result["installed"] = bool(_ACTIVE)
    return result
