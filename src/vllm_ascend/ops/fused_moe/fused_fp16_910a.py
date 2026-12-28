"""
Opt-in FP16 routed-expert executor for Ascend 910A (vLLM 0.36 overlay).

The two AscendC kernels and their FP16 rounding order come from the old
``910a-qwen`` repository (``patches/qwen4_ascend/fused/moe_gate_up_kernel.cpp``,
``moe_down_kernel.cpp`` and the launch/caching logic of ``graph_decode_spec.py``).
This module only replaces the local routed-expert contribution of
``moe_910a.apply_unquantized_moe_910a``: the upstream router, shared expert,
weight loading and tensor-parallel reduction stay untouched.

Importing this module is side-effect free (it neither loads a shared library nor
imports ``moe_910a``).  The worker must call :func:`install` explicitly, for
example from ``engine.collective_rpc``.  Shapes, dtypes or device states outside
the kernel contract fall back to the original FP16 PyTorch path and are counted.
"""

from __future__ import annotations

import ctypes as ct
import threading
from pathlib import Path

import torch

_EXPERTS = 256
_HIDDEN = 2048
_INTERMEDIATE = (64, 128)
_MAX_TOPK_SLOTS = 128
_VERIFY_RTOL = 2e-3
_VERIFY_ATOL = 2e-3

_LOCK = threading.Lock()
_EXECUTOR: "RoutedExpertsFP16 | None" = None
_ACTIVE = False


class _Library:
    """Thin ctypes handle around ``lib910a_fused_moe.so``."""

    def __init__(self, path):
        lib = ct.CDLL(str(path))
        lib.fused_moe_init.argtypes = []
        lib.fused_moe_init.restype = ct.c_int
        lib.fused_moe_run.argtypes = [ct.c_uint32] * 5 + [ct.c_void_p] * 10
        lib.fused_moe_run.restype = ct.c_int
        rc = lib.fused_moe_init()
        if rc:
            raise RuntimeError(f"FP16 routed-expert kernel registration failed: {rc}")
        self._lib = lib

    def run(self, rows, topk, intermediate, hidden, experts, *ptrs):
        if len(ptrs) != 10:
            raise ValueError("expected ten kernel buffer/stream pointers")
        rc = self._lib.fused_moe_run(rows, topk, intermediate, hidden, experts, *ptrs)
        if rc:
            raise RuntimeError(f"FP16 routed-expert launch failed: {rc}")


def _load_library(path):
    return _Library(path)


def _inspect(layer, x, topk_weights, topk_ids):
    """Return ``(reason, info)`` without touching device state."""
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if not (torch.is_tensor(x) and torch.is_tensor(topk_weights) and torch.is_tensor(topk_ids)):
        return "input", None
    if x.ndim != 2 or x.dtype != torch.float16:
        return "input", None
    if not (torch.is_tensor(w13) and torch.is_tensor(w2)):
        return "weight", None
    if w13.dtype != torch.float16 or w2.dtype != torch.float16:
        return "weight_dtype", None
    if w13.ndim != 3 or w2.ndim != 3:
        return "weight_shape", None
    experts, two_i, hidden = w13.shape
    if experts != _EXPERTS or hidden != _HIDDEN or two_i % 2:
        return "weight_shape", None
    intermediate = two_i // 2
    if intermediate not in _INTERMEDIATE or tuple(w2.shape) != (_EXPERTS, _HIDDEN, intermediate):
        return "weight_shape", None
    config = getattr(layer, "moe_config", None)
    if getattr(config, "has_bias", False) or getattr(layer, "has_bias", False):
        return "bias", None
    if getattr(layer, "apply_router_weight_on_input", False):
        return "router", None
    router = getattr(layer, "router", None)
    if router is not None and getattr(router, "eplb_state", None) is not None:
        return "eplb", None
    if getattr(layer, "_ascend_moe_lora_context", None) is not None:
        return "lora", None
    if getattr(layer, "mix_placement", False) or getattr(layer, "use_ep", False):
        return "placement", None
    if getattr(layer, "swigluoai_uninterleave", False):
        return "activation", None
    activation = getattr(layer, "activation", "silu")
    if getattr(activation, "value", activation) != "silu":
        return "activation", None
    if topk_ids.ndim != 2 or topk_ids.shape[0] != x.shape[0]:
        return "routes", None
    top_k = topk_ids.shape[1]
    if top_k <= 0 or tuple(topk_weights.shape) != tuple(topk_ids.shape):
        return "routes", None
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return "routes_dtype", None
    if topk_weights.dtype not in (torch.float16, torch.float32):
        return "routes_dtype", None
    if x.shape[0] == 0:
        return "empty", None
    if x.shape[0] * top_k > _MAX_TOPK_SLOTS:
        return "slots", None
    device = x.device
    if any(t.device != device for t in (topk_weights, topk_ids, w13, w2)):
        return "device", None
    if w13.data_ptr() % 32 or w2.data_ptr() % 32:
        return "alignment", None
    if not (w13.is_contiguous() and w2.is_contiguous()):
        return "weight_layout", None
    if device.type != "npu":
        return "device", None
    return None, (w13, w2, x.shape[0], top_k, intermediate, hidden)


def _validate_routes(topk_ids):
    """Reject out-of-range IDs before they can become raw weight offsets."""
    host = topk_ids.detach().to(device="cpu", dtype=torch.int64)
    if host.numel() and (int(host.min()) < 0 or int(host.max()) >= _EXPERTS):
        raise ValueError(f"expert ID outside [0, {_EXPERTS})")


def _pad_weights(topk_weights):
    """Copy FP16 top-k weights into a 16-element-aligned flat buffer."""
    flat = topk_weights.reshape(-1).to(dtype=torch.float16).contiguous()
    total = flat.numel()
    padded = (total + 15) // 16 * 16
    if padded == total:
        if flat.device.type == "npu" and flat.data_ptr() % 32:
            flat = flat.clone()
        return flat
    out = torch.zeros(padded, dtype=torch.float16, device=flat.device)
    out[:total].copy_(flat)
    return out


class RoutedExpertsFP16:
    """Optional executor; returns ``None`` when the fused path does not apply."""

    def __init__(self, library, verify=False, reference=None, path=None, *, rtol=_VERIFY_RTOL, atol=_VERIFY_ATOL):
        self.library = library
        self.verify = bool(verify)
        self.reference = reference
        self.path = None if path is None else str(path)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self._act = {}
        self._params = {}
        self._stats = {
            "calls": 0,
            "attempts": 0,
            "fallback": 0,
            "errors": 0,
            "fallback_reasons": {},
            "verify_calls": 0,
            "verify_mismatches": 0,
            "verify_max_abs": 0.0,
        }

    def _stats_snapshot(self):
        result = dict(self._stats)
        result["fallback_reasons"] = dict(self._stats["fallback_reasons"])
        return result

    def _fallback(self, reason):
        self._stats["fallback"] += 1
        reasons = self._stats["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1

    def _device_reason(self, layer, x, topk_weights, topk_ids, w13, w2):
        try:
            import torch_npu
        except Exception:
            return "torch_npu"
        if x.device.index != torch.npu.current_device():
            return "device"
        try:
            # These three buffers are read directly by the raw kernel. Routed
            # IDs and weights are converted/copied by _launch before launch.
            for tensor in (x, w13, w2):
                if torch_npu.get_npu_format(tensor) not in (0, 2):
                    return "format"
        except Exception:
            return "format"
        if torch.npu.is_current_stream_capturing():
            return "capture"
        return None

    def _scratch(self, device, rows, top_k, intermediate):
        key = (device.index, rows, top_k, intermediate)
        act = self._act.get(key)
        if act is None:
            act = torch.empty((rows * top_k, intermediate), dtype=torch.float16, device=device)
            self._act[key] = act
        params = self._params.get(key)
        if params is None:
            parameters = (
                [rows, top_k, intermediate, _HIDDEN, 16],
                [rows, top_k, intermediate, _HIDDEN, 128],
            )
            params = tuple(torch.tensor(p, dtype=torch.int32, device=device) for p in parameters)
            self._params[key] = params
        return act, params

    def _launch(self, layer, x, topk_weights, topk_ids, w13, w2, rows, top_k, intermediate, hidden):
        import torch_npu  # noqa: F401  (ensures the selected device/stream API)

        ids = topk_ids.reshape(-1).to(dtype=torch.int32).contiguous()
        if ids.data_ptr() % 32:
            ids = ids.clone()
        weights = _pad_weights(topk_weights)
        x_dense = x.contiguous()
        if x_dense.data_ptr() % 32:
            x_dense = x_dense.clone()
        act, (params_gu, params_dn) = self._scratch(x.device, rows, top_k, intermediate)
        out = torch.empty((rows, hidden), dtype=torch.float16, device=x.device)
        stream = torch.npu.current_stream(x.device)
        # Direct rt launches bypass torch_npu's asynchronous host queue.
        stream.synchronize()
        self.library.run(
            rows,
            top_k,
            intermediate,
            hidden,
            _EXPERTS,
            x_dense.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            w13.data_ptr(),
            w2.data_ptr(),
            act.data_ptr(),
            out.data_ptr(),
            params_gu.data_ptr(),
            params_dn.data_ptr(),
            int(stream.npu_stream),
        )
        return out

    def _verify(self, layer, x, topk_weights, topk_ids, out):
        if self.reference is None:
            raise RuntimeError("verify requested without an FP16 reference")
        self._stats["verify_calls"] += 1
        ref = self.reference(layer, x, topk_weights, topk_ids)
        actual = out.detach().float()
        expected = ref.detach().float()
        if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            self._stats["verify_mismatches"] += 1
            raise RuntimeError("fused FP16 routed-expert output is non-finite or has the wrong shape")
        error = float((actual - expected).abs().max())
        self._stats["verify_max_abs"] = max(self._stats["verify_max_abs"], error)
        try:
            torch.testing.assert_close(actual, expected, rtol=self.rtol, atol=self.atol)
        except AssertionError as exc:
            self._stats["verify_mismatches"] += 1
            raise RuntimeError(f"fused FP16 routed-expert output differs from FP16: max_abs={error}") from exc

    def __call__(self, layer, x, topk_weights, topk_ids):
        self._stats["attempts"] += 1
        reason, info = _inspect(layer, x, topk_weights, topk_ids)
        if reason is not None:
            self._fallback(reason)
            return None
        w13, w2, rows, top_k, intermediate, hidden = info
        try:
            _validate_routes(topk_ids)
        except Exception:
            self._stats["errors"] += 1
            raise
        reason = self._device_reason(layer, x, topk_weights, topk_ids, w13, w2)
        if reason is not None:
            self._fallback(reason)
            return None
        try:
            out = self._launch(layer, x, topk_weights, topk_ids, w13, w2, rows, top_k, intermediate, hidden)
            self._stats["calls"] += 1
            if self.verify:
                self._verify(layer, x, topk_weights, topk_ids, out)
        except Exception:
            self._stats["errors"] += 1
            raise
        return out


def install(path, verify=False):
    """Explicitly load ``lib910a_fused_moe.so`` and register the executor.

    Returns the installed executor.  Repeating a call with the same library and
    ``verify`` flag is idempotent.  The relative import of ``moe_910a`` happens
    only here, never at module import time.
    """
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
        library = _load_library(resolved)
        from . import moe_910a

        executor = RoutedExpertsFP16(
            library,
            verify=verify,
            reference=moe_910a._apply_unquantized_moe_fp16,
            path=str(resolved),
        )
        moe_910a.set_fused_executor(executor)
        _EXECUTOR = executor
        _ACTIVE = True
        return executor


def uninstall():
    """Restore the original FP16 path; keep the final counters for :func:`stats`."""
    global _ACTIVE
    with _LOCK:
        executor = _EXECUTOR
        _ACTIVE = False
        if executor is not None:
            from . import moe_910a

            if getattr(moe_910a, "_fused_executor", None) is executor:
                moe_910a.set_fused_executor(None)


def stats():
    """Return a copy of the counters. ``calls`` is the actual fused call count."""
    executor = _EXECUTOR
    active = bool(_ACTIVE and executor is not None)
    if executor is None:
        return {
            "installed": False,
            "path": None,
            "verify": False,
            "calls": 0,
            "attempts": 0,
            "fallback": 0,
            "errors": 0,
            "fallback_reasons": {},
            "verify_calls": 0,
            "verify_mismatches": 0,
            "verify_max_abs": 0.0,
        }
    result = executor._stats_snapshot()
    result["installed"] = active
    result["path"] = executor.path
    result["verify"] = executor.verify
    return result
