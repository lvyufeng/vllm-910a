# SPDX-License-Identifier: Apache-2.0
"""Explicitly installed 910A fused HyperConnection path for vLLM 0.36.

The two AscendC kernels live in ``native/fused_hc``. They are ported from the
0.30 ``patches/qwen4_ascend/fused`` sources with FP32 intermediate math. The
glue here follows the vLLM 0.36 Qwen4Exp ``GatedResidual`` contract:

* ``hc_combine_norm`` receives the raw grouped Gemma RMSNorm weight and raw
  injection logits.  The v2 kernel expects the original weight as FP32 and a
  16-lane padded injection buffer.
* ``injection_logits`` is normally a non-contiguous slice of the merged
  down+inject projection, so it is copied into a padded device buffer.  The
  0.30 code made the same copy before launching the kernel.
* ``hc_gate_mix`` computes the sigmoid, product and accumulation in FP32.

No library is loaded and no environment variable is read at import time.
``install(path, verify=False, sync=True)`` is the only entry that loads the
DSO and sets the small optional hook in ``hc_910a``.  Shapes, dtypes, device or
contiguity, 32-byte alignment or dense NPU format that the kernels do not
support return ``None`` so the original FP16 implementation runs.  Real
registration, stream, launch and verification errors raise
:class:`FusedHCError` / :class:`FusedHCVerificationError`.  With
``verify=True`` every fused call also runs the FP16 path on the same inputs and
compares the two outputs before returning.  The eager hook keeps small
params/injection scratch per installed runtime; use one stream per runtime.
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
import threading
import weakref
from pathlib import Path

import torch

from . import hc_910a

LIBRARY_NAME = "lib910a_hc.so"
_DEVICE_TYPE = "npu"
_CHUNK = 256
_ALIGNMENT = 32
_VERIFY_ATOL = 2e-2
_VERIFY_RTOL = 2e-2

# Keep the original pure-torch implementations reachable without re-entering
# the hook.  These private functions are the 0.36 reference path.
_FALLBACK_GROUPED_RMSNORM = hc_910a._grouped_gemma_rmsnorm
_FALLBACK_HC_GATE_MIX = hc_910a._hc_gate_mix
_FALLBACK_HC_COMBINE = hc_910a._hc_combine
_FALLBACK_HC_COMBINE_NORM = hc_910a._hc_combine_norm

_LOCK = threading.RLock()
_RUNTIME = None
_COUNTER_KEYS = (
    "calls",
    "combine_norm_calls",
    "norm_only_calls",
    "hc_combine_calls",
    "gate_mean_calls",
    "hook_calls",
    "skipped",
    "errors",
    "verify_calls",
    "verify_mismatches",
)


class FusedHCError(RuntimeError):
    """Native registration, launch or argument error."""


class FusedHCVerificationError(FusedHCError):
    """The same-input fused/FP16 verification exceeded its tolerance."""


def _empty_stats():
    return {
        "installed": False,
        "library": None,
        "verify": False,
        "sync": False,
        "single_stream": False,
        "stream_checks": 0,
        "stream_shapes": 0,
        "calls": 0,
        "combine_norm_calls": 0,
        "norm_only_calls": 0,
        "hc_combine_calls": 0,
        "gate_mean_calls": 0,
        "hook_calls": 0,
        "attempts": 0,
        "skipped": 0,
        "fallback": 0,
        "fallbacks": 0,
        "errors": 0,
        "verify_calls": 0,
        "verify_mismatches": 0,
        "max_abs_error": 0.0,
        "max_rel_error": 0.0,
        "last_error": None,
    }


def _resolve_library(path):
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / LIBRARY_NAME
    try:
        path = path.resolve(strict=True)
    except OSError as exc:
        raise FusedHCError(f"fused HC library not found: {path}") from exc
    if not path.is_file():
        raise FusedHCError(f"fused HC library is not a file: {path}")
    return path


def _load_library(path):
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise FusedHCError(f"failed to load fused HC library {path}: {exc}") from exc
    lib.hc_init.argtypes = []
    lib.hc_init.restype = ctypes.c_int
    lib.hc_combine_norm_run_v2.argtypes = [ctypes.c_uint32, *([ctypes.c_void_p] * 8)]
    lib.hc_combine_norm_run_v2.restype = ctypes.c_int
    lib.hc_gate_mean_run.argtypes = [ctypes.c_uint32, *([ctypes.c_void_p] * 5)]
    lib.hc_gate_mean_run.restype = ctypes.c_int
    rc = lib.hc_init()
    if rc:
        raise FusedHCError(f"fused HC kernel registration failed: {rc}")
    return lib


def _stream_for(device):
    if device.type != "npu":
        raise FusedHCError("fused HC requires a tensor on the selected NPU")
    if torch.npu.current_device() != device.index:
        raise FusedHCError(f"current NPU {torch.npu.current_device()} does not match tensor device {device}")
    return int(torch.npu.current_stream(device).npu_stream)


def _synchronize(device):
    # Direct rt launches bypass torch_npu's async host queue.  The old 0.30
    # eager path drained the stream before every launch for the same reason.
    if device.type == "npu":
        torch.npu.current_stream(device).synchronize()


def _aligned(tensor):
    return tensor.data_ptr() % _ALIGNMENT == 0


def _dense_format_ok(tensor):
    if tensor.device.type != "npu":
        return True
    try:
        import torch_npu

        return torch_npu.get_npu_format(tensor) in (0, 2)
    except (ImportError, RuntimeError):
        return False


def _version_of(tensor):
    # vLLM FP16 parameters are normally inference tensors, which have no
    # version counter.  Their storage is replaced rather than version-bumped.
    return None if tensor.is_inference() else tensor._version


def _is_fp16_2d(tensor):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.dtype == torch.float16
        and tensor.ndim == 2
        and tensor.device.type == _DEVICE_TYPE
        and tensor.is_contiguous()
        and _aligned(tensor)
        and _dense_format_ok(tensor)
    )


class _Runtime:
    def __init__(self, path, verify, sync, *, single_stream=False, library=None):
        if single_stream and (sync or os.environ.get("TASK_QUEUE_ENABLE") != "0"):
            raise FusedHCError("Single-stream HC requires sync=False and TASK_QUEUE_ENABLE=0")
        self.path = path
        self.verify = verify
        self.sync = sync
        self.active = True
        self._counters = {key: 0 for key in _COUNTER_KEYS}
        self._stats_extra = _empty_stats()
        self._lib = _load_library(path) if library is None else library
        # The reference owns independent injection, scale and parameter buffers.
        # It calls the same DSO directly, never the installed module hook.
        self._oracle = _Runtime(path, False, True, library=self._lib) if single_stream else None
        self._execution = None
        self._stream_shapes = set()
        self._combine_params = {}
        self._gate_params = {}
        self._scale_cache = {}
        self._injection_buffers = {}
        self._zero_weights = {}

    def stats(self):
        result = _empty_stats()
        result.update(self._counters)
        result.update(
            {
                "installed": self.active,
                "library": str(self.path),
                "verify": self.verify,
                "sync": self.sync,
                "single_stream": self._oracle is not None,
                "stream_shapes": len(self._stream_shapes),
                "stream_checks": self._stats_extra["stream_checks"],
                "max_abs_error": self._stats_extra["max_abs_error"],
                "max_rel_error": self._stats_extra["max_rel_error"],
                "last_error": self._stats_extra["last_error"],
            }
        )
        result["attempts"] = result["hook_calls"]
        result["fallback"] = result["fallbacks"] = result["skipped"]
        return result

    def _skip(self):
        self._counters["skipped"] += 1
        return None

    def _record_error(self, exc):
        self._counters["errors"] += 1
        self._stats_extra["last_error"] = f"{type(exc).__name__}: {exc}"

    def _bind(self, device):
        # Check before *any* scratch reuse, not only before submitting the DSO.
        if os.environ.get("TASK_QUEUE_ENABLE") != "0" or torch.npu.is_current_stream_capturing():
            raise FusedHCError("Single-stream HC cannot use a host queue or stream capture")
        handle = _stream_for(device)
        if self._execution is None:
            self._execution = (device, torch.npu.current_stream(device))
        owner, stream = self._execution
        if owner != device or stream.npu_stream != handle:
            raise FusedHCError("Single-stream HC device or execution stream changed")

    def _check_launch(self, name, actual, *args):
        key = (name, tuple(args[0].shape))
        if not self.verify and key in self._stream_shapes:
            return
        expected = getattr(self._oracle, name)(*args)
        pairs = zip(actual, expected, strict=True) if isinstance(actual, tuple) else [(actual, expected)]
        for got, want in pairs:
            a, b = got.detach().cpu().contiguous(), want.detach().cpu().contiguous()
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or not torch.isfinite(b).all()
                or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            ):
                self._counters["verify_mismatches"] += 1
                raise FusedHCVerificationError(f"{name} differs bitwise from synchronized HC")
        self._stats_extra["stream_checks"] += 1
        self._stream_shapes.add(key)

    def _support(self, tensor, hc_count):
        if not _is_fp16_2d(tensor):
            return None
        if self._oracle is not None:
            self._bind(tensor.device)
        if isinstance(hc_count, bool) or not isinstance(hc_count, int):
            return None
        hc = hc_count
        if hc != 4:
            return None
        rows, dim = tensor.shape
        if not 1 <= rows <= 128 or dim % hc:
            return None
        width = dim // hc
        if width not in (256, 512, 1024, 2048):
            return None
        return rows, hc, width

    def _weight_ok(self, weight, tensor, hc, width):
        if not isinstance(weight, torch.Tensor) or not weight.is_floating_point():
            return False
        if (
            weight.device != tensor.device
            or not weight.is_contiguous()
            or not _aligned(weight)
            or not _dense_format_ok(weight)
        ):
            return False
        return weight.numel() in (width, hc * width)

    @staticmethod
    def _matching_fp16(tensor, shape, device):
        return (
            isinstance(tensor, torch.Tensor)
            and tensor.dtype == torch.float16
            and tensor.shape == shape
            and tensor.device == device
            and tensor.is_contiguous()
            and _aligned(tensor)
            and _dense_format_ok(tensor)
        )

    @staticmethod
    def _injection_ok(injection, rows, hc, device):
        return (
            isinstance(injection, torch.Tensor)
            and injection.dtype == torch.float16
            and injection.shape == (rows, hc)
            and injection.device == device
        )

    def _scale_for(self, weight, hc, width):
        key = (
            id(weight),
            _version_of(weight),
            weight.data_ptr(),
            weight.numel(),
            weight.device,
            weight.dtype,
            width,
        )
        entry = self._scale_cache.get(key)
        if entry is not None and entry[0]() is weight:
            return entry[1]
        scale = weight.detach().float()
        if weight.numel() == width:
            scale = scale.reshape(1, width).repeat(hc, 1).reshape(-1)
        scale = scale.contiguous()
        if len(self._scale_cache) >= 256:
            self._scale_cache.clear()

        def drop(ref, key=key):
            current = self._scale_cache.get(key)
            if current is not None and current[0] is ref:
                self._scale_cache.pop(key, None)

        self._scale_cache[key] = (weakref.ref(weight, drop), scale)
        return scale

    def _zero_weight(self, device, dim):
        key = (device, dim)
        scale = self._zero_weights.get(key)
        if scale is None:
            scale = torch.zeros(dim, dtype=torch.float32, device=device)
            self._zero_weights[key] = scale
        return scale

    def _injection_buffer(self, injection, rows, hc):
        count = max(16, ((rows * hc + 15) // 16) * 16)
        key = (injection.device, count)
        buffer = self._injection_buffers.get(key)
        if buffer is None:
            if len(self._injection_buffers) >= 128:
                self._injection_buffers.clear()
            buffer = torch.zeros(count, dtype=torch.float16, device=injection.device)
            self._injection_buffers[key] = buffer
        buffer[: rows * hc].copy_(injection.reshape(-1))
        return buffer, count

    def _combine_params_for(self, rows, hc, width, mode, injection_count, eps, device):
        eps_bits = struct.unpack("<i", struct.pack("<f", float(eps)))[0]
        key = (device, rows, hc, width, mode, injection_count, eps_bits)
        params = self._combine_params.get(key)
        if params is None:
            if len(self._combine_params) >= 256:
                self._combine_params.clear()
            params = torch.tensor(
                [rows, hc, width, mode, injection_count, eps_bits], dtype=torch.int32, device=device
            )
            self._combine_params[key] = params
        return params

    def _gate_params_for(self, rows, hc, width, device):
        key = (device, rows, hc, width)
        params = self._gate_params.get(key)
        if params is None:
            if len(self._gate_params) >= 256:
                self._gate_params.clear()
            params = torch.tensor([rows, hc, width, _CHUNK], dtype=torch.int32, device=device)
            self._gate_params[key] = params
        return params

    def _begin_launch(self, device):
        if self._oracle is not None:
            return self._execution[1].npu_stream
        stream = _stream_for(device)
        if self.sync:
            _synchronize(device)
        return stream

    def _launch_combine_norm(self, blocks, hidden, prev_block, prev_inj, scale, combined, xn, params, stream):
        """Graph-ready launch: caller owns all buffers, params and the stream."""
        for tensor in (hidden, prev_block, prev_inj, scale, combined, xn, params):
            if not _aligned(tensor):
                raise FusedHCError(f"qwen4_hc_combine_norm got unaligned buffer at {tensor.data_ptr():#x}")
        rc = self._lib.hc_combine_norm_run_v2(
            int(blocks),
            hidden.data_ptr(),
            prev_block.data_ptr(),
            prev_inj.data_ptr(),
            scale.data_ptr(),
            combined.data_ptr(),
            xn.data_ptr(),
            params.data_ptr(),
            int(stream),
        )
        if rc:
            raise FusedHCError(f"qwen4_hc_combine_norm launch failed: {rc}")

    def _launch_gate_mean(self, blocks, gate, xn, out, params, stream):
        """Graph-ready launch: caller owns all buffers, params and the stream."""
        for tensor in (gate, xn, out, params):
            if not _aligned(tensor):
                raise FusedHCError(f"qwen4_hc_gate_mean got unaligned buffer at {tensor.data_ptr():#x}")
        rc = self._lib.hc_gate_mean_run(
            int(blocks), gate.data_ptr(), xn.data_ptr(), out.data_ptr(), params.data_ptr(), int(stream)
        )
        if rc:
            raise FusedHCError(f"qwen4_hc_gate_mean launch failed: {rc}")

    def _verify(self, name, actual, expected):
        self._counters["verify_calls"] += 1
        actual = actual if isinstance(actual, tuple) else (actual,)
        expected = expected if isinstance(expected, tuple) else (expected,)
        max_abs = 0.0
        max_rel = 0.0
        bad = len(actual) != len(expected)
        for got, want in zip(actual, expected):
            if got.shape != want.shape:
                bad = True
                continue
            got_f, want_f = got.float(), want.float()
            diff = (got_f - want_f).abs()
            if diff.numel():
                case_abs = float(diff.max().item())
                case_rel = float((diff / want_f.abs().clamp_min(1e-6)).max().item())
                max_abs = max(max_abs, case_abs)
                max_rel = max(max_rel, case_rel)
            if not bool(torch.isfinite(got_f).all().item()) or not bool(torch.isfinite(want_f).all().item()):
                bad = True
            elif bool((diff > _VERIFY_ATOL + _VERIFY_RTOL * want_f.abs()).any().item()):
                bad = True
        extra = self._stats_extra
        extra["max_abs_error"] = max(extra["max_abs_error"], max_abs)
        extra["max_rel_error"] = max(extra["max_rel_error"], max_rel)
        if bad:
            self._counters["verify_mismatches"] += 1
            message = f"{name} mismatch: max_abs={max_abs:.6g} max_rel={max_rel:.6g}"
            extra["last_error"] = message
            raise FusedHCVerificationError(message)

    def grouped_gemma_rmsnorm(self, x, weight, eps, num_groups):
        if not self.active:
            return None
        self._counters["hook_calls"] += 1
        try:
            support = self._support(x, num_groups)
            if support is None:
                return self._skip()
            rows, hc, width = support
            if not self._weight_ok(weight, x, hc, width):
                return self._skip()
            eps_f = float(eps)
            if not math.isfinite(eps_f) or eps_f < 0:
                return self._skip()
            fallback = _FALLBACK_GROUPED_RMSNORM(x, weight, eps, num_groups) if self.verify else None
            scale = self._scale_for(weight, hc, width)
            normalized = torch.empty(x.shape, dtype=torch.float16, device=x.device)
            params = self._combine_params_for(rows, hc, width, 0, 16, eps_f, x.device)
            stream = self._begin_launch(x.device)
            self._launch_combine_norm(rows * hc, x, x, x, scale, x, normalized, params, stream)
            if self._oracle is not None:
                self._check_launch("grouped_gemma_rmsnorm", normalized, x, weight, eps, num_groups)
            self._counters["norm_only_calls"] += 1
            self._counters["calls"] += 1
            if self.verify:
                self._verify("grouped_gemma_rmsnorm", normalized, fallback)
            return normalized
        except FusedHCVerificationError:
            raise
        except Exception as exc:
            self._record_error(exc)
            raise

    def hc_combine(self, residual, block_output, injection_logits, hc_count):
        if not self.active:
            return None
        self._counters["hook_calls"] += 1
        try:
            support = self._support(residual, hc_count)
            if support is None:
                return self._skip()
            rows, hc, width = support
            if not self._matching_fp16(block_output, (rows, width), residual.device):
                return self._skip()
            if not self._injection_ok(injection_logits, rows, hc, residual.device):
                return self._skip()
            fallback = (
                _FALLBACK_HC_COMBINE(residual, block_output, injection_logits, hc_count) if self.verify else None
            )
            scale = self._zero_weight(residual.device, hc * width)
            injection, injection_count = self._injection_buffer(injection_logits, rows, hc)
            combined = torch.empty(residual.shape, dtype=torch.float16, device=residual.device)
            normalized = torch.empty(residual.shape, dtype=torch.float16, device=residual.device)
            params = self._combine_params_for(rows, hc, width, 1, injection_count, 1e-6, residual.device)
            stream = self._begin_launch(residual.device)
            self._launch_combine_norm(
                rows * hc, residual, block_output, injection, scale, combined, normalized, params, stream
            )
            if self._oracle is not None:
                self._check_launch("hc_combine", combined, residual, block_output, injection_logits, hc_count)
            self._counters["hc_combine_calls"] += 1
            self._counters["calls"] += 1
            if self.verify:
                self._verify("hc_combine", combined, fallback)
            return combined
        except FusedHCVerificationError:
            raise
        except Exception as exc:
            self._record_error(exc)
            raise

    def hc_combine_norm(self, residual, block_output, injection_logits, norm_weight, eps, hc_count):
        if not self.active:
            return None
        self._counters["hook_calls"] += 1
        try:
            support = self._support(residual, hc_count)
            if support is None:
                return self._skip()
            rows, hc, width = support
            if not self._matching_fp16(block_output, (rows, width), residual.device):
                return self._skip()
            if not self._injection_ok(injection_logits, rows, hc, residual.device):
                return self._skip()
            if not self._weight_ok(norm_weight, residual, hc, width):
                return self._skip()
            eps_f = float(eps)
            if not math.isfinite(eps_f) or eps_f < 0:
                return self._skip()
            fallback = (
                _FALLBACK_HC_COMBINE_NORM(residual, block_output, injection_logits, norm_weight, eps, hc_count)
                if self.verify
                else None
            )
            scale = self._scale_for(norm_weight, hc, width)
            injection, injection_count = self._injection_buffer(injection_logits, rows, hc)
            combined = torch.empty(residual.shape, dtype=torch.float16, device=residual.device)
            normalized = torch.empty(residual.shape, dtype=torch.float16, device=residual.device)
            params = self._combine_params_for(rows, hc, width, 1, injection_count, eps_f, residual.device)
            stream = self._begin_launch(residual.device)
            self._launch_combine_norm(
                rows * hc, residual, block_output, injection, scale, combined, normalized, params, stream
            )
            if self._oracle is not None:
                self._check_launch(
                    "hc_combine_norm",
                    (combined, normalized),
                    residual,
                    block_output,
                    injection_logits,
                    norm_weight,
                    eps,
                    hc_count,
                )
            self._counters["combine_norm_calls"] += 1
            self._counters["calls"] += 1
            if self.verify:
                self._verify("hc_combine_norm", (combined, normalized), fallback)
            return combined, normalized
        except FusedHCVerificationError:
            raise
        except Exception as exc:
            self._record_error(exc)
            raise

    def hc_gate_mix(self, x, gate, hc_count):
        if not self.active:
            return None
        self._counters["hook_calls"] += 1
        try:
            support = self._support(x, hc_count)
            if support is None:
                return self._skip()
            rows, hc, width = support
            if not self._matching_fp16(gate, (rows, hc * width), x.device):
                return self._skip()
            fallback = _FALLBACK_HC_GATE_MIX(x, gate, hc_count) if self.verify else None
            out = torch.empty((rows, width), dtype=torch.float16, device=x.device)
            params = self._gate_params_for(rows, hc, width, x.device)
            stream = self._begin_launch(x.device)
            self._launch_gate_mean(rows * (width // _CHUNK), gate, x, out, params, stream)
            if self._oracle is not None:
                self._check_launch("hc_gate_mix", out, x, gate, hc_count)
            self._counters["gate_mean_calls"] += 1
            self._counters["calls"] += 1
            if self.verify:
                self._verify("hc_gate_mix", out, fallback)
            return out
        except FusedHCVerificationError:
            raise
        except Exception as exc:
            self._record_error(exc)
            raise


def install(path, verify=False, sync=True, *, single_stream=False):
    """Load ``lib910a_hc.so``, register its kernels and enable the HC hook.

    ``path`` may be the shared library or a directory containing
    ``lib910a_hc.so``.  ``verify=True`` runs the original FP16 operation on
    every same-input call and raises :class:`FusedHCVerificationError` if the
    results exceed the FP16 sanity tolerance.  ``sync=True`` drains the current
    torch_npu stream before each raw launch; pass ``sync=False`` only when the
    caller guarantees that preceding torch work is already ordered (for example
    with ``TASK_QUEUE_ENABLE=0`` or an explicit flush before a captured graph).
    ``single_stream=True`` additionally binds the worker to its first execution
    stream, checks first use against synchronized launches and fences removal.
    """
    global _RUNTIME
    with _LOCK:
        resolved = _resolve_library(path)
        if _RUNTIME is not None and _RUNTIME.active and (single_stream or _RUNTIME._oracle is not None):
            raise FusedHCError("Remove the active HC hook before changing single-stream mode")
        runtime = _Runtime(resolved, bool(verify), bool(sync), single_stream=single_stream)
        hc_910a._set_hook(runtime)
        _RUNTIME = runtime
        return runtime.stats()


def uninstall():
    """Disable the fused hook and restore the pure-FP16 HC path."""
    global _RUNTIME
    with _LOCK:
        runtime = _RUNTIME
        if runtime is not None:
            if hc_910a._hook is runtime:
                hc_910a._set_hook(None)
            if runtime.active and runtime._execution is not None:
                runtime._execution[1].synchronize()
            runtime.active = False
            return runtime.stats()
        return _empty_stats()


def stats():
    """Return cumulative counters for the current installation as plain data."""
    runtime = _RUNTIME
    return runtime.stats() if runtime is not None else _empty_stats()


__all__ = [
    "FusedHCError",
    "FusedHCVerificationError",
    "LIBRARY_NAME",
    "install",
    "stats",
    "uninstall",
]
