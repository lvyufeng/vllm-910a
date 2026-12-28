# SPDX-License-Identifier: Apache-2.0
"""Optional fused GDN recurrence for vLLM 0.36 on Ascend 910A.

``gdn_910a._ssm_run`` keeps a single optional hook (``_fused_ssm``) and never
imports this module on its own.  ``install(path)`` loads a previously built
``lib910a_gdn.so`` only when a worker explicitly asks for it, validates the
supported geometry and points the hook at this module.

The native kernel is adapted from the old 910A stack
(``patches/qwen4_ascend/fused/gdn_recurrent_chunk_kernel.cpp``, Apache-2.0)
and intentionally differs from it in three ways:

* ``v`` is FP32 so the 0.36 eager path does not narrow an FP32 recurrence
  input to FP16;
* there are no per-token ``[T, HV, V, K]`` rollback snapshots and no fixed
  request/page layout -- the caller passes the current dynamic SSM slot and
  commits it through the existing two-slot ``store_prefix`` logic;
* ``state_in`` and ``state_out`` are separate pointers for callers that need
  distinct source/destination slots; the current k=1 rollback path still
  works on one temporary clone so a failed launch cannot partially commit
  state, then commits through the same ``store_prefix`` callbacks as the
  fallback.

Only K=V=128, FP32 inputs and a contiguous dynamic ``[HV, V, K]`` state are
eligible.  Any other shape, dtype, device or contiguity returns ``None`` from
the hook without touching ``state``; ``gdn_910a._ssm_run`` then runs its
original FP32 recurrence.  ``stats()['calls']`` is the number of fused
segments served.  ``verify_segment`` compares one real segment per call
without modifying the caller's state.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace

import torch

DEFAULT_LIBRARY = "lib910a_gdn.so"
KERNEL_NAME = "qwen4_gdn_recurrent_910a"
_MAX_BLOCKS = 32
_MAX_TOKENS_PER_HEAD = 2048
_STORE_MAX_TOKENS = 2
_FALLBACK_KEYS = (
    "calls",
    "attempts",
    "fallbacks",
    "fused_segments",
    "fused_launches",
    "fused_tokens",
    "verify_calls",
    "errors",
)


class _Unsupported(Exception):
    """Geometry or API not handled by the optional kernel."""


class _LaunchError(RuntimeError):
    """The device launch failed before producing a result."""


def _empty_stats(library=None, verified=None):
    stats = {
        "installed": library is not None,
        "enabled": library is not None,
        "library": library,
        "verified": verified,
        "fallback_reasons": {},
        "verify": None,
    }
    stats.update({key: 0 for key in _FALLBACK_KEYS})
    return stats


def _choose_launch_blocks(hv, v, max_blocks=_MAX_BLOCKS):
    """Return (blocks, rows_per_block) for the V-row parallel recurrence.

    Same split rule as the old 910A launcher; only shapes with at least eight
    rows per block are eligible.
    """
    nsplit = min(max(1, v // 16), max(1, max_blocks // max(1, hv)))
    while nsplit > 1 and (v % nsplit) != 0:
        nsplit -= 1
    rows = v // nsplit
    if rows < 8 and nsplit > 1:
        nsplit = max(1, v // 16)
        while nsplit > 1 and (v % nsplit) != 0:
            nsplit -= 1
        rows = v // nsplit
    if nsplit < 1 or rows < 8 or rows * nsplit != v or hv <= 0:
        raise _Unsupported(f"unsupported block split HV={hv} V={v} rows={rows}")
    blocks = hv * nsplit
    if blocks > max_blocks or blocks % hv:
        raise _Unsupported(f"unsupported block count {blocks} for HV={hv}")
    return blocks, rows


def _require(condition, reason):
    if not condition:
        raise _Unsupported(reason)


def _pad_flat8(x):
    """Pad a flat FP32 gate vector to a 32-byte boundary for DataCopy."""
    flat = x.reshape(-1)
    count = flat.numel()
    if count % 8 == 0:
        return flat.contiguous()
    padded = flat.new_zeros(count + (8 - count % 8))
    padded[:count].copy_(flat)
    return padded


class _CtypesBackend:
    """ctypes binding for native/fused_gdn/launch.c (loaded only by install)."""

    def __init__(self, library):
        self.library = str(library)
        self._lib = ctypes.CDLL(self.library)
        self._lib.gdn_init.argtypes = []
        self._lib.gdn_init.restype = ctypes.c_int
        self._lib.gdn_run.argtypes = [ctypes.c_uint32] + [ctypes.c_void_p] * 10
        self._lib.gdn_run.restype = ctypes.c_int
        rc = self._lib.gdn_init()
        if rc != 0:
            raise RuntimeError(f"gdn_init failed for {self.library}: {rc}")

    def device(self):
        try:
            import torch_npu  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on the worker
            raise RuntimeError("torch_npu is required to verify fused GDN") from exc
        if not torch.npu.is_available():
            raise RuntimeError("an Ascend NPU is required to verify fused GDN")
        return torch.device("npu", torch.npu.current_device())

    def launch(self, q, k, v, decay, beta, state_in, state_out, out, params, blocks):
        if state_in.device.type != "npu":
            raise _Unsupported("native kernel requires an NPU state")
        try:
            import torch_npu  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on the worker
            raise _Unsupported("torch_npu is unavailable") from exc
        device = state_in.device
        _require(device.index == torch.npu.current_device(), "current_device")
        for tensor in (q, k, v, decay, beta, state_in, state_out, out, params):
            _require(tensor.data_ptr() % 32 == 0, "alignment")
            _require(torch_npu.get_npu_format(tensor) in (0, 2), "format")
        stream = torch.npu.current_stream(device)
        stream.synchronize()
        stream_ptr = int(stream.npu_stream)
        rc = self._lib.gdn_run(
            int(blocks),
            ctypes.c_void_p(int(q.data_ptr())),
            ctypes.c_void_p(int(k.data_ptr())),
            ctypes.c_void_p(int(v.data_ptr())),
            ctypes.c_void_p(int(decay.data_ptr())),
            ctypes.c_void_p(int(beta.data_ptr())),
            ctypes.c_void_p(int(state_in.data_ptr())),
            ctypes.c_void_p(int(state_out.data_ptr())),
            ctypes.c_void_p(int(out.data_ptr())),
            ctypes.c_void_p(int(params.data_ptr())),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise _LaunchError(f"gdn_run failed: rc={rc} blocks={blocks}")


class _Controller:
    """State behind install/uninstall/stats plus the ``_ssm_run`` hook."""

    def __init__(self, backend, library=None):
        self.backend = backend
        self.library = library if library is not None else getattr(backend, "library", None)
        self.verified = None
        self.verify_metrics = None
        self._record = True
        self._counts = {key: 0 for key in _FALLBACK_KEYS}
        self._reasons = {}
        self._params_cache = {}

    def _bump(self, key, count=1):
        if self._record:
            self._counts[key] += int(count)

    def _reason(self, reason):
        if self._record:
            self._reasons[reason] = self._reasons.get(reason, 0) + 1

    def stats(self):
        stats = _empty_stats(self.library, self.verified)
        stats["fallback_reasons"] = dict(self._reasons)
        stats["verify"] = None if self.verify_metrics is None else dict(self.verify_metrics)
        stats.update(self._counts)
        stats["calls"] = int(self._counts["calls"])
        return stats

    def _params(self, t, hv, v, k, device):
        key = (str(device), int(t), int(hv), int(v), int(k))
        tensor = self._params_cache.get(key)
        if tensor is None:
            if len(self._params_cache) >= 64:
                self._params_cache.clear()
            tensor = torch.tensor([t, hv, v, k], dtype=torch.int32, device=device)
            self._params_cache[key] = tensor
        return tensor

    def _launch(self, q, k, v, decay, beta, state_in, state_out, out, params, blocks):
        self.backend.launch(q, k, v, decay, beta, state_in, state_out, out, params, blocks)

    def run(self, state, q, k, v, decay, beta, store_prefix=None):
        """Hook matching ``gdn_910a._ssm_run``; None means use the fallback."""
        self._bump("attempts")
        try:
            if self.verified and self._record:
                self._validate(state, q, k, v, decay, beta, store_prefix)
                result, (final, output, steps) = _compare_pair(
                    self,
                    _gdn_module(),
                    state,
                    q,
                    k,
                    v,
                    decay,
                    beta,
                    record_steps=store_prefix is not None,
                    atol=2e-3,
                    rtol=1e-2,
                    commit=True,
                )
                if not result["passed"]:
                    self._bump("errors")
                    raise RuntimeError(f"GDN mismatch before commit: {result}")
                for key in ("max_abs_state", "max_abs_store", "max_abs_output"):
                    self.verify_metrics[key] = max(self.verify_metrics[key], result[key])
                self._bump("verify_calls")
                state.copy_(final)
                for i, step in enumerate(steps):
                    store_prefix(i, step)
            else:
                output = self._fuse(state, q, k, v, decay, beta, store_prefix)
        except _Unsupported as exc:
            self._bump("fallbacks")
            self._reason(str(exc))
            return None
        except _LaunchError as exc:
            self._bump("errors")
            self._reason(f"launch_error: {exc}")
            raise
        return output

    def _validate(self, state, q, k, v, decay, beta, store_prefix):
        tensors = (state, q, k, v, decay, beta)
        _require(all(isinstance(t, torch.Tensor) for t in tensors), "non_tensor")
        _require(state.ndim == 3, "state_rank")
        _require(q.ndim == 3 and k.ndim == 3 and v.ndim == 3, "qkv_rank")
        _require(decay.ndim == 2 and beta.ndim == 2, "gate_rank")
        t, hv, kd = q.shape
        vd = v.shape[2] if v.ndim == 3 else -1
        _require(k.shape == (t, hv, kd), "k_shape")
        _require(v.shape == (t, hv, vd), "v_shape")
        _require(decay.shape == (t, hv) and beta.shape == (t, hv), "gate_shape")
        _require(t > 0, "empty_tokens")
        _require(kd == 128, f"head_dim={kd}")
        _require(vd == 128, f"value_dim={vd}")
        _require(hv > 0, "heads")
        _require(t * hv <= _MAX_TOKENS_PER_HEAD, "token_head_limit")
        _require(all(t.dtype == torch.float32 for t in tensors), "dtype")
        _require(state.shape == (hv, vd, kd), "state_shape")
        _require(state.is_contiguous(), "state_not_contiguous")
        device = state.device
        _require(all(x.device == device for x in tensors), "device_mismatch")
        if store_prefix is not None:
            _require(callable(store_prefix), "store_prefix")
            _require(t <= _STORE_MAX_TOKENS, "store_prefix_tokens")
        return t, hv, vd, kd

    def _fuse(self, state, q, k, v, decay, beta, store_prefix):
        t, hv, vd, kd = self._validate(state, q, k, v, decay, beta, store_prefix)
        blocks, _rows = _choose_launch_blocks(hv, vd)
        device = state.device
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        decay_flat = _pad_flat8(decay)
        beta_flat = _pad_flat8(beta)

        if store_prefix is None:
            out = torch.empty((t, hv, vd), dtype=torch.float32, device=device)
            params = self._params(t, hv, vd, kd, device)
            self._launch(q, k, v, decay_flat, beta_flat, state, state, out, params, blocks)
            self._bump("fused_launches")
            self._bump("fused_tokens", t)
            self._bump("fused_segments")
            self._bump("calls")
            return out

        # k=1 rollback: per-token launches reuse the exact two-slot
        # ``store_prefix`` contract of the fallback.  Work on a clone so a
        # failed launch cannot leave the caller's state half-updated.
        work = state.clone()
        saved = []
        out = torch.empty((t, hv, vd), dtype=torch.float32, device=device)
        params = self._params(1, hv, vd, kd, device)
        for i in range(t):
            step_q = q[i : i + 1]
            step_k = k[i : i + 1]
            step_v = v[i : i + 1]
            step_decay = _pad_flat8(decay[i])
            step_beta = _pad_flat8(beta[i])
            step_out = out[i : i + 1]
            self._launch(
                step_q,
                step_k,
                step_v,
                step_decay,
                step_beta,
                work,
                work,
                step_out,
                params,
                blocks,
            )
            self._bump("fused_launches")
            self._bump("fused_tokens")
            saved.append(work.clone())
        for i, step_state in enumerate(saved):
            state.copy_(step_state)
            store_prefix(i, state)
        state.copy_(saved[-1])
        self._bump("fused_segments")
        self._bump("calls")
        return out


_controller = None


def _resolve_library(path):
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        candidate = candidate / DEFAULT_LIBRARY
    if not candidate.is_file():
        raise FileNotFoundError(f"fused GDN library not found: {candidate}")
    return str(candidate.resolve())


def _load_backend(library):
    return _CtypesBackend(library)


def _gdn_module():
    try:
        from . import gdn_910a

        return gdn_910a
    except Exception:
        import importlib

        return importlib.import_module("vllm_ascend.attention.gdn_910a")


def _compare_tensors(name, actual, expected, atol, rtol):
    actual_cpu = actual.detach().to("cpu", torch.float64)
    expected_cpu = expected.detach().to("cpu", torch.float64)
    if actual_cpu.shape != expected_cpu.shape:
        raise RuntimeError(
            f"fused GDN verify shape mismatch at {name}: {tuple(actual_cpu.shape)} != {tuple(expected_cpu.shape)}"
        )
    if not torch.isfinite(actual_cpu).all():
        raise RuntimeError(f"fused GDN verify produced non-finite values at {name}")
    error = (actual_cpu - expected_cpu).abs().max().item()
    close = bool(torch.allclose(actual_cpu, expected_cpu, atol=atol, rtol=rtol))
    return error, close


def _compare_pair(controller, gdn, state, q, k, v, decay, beta, *, record_steps, atol, rtol, commit=False):
    """Run original and fused recurrences on private clones of one segment."""

    def run(reference):
        work = state.detach().clone()
        saved = []
        callback = (lambda index, step_state: saved.append(step_state.detach().clone())) if record_steps else None
        if reference:
            output = gdn._ssm_eager(work, q, k, v, decay, beta, store_prefix=callback)
        else:
            record = controller._record
            controller._record = commit
            try:
                output = controller._fuse(work, q, k, v, decay, beta, callback)
            finally:
                controller._record = record
        return work, output, saved

    ref_state, ref_out, ref_saved = run(True)
    fused_state, fused_out, fused_saved = run(False)
    out_err, ok_out = _compare_tensors("output", fused_out, ref_out, atol, rtol)
    state_err, ok_state = _compare_tensors("state", fused_state, ref_state, atol, rtol)
    store_err, ok_store = 0.0, True
    if record_steps:
        if len(fused_saved) != len(ref_saved):
            raise RuntimeError("fused GDN comparison store count mismatch")
        for index, (actual, expected) in enumerate(zip(fused_saved, ref_saved)):
            error_i, ok_i = _compare_tensors(f"store[{index}]", actual, expected, atol, rtol)
            store_err, ok_store = max(store_err, error_i), ok_store and ok_i
    result = {
        "passed": bool(ok_out and ok_state and ok_store),
        "max_abs_output": out_err,
        "max_abs_state": state_err,
        "max_abs_store": store_err,
        "atol": atol,
        "rtol": rtol,
        "record_steps": record_steps,
    }
    return (result, (fused_state, fused_out, fused_saved)) if commit else result


def verify_segment(state, q, k, v, decay, beta, *, record_steps=False, atol=2e-3, rtol=1e-2):
    """Compare the installed fused path with the original on one real segment.

    Both sides run on private state clones, so the caller's SSM state, slots
    and counters are untouched.  A worker RPC can call this with live
    ``_prepare_qkv`` outputs for same-input, segment-by-segment comparison.
    """
    if _controller is None:
        raise RuntimeError("fused GDN is not installed")
    return _compare_pair(
        _controller,
        _gdn_module(),
        state,
        q,
        k,
        v,
        decay,
        beta,
        record_steps=record_steps,
        atol=atol,
        rtol=rtol,
    )


def _verify(controller):
    """Install-time pre-flight on synthetic FP16-derived real shapes.

    This is not the worker's same-input live comparison; use
    ``verify_segment`` with actual ``_prepare_qkv`` outputs for that.
    """
    gdn = _gdn_module()
    device = controller.backend.device()
    dk = dv = 128
    atol, rtol = 2e-3, 1e-2
    cases = ((4, 2, 2), (8, 4, 2))
    max_out = max_state = max_store = 0.0
    close = True
    for case_id, (heads, key_heads, tokens) in enumerate(cases):
        qkv_dim = 2 * key_heads * dk + heads * dv
        generator = torch.Generator(device="cpu").manual_seed(910 + case_id)
        layer = SimpleNamespace(
            A_log=torch.full((heads,), -2.5, dtype=torch.float32, device=device),
            dt_bias=torch.zeros((heads,), dtype=torch.float32, device=device),
        )
        y = torch.randn(tokens, qkv_dim, generator=generator).half().to(device)
        a = torch.randn(tokens, heads, generator=generator).half().to(device)
        b = torch.randn(tokens, heads, generator=generator).half().to(device)
        q, k, v, decay, beta = gdn._prepare_qkv(layer, y, b, a, heads, key_heads, dk, dv)
        state0 = (torch.randn(heads, dv, dk, generator=generator) * 0.1).to(device)
        state0_before = state0.clone()
        for record_steps in (False, True):
            result = _compare_pair(
                controller,
                gdn,
                state0,
                q,
                k,
                v,
                decay,
                beta,
                record_steps=record_steps,
                atol=atol,
                rtol=rtol,
            )
            max_out = max(max_out, result["max_abs_output"])
            max_state = max(max_state, result["max_abs_state"])
            max_store = max(max_store, result["max_abs_store"])
            close = close and result["passed"]
        if not torch.equal(state0, state0_before):
            raise RuntimeError("fused GDN verify modified the original state")
    if not close:
        raise RuntimeError(
            "fused GDN verify mismatch: "
            f"max_abs output={max_out:.3e} state={max_state:.3e} store={max_store:.3e} "
            f"(atol={atol:g}, rtol={rtol:g})"
        )
    metrics = {
        "passed": True,
        "cases": [{"heads": heads, "key_heads": key_heads, "tokens": tokens} for heads, key_heads, tokens in cases],
        "head_k_dim": dk,
        "head_v_dim": dv,
        "atol": atol,
        "rtol": rtol,
        "max_abs_output": max_out,
        "max_abs_state": max_state,
        "max_abs_store": max_store,
    }
    controller.verified = True
    controller.verify_metrics = metrics
    return metrics


def install(path, verify=False):
    """Load ``path`` and enable the GDN hook; returns the new stats snapshot.

    ``path`` may be a DSO or a build directory containing ``lib910a_gdn.so``.
    Nothing is loaded at module import time and no environment variable is
    consulted.  With ``verify=True`` the kernel first passes an install-time
    pre-flight on synthetic real-shape FP16-derived segments; a mismatch raises
    and leaves any previous hook untouched.  Live worker segments can be
    compared with ``verify_segment``.
    """
    global _controller
    library = _resolve_library(path)
    backend = _load_backend(library)
    candidate = _Controller(backend, library)
    if verify:
        _verify(candidate)
    gdn = _gdn_module()
    _controller = candidate
    gdn._fused_ssm = candidate.run
    return stats()


def uninstall():
    """Disable the hook and restore the original ``_ssm_run`` path."""
    global _controller
    previous = stats()
    try:
        gdn = _gdn_module()
    except Exception:
        gdn = None
    if gdn is not None and getattr(gdn, "_fused_ssm", None) is not None:
        hook = gdn._fused_ssm
        if _controller is not None and getattr(hook, "__self__", None) is _controller:
            gdn._fused_ssm = None
        elif _controller is not None and getattr(hook, "__func__", None) is _Controller.run:
            gdn._fused_ssm = None
    _controller = None
    return previous


def stats():
    """Return a JSON-friendly snapshot; ``calls`` counts fused segments."""
    controller = _controller
    if controller is None:
        return _empty_stats()
    return controller.stats()
