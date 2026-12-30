# SPDX-License-Identifier: Apache-2.0
"""Explicit masked TBE flash-attention for the Qwen4 QSA decode layout (910A).

The tool is intentionally narrow: it runs the masked TBE kernel built from a
trusted local reference directory (``native/masked_fa/build_kernel.py``)
through a locally compiled launcher DSO (``native/masked_fa/qwen4_fa_lib.c``).
Nothing is fetched from the network and no prebuilt object is shipped in this
checkout.  The caller passes the trusted build directory explicitly::

    fa = MaskedFA("/path/to/build/masked_fa", heads=4, device=torch.device("npu:0"))
    out = fa(q, k, v, masked, scale)

``q`` is FP16 ``[T, H, 256]`` (``T`` in 1..16, ``H`` 2 or 4), ``k``/``v`` are
zero-filled FP16 ``[512, HK, 256]`` (``HK`` = ``H // 2``), ``masked`` is bool
``[T, 512]`` with ``True`` meaning *masked out* and ``scale`` a positive finite
Python float.  The result is a fresh FP16 ``[T, H, 256]``.

The layout follows the old 910A graph path: q/k/v are repacked to the kernel
NZ layout, the query mask is padded to ``NQ=16`` query rows (padded rows are
masked) with 0/1 FP16 values and the scale is applied to ``q`` before the
kernel.  Every call checks the current NPU device, each tensor's device,
dtype, shape, contiguity and base NPU format (0 or 2). The metadata is checked
at construction. The DSO is loaded lazily in ``MaskedFA``
construction, never on import, and the current device/stream are never
changed.

One ``MaskedFA`` object owns its argument block and a set of fixed-shape
packed buffers (``q_nz``, ``k_nz``, ``v_nz``, ``o_nz``, ``l``), copied into by
``copy_`` so their addresses stay constant while ``T`` varies between 1 and
16. The mask has the same fixed size for all calls, including the padded rows.
The external input tensors may change every call. The public caller is eager;
the opt-in RI adapter uses distinct workspaces and persistent argument blocks.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

FA_NQ = 16
FA_N = 512
FA_D = 256
FA_BR = 16
FA_BC = 512
SUPPORTED_HEADS = (2, 4)
MAX_T = 16

LIB_NAME = "libqwen4_fa.so"
_META_KEYS = {"kernelName", "blockDim"}


class Fa910aUnavailable(RuntimeError):
    """The trusted kernel build or launcher DSO is missing or unusable."""


class KernelLayoutError(ValueError):
    """An input does not match the fixed masked QSA layout."""


@dataclass(frozen=True)
class KernelInfo:
    """Validated metadata of one masked kernel object."""

    path: Path
    meta_path: Path
    kernel_name: str
    block_dim: int
    size: int
    sha256: str


def kernel_key(heads: int, masked: bool = True) -> str:
    """File stem of the masked kernel object for ``heads``."""
    if int(heads) not in SUPPORTED_HEADS:
        raise ValueError(f"heads must be one of {SUPPORTED_HEADS}, got {heads!r}")
    if not masked:
        raise ValueError("only masked kernels are supported by tbe_fa_910a")
    return f"qwen4_fa_b1_h{int(heads)}_nq{FA_NQ}_n{FA_N}_d{FA_D}_br{FA_BR}_bc{FA_BC}_mask"


def _device_key(device: Any) -> tuple[str, int]:
    """Return ``(type, index)`` for a torch or torch_npu device."""
    index = getattr(device, "index", None)
    if not isinstance(index, int):
        text = str(device)
        try:
            index = int(text.rsplit(":", 1)[1]) if ":" in text else 0
        except ValueError:
            index = 0
    return (str(getattr(device, "type", str(device).split(":", 1)[0])), index)


def _npu_device(device: Any) -> torch.device:
    """Construct the placement device; tests replace this one hook only."""
    return device if isinstance(device, torch.device) else torch.device(device)


def _format_number(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _load_meta_file(meta_path: Path, expected_name: str) -> dict:
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        raise Fa910aUnavailable(f"cannot read kernel metadata {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise Fa910aUnavailable(f"kernel metadata {meta_path} is not a JSON object")
    missing = _META_KEYS - meta.keys()
    if missing:
        raise Fa910aUnavailable(f"kernel metadata {meta_path} is missing {sorted(missing)}")
    name = meta["kernelName"]
    if not isinstance(name, str) or not name:
        raise Fa910aUnavailable(f"kernel metadata {meta_path} has an invalid kernelName")
    if (
        name not in (expected_name, expected_name + "__kernel0")
        or meta.get("binFileName", expected_name) != expected_name
    ):
        raise Fa910aUnavailable(f"kernel metadata {meta_path} names {name!r}, expected {expected_name!r}")
    block_dim = meta["blockDim"]
    if type(block_dim) is not int or not 1 <= block_dim <= 32:
        raise Fa910aUnavailable(f"kernel metadata {meta_path} has an invalid blockDim {block_dim!r}")
    return meta


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Pure layout functions.  These work on any torch device (CPU in tests) and
# never query torch_npu; the MaskedFA call path validates and then uses them
# on the caller's NPU device.
# ---------------------------------------------------------------------------
def pack_q(q: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale and pack ``q [T, H, 256]`` into NZ ``[1, H, 16, 1, 16, 16]``."""
    T, H, D = q.shape
    d16 = D // 16
    q_scaled = q * scale
    if T < FA_NQ:
        tail = torch.zeros(1, H, FA_NQ - T, D, dtype=q.dtype, device=q.device)
        q_nd = torch.cat([q_scaled.permute(1, 0, 2).unsqueeze(0), tail], dim=2)
    else:
        q_nd = q_scaled.permute(1, 0, 2).unsqueeze(0)
    return q_nd.reshape(1, H, 1, FA_NQ, d16, 16).permute(0, 1, 4, 2, 3, 5).contiguous()


def pack_kv(kv: torch.Tensor, heads: int) -> torch.Tensor:
    """Expand GQA ``kv [512, HK, 256]`` into NZ ``[1, H, 16, 32, 16, 16]``.

    The NZ axis order is ``[B, H, D/16, N/16, 16, 16]``: the D chunks come
    before the N chunks.
    """
    H = int(heads)
    kv_heads = int(kv.shape[1])
    d16 = FA_D // 16
    n16 = FA_N // 16
    gqa = H // kv_heads
    expanded = kv.repeat_interleave(gqa, dim=1)
    # NZ stores one contiguous 16-element feature vector per token row.
    return expanded.permute(1, 0, 2).reshape(H, n16, 16, d16, 16).permute(0, 3, 1, 2, 4).contiguous().unsqueeze(0)


def pack_kv_fixed(kv: torch.Tensor, heads: int, dst: torch.Tensor) -> None:
    """Repack into the fixed ``[1, H, D/16, N/16, 16, 16]`` workspace in place."""
    dst.copy_(pack_kv(kv, heads))


def pack_mask(masked: torch.Tensor) -> torch.Tensor:
    """Convert bool ``masked [T, 512]`` (True = masked) to NZ 0/1 FP16 mask.

    Padded query rows (``T..15``) are all masked.
    """
    T, n = masked.shape
    if T < FA_NQ:
        pad = torch.ones(FA_NQ - T, n, dtype=torch.bool, device=masked.device)
        mask_nd = torch.cat([masked, pad], dim=0)
    else:
        mask_nd = masked
    return mask_nd.to(torch.float16).reshape(1, FA_NQ, n // 16, 16).permute(0, 2, 1, 3).contiguous()


def unpack_output(o_nz: torch.Tensor, T: int) -> torch.Tensor:
    """Read ``o_nz [1, H, 16, 1, 16, 16]`` back as FP16 ``[T, H, 256]``."""
    H = int(o_nz.shape[1])
    o_nd = o_nz.permute(0, 1, 3, 4, 2, 5).contiguous().view(H, FA_NQ, FA_D)
    return o_nd[:, :T, :].permute(1, 0, 2).contiguous()


def validate_layout(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    masked: torch.Tensor,
    scale: float,
    *,
    heads: int,
    expected_device_key: tuple[str, int],
    current_device: int,
    format_of: Any,
    contiguity_of: Any,
) -> dict[str, Any]:
    """Validate the fixed QSA layout and return the metadata schedule.

    Pure validation; no device query, no allocation.  ``format_of`` and
    ``contiguity_of`` are injected so CPU tests can call this without
    ``torch_npu``.
    """
    if not isinstance(q, torch.Tensor) or q.dim() != 3:
        raise KernelLayoutError("q must be a [T, H, 256] torch.Tensor")
    T, H, D = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]))
    if not 1 <= T <= MAX_T:
        raise KernelLayoutError(f"T must be in 1..{MAX_T}, got {T}")
    if H != int(heads):
        raise KernelLayoutError(f"q heads {H} do not match loader heads {heads}")
    if D != FA_D:
        raise KernelLayoutError(f"head dim must be {FA_D}, got {D}")
    kv_heads = H // 2
    shape_q = (T, H, D)
    shape_kv = (FA_N, kv_heads, D)
    shape_mask = (T, FA_N)
    for name, tensor, shape, dtype in (
        ("q", q, shape_q, torch.float16),
        ("k", k, shape_kv, torch.float16),
        ("v", v, shape_kv, torch.float16),
        ("masked", masked, shape_mask, torch.bool),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise KernelLayoutError(f"{name} must be a torch.Tensor")
        if tuple(tensor.shape) != shape:
            raise KernelLayoutError(f"{name} must have shape {list(shape)}, got {list(tensor.shape)}")
        if tensor.dtype is not dtype:
            raise KernelLayoutError(f"{name} must be {dtype}, got {tensor.dtype}")
        if _device_key(tensor.device) != expected_device_key:
            raise KernelLayoutError(
                f"{name} must be on {expected_device_key[0]}:{expected_device_key[1]}, got {tensor.device}"
            )
        if tensor.layout is not torch.strided:
            raise KernelLayoutError(f"{name} must be a strided tensor")
        if not contiguity_of(tensor):
            raise KernelLayoutError(f"{name} must be contiguous")
        fmt = _format_number(format_of(tensor))
        if fmt not in (0, 2):
            raise KernelLayoutError(f"{name} must use a base format (NCHW 0 or ND 2), got format {fmt}")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise KernelLayoutError(f"scale must be a real number, got {type(scale).__name__}")
    scale_f = float(scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise KernelLayoutError(f"scale must be a positive finite float, got {scale!r}")
    current = _format_number(current_device)
    if current is None:
        raise KernelLayoutError("cannot determine the current NPU device")
    if current != expected_device_key[1]:
        raise KernelLayoutError(
            f"current npu device is {current}, inputs are on "
            f"{expected_device_key[0]}:{expected_device_key[1]}; switch the device in the caller"
        )
    return {
        "T": T,
        "H": H,
        "kv_heads": kv_heads,
        "D": D,
        "scale": scale_f,
        "q_shape": shape_q,
        "kv_shape": shape_kv,
        "mask_shape": shape_mask,
        "q_nz_shape": (1, H, FA_D // 16, 1, 16, 16),
        "k_nz_shape": (1, H, FA_D // 16, FA_N // 16, 16, 16),
        "o_nz_shape": (1, H, FA_D // 16, 1, 16, 16),
        "mask_nz_shape": (1, FA_N // 16, FA_NQ, 16),
    }


def pack_into_mask(masked: torch.Tensor, mask_nz: torch.Tensor) -> None:
    """Copy the full NZ 0/1 mask for ``T`` rows into the fixed workspace."""
    mask_nz.copy_(pack_mask(masked))


# ---------------------------------------------------------------------------
# Runtime bindings
# ---------------------------------------------------------------------------
class _Launcher:
    """ctypes bindings for the local launcher DSO (no device or stream setup)."""

    def __init__(self, lib_path: Path) -> None:
        if not lib_path.is_file():
            raise Fa910aUnavailable(
                f"launcher DSO not found: {lib_path}. Build it locally with "
                "`make -C native/masked_fa ASCEND_HOME_PATH=/path/to/cann`."
            )
        try:
            lib = ctypes.CDLL(str(lib_path))
        except OSError as exc:
            raise Fa910aUnavailable(f"cannot load launcher DSO {lib_path}: {exc}") from exc
        try:
            lib.qwen4_fa_init.argtypes = []
            lib.qwen4_fa_init.restype = ctypes.c_int
            lib.qwen4_fa_register.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            lib.qwen4_fa_register.restype = ctypes.c_void_p
            lib.qwen4_fa_args_bytes.argtypes = []
            lib.qwen4_fa_args_bytes.restype = ctypes.c_size_t
            lib.qwen4_fa_args_init.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.qwen4_fa_args_init.restype = ctypes.c_int
            lib.qwen4_fa_launch_mask_args.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ] + [ctypes.c_void_p] * 7
            lib.qwen4_fa_launch_mask_args.restype = ctypes.c_int
            lib.qwen4_fa_release.argtypes = [ctypes.c_void_p]
            lib.qwen4_fa_release.restype = None
        except AttributeError as exc:
            raise Fa910aUnavailable(f"launcher DSO {lib_path} is missing required symbols: {exc}") from exc
        self._lib = lib

    def init(self) -> int:
        return int(self._lib.qwen4_fa_init())

    def register(self, obj_path: Path, kernel_name: str) -> int:
        handle = self._lib.qwen4_fa_register(str(obj_path).encode("utf-8"), kernel_name.encode("utf-8"))
        if not handle:
            raise Fa910aUnavailable(f"qwen4_fa_register failed for {obj_path} ({kernel_name})")
        return int(handle)

    def args_bytes(self) -> int:
        return int(self._lib.qwen4_fa_args_bytes())

    def args_init(self, storage: ctypes.Array) -> int:
        return int(self._lib.qwen4_fa_args_init(ctypes.cast(storage, ctypes.c_void_p), len(storage)))

    def launch_args(
        self,
        storage: ctypes.Array,
        *,
        handle: int,
        kernel_name: str,
        block_dim: int,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        mask_ptr: int,
        o_ptr: int,
        l_ptr: int,
        stream_ptr: int,
    ) -> int:
        return int(
            self._lib.qwen4_fa_launch_mask_args(
                ctypes.cast(storage, ctypes.c_void_p),
                len(storage),
                ctypes.c_void_p(handle),
                kernel_name.encode("utf-8"),
                ctypes.c_uint32(block_dim),
                ctypes.c_void_p(q_ptr),
                ctypes.c_void_p(k_ptr),
                ctypes.c_void_p(v_ptr),
                ctypes.c_void_p(mask_ptr),
                ctypes.c_void_p(o_ptr),
                ctypes.c_void_p(l_ptr),
                ctypes.c_void_p(stream_ptr),
            )
        )

    def release(self, handle: int) -> None:
        self._lib.qwen4_fa_release(ctypes.c_void_p(handle))


class _NPUHost:
    """Queries torch_npu only inside MaskedFA calls (never at import)."""

    def current_device(self) -> int:
        return int(torch.npu.current_device())

    def current_stream_ptr(self, device: torch.device) -> int:
        return int(torch.npu.current_stream(device).npu_stream)

    def tensor_format(self, tensor: torch.Tensor) -> int:
        import torch_npu

        return int(torch_npu.get_npu_format(tensor))

    def is_contiguous(self, tensor: torch.Tensor) -> bool:
        return bool(tensor.is_contiguous())


class _Workspace:
    """Fixed-address packed buffers owned by one ``MaskedFA`` object."""

    def __init__(self, device: torch.device, heads: int) -> None:
        self.device = device
        self.heads = heads
        self.q_nz = torch.zeros(1, heads, FA_D // 16, 1, 16, 16, dtype=torch.float16, device=device)
        # NZ order is [B, H, D/16, N/16, 16, 16] (D chunks before N chunks).
        self.k_nz = torch.zeros(1, heads, FA_D // 16, FA_N // 16, 16, 16, dtype=torch.float16, device=device)
        self.v_nz = torch.zeros(1, heads, FA_D // 16, FA_N // 16, 16, 16, dtype=torch.float16, device=device)
        self.o_nz = torch.zeros(1, heads, FA_D // 16, 1, 16, 16, dtype=torch.float16, device=device)
        self.l = torch.zeros(1, heads, FA_NQ, dtype=torch.float32, device=device)
        self.mask_nz = torch.ones(1, FA_N // 16, FA_NQ, 16, dtype=torch.float16, device=device)

    def buffers(self):
        return self.q_nz, self.k_nz, self.v_nz, self.mask_nz, self.o_nz, self.l

    def pack(self, q, k, v, masked, scale):
        self.q_nz.copy_(pack_q(q, scale))
        pack_kv_fixed(k, self.heads, self.k_nz)
        pack_kv_fixed(v, self.heads, self.v_nz)
        pack_into_mask(masked, self.mask_nz)


class MaskedFA:
    """Explicit loader/caller for the locally built masked TBE kernel.

    ``directory`` must contain ``libqwen4_fa.so`` and the masked object and
    metadata produced by ``native/masked_fa/build_kernel.py`` for ``heads``.
    Construction validates the directory and loads the DSO and kernel; import
    does not.  The object never changes the current device or stream.
    """

    def __init__(self, directory: str | Path, heads: int, device: torch.device) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.heads = int(heads)
        if self.heads not in SUPPORTED_HEADS:
            raise ValueError(f"heads must be one of {SUPPORTED_HEADS}, got {heads!r}")
        self.device = _npu_device(device)
        self._device_key = _device_key(self.device)
        if self._device_key[0] != "npu":
            raise ValueError(f"MaskedFA needs an npu device, got {device!r}")
        self._host = _NPUHost()
        if self._host.current_device() != self._device_key[1]:
            raise KernelLayoutError("Select the kernel's NPU before initialization")
        self._stream = self._host.current_stream_ptr(self.device)
        self.kv_heads = self.heads // 2
        self._key = kernel_key(self.heads, masked=True)
        self._obj_path = self.directory / (self._key + ".o")
        self._meta_path = self.directory / (self._key + ".json")
        self.info = self._validate_directory()
        self._lib = _Launcher(self.directory / LIB_NAME)
        rc = self._lib.init()
        if rc != 0:
            raise Fa910aUnavailable(f"qwen4_fa_init failed: {rc}")
        self._workspace = _Workspace(self.device, self.heads)
        self._arg_storage = self._new_args()
        self._handle = self._lib.register(self._obj_path, self.info.kernel_name)

    def close(self):
        if self._handle is not None:
            self._lib.release(self._handle)
            self._handle = None

    def _new_args(self):
        nbytes = self._lib.args_bytes()
        if not 0 < nbytes <= 4096:
            raise Fa910aUnavailable("launcher reported an invalid graph argument block size")
        storage = (ctypes.c_ubyte * nbytes)()
        rc = self._lib.args_init(storage)
        if rc != 0:
            raise Fa910aUnavailable(f"qwen4_fa_args_init failed: {rc}")
        return storage

    def _validate_directory(self) -> KernelInfo:
        if not self.directory.is_dir():
            raise Fa910aUnavailable(f"trusted FA build directory not found: {self.directory}")
        if not self._obj_path.is_file():
            raise Fa910aUnavailable(
                f"missing masked kernel object {self._obj_path}. Build it locally with "
                f"`python native/masked_fa/build_kernel.py --heads {self.heads} "
                f"--ref-pkg /path/to/trusted_tbe --out-dir {self.directory}`."
            )
        meta = _load_meta_file(self._meta_path, self._key)
        size = self._obj_path.stat().st_size
        if size <= 0:
            raise Fa910aUnavailable(f"masked kernel object {self._obj_path} is empty")
        return KernelInfo(
            path=self._obj_path,
            meta_path=self._meta_path,
            kernel_name=meta["kernelName"],
            block_dim=int(meta["blockDim"]),
            size=size,
            sha256=_sha256_file(self._obj_path),
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        masked: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        if self._handle is None:
            raise RuntimeError("Closed masked attention kernel")
        schedule = validate_layout(
            q,
            k,
            v,
            masked,
            scale,
            heads=self.heads,
            expected_device_key=self._device_key,
            current_device=self._host.current_device(),
            format_of=self._host.tensor_format,
            contiguity_of=self._host.is_contiguous,
        )
        if self._host.current_stream_ptr(self.device) != self._stream:
            raise RuntimeError("MaskedFA execution stream changed")
        ws = self._workspace
        ws.pack(q, k, v, masked, schedule["scale"])
        self._launch(ws, self._arg_storage, self._stream)
        return unpack_output(ws.o_nz, schedule["T"]).clone()

    def _launch(self, ws, storage, stream):
        ptrs = tuple(t.data_ptr() for t in ws.buffers())
        rc = self._lib.launch_args(
            storage,
            handle=self._handle,
            kernel_name=self.info.kernel_name,
            block_dim=self.info.block_dim,
            q_ptr=ptrs[0],
            k_ptr=ptrs[1],
            v_ptr=ptrs[2],
            mask_ptr=ptrs[3],
            o_ptr=ptrs[4],
            l_ptr=ptrs[5],
            stream_ptr=stream,
        )
        if rc != 0:
            raise RuntimeError(f"qwen4_fa_launch_mask_args(heads={self.heads}) failed: {rc}")


__all__ = [
    "FA_BC",
    "FA_BR",
    "FA_D",
    "FA_N",
    "FA_NQ",
    "Fa910aUnavailable",
    "KernelInfo",
    "KernelLayoutError",
    "MaskedFA",
    "pack_into_mask",
    "pack_kv",
    "pack_kv_fixed",
    "pack_mask",
    "pack_q",
    "unpack_output",
    "validate_layout",
]
