# SPDX-License-Identifier: Apache-2.0
"""Opt-in local short-row FP16 projection. No quantization or vLLM patch on import."""

import ctypes as ct
import threading
from functools import cache
from pathlib import Path

import torch


_REGISTER = threading.Lock()


def pack(weight):
    """Make B tiles [n//16,k//16,n%16,k%16] for an untransposed L0B load."""
    if weight.device.type != "cpu" or weight.dtype != torch.float16 or weight.ndim != 2:
        raise ValueError("Expected a CPU FP16 weight, not storage reinterpreted as half")
    n, k = weight.shape
    if k not in (2048, 8192) or not 16 <= n <= 1536 or n % 16 or not torch.isfinite(weight).all():
        raise ValueError("Expected finite short-projection weights with supported K and aligned N")
    return weight.detach().reshape(n // 16, 16, k // 16, 16).transpose(1, 2).contiguous()


def exact_hc_weight(weight):
    """HC has 260 live BF16 rows. Do not narrow any of them unless lossless."""
    if weight.device.type != "cpu" or weight.dtype != torch.bfloat16 or weight.shape != (272, 8192):
        raise ValueError("Expected a merged CPU BF16 HC weight")
    active = weight[:260].detach().float()
    half = active.half()
    if not torch.isfinite(active).all() or not torch.equal(half.float(), active):
        raise ValueError("Cannot represent all live HC values exactly as FP16")
    return torch.nn.functional.pad(half, (0, 0, 0, 12))


def scaled_hc_weight(weight):
    """Use the smallest nonnegative shift making every live value normal in FP16.

    Reject the site if any row fails. Never read alignment padding or clip a
    coefficient. The inverse is applied to the FP32 accumulator, not FP16.
    """
    if weight.device.type != "cpu" or weight.dtype != torch.bfloat16 or weight.shape != (272, 8192):
        raise ValueError("Expected a merged CPU BF16 HC weight")
    source = weight[:260].detach().float()
    if not torch.isfinite(source).all():
        raise ValueError("Non-finite HC coefficients")
    magnitude = source.abs()
    smallest = magnitude.masked_fill(magnitude == 0, float("inf")).amin(1)
    # frexp(2**-14) = (0.5, -13). All-zero rows require no scaling.
    smallest.masked_fill_(smallest.isinf(), 1.0)
    shift = (-13 - torch.frexp(smallest).exponent).clamp_min(0)
    if shift.max() > 24:
        raise ValueError("HC scaling beyond the supported exponent range")
    scaled = torch.ldexp(source, shift[:, None]).half()
    inverse = torch.ldexp(torch.ones_like(smallest), -shift)
    restored = scaled.float() * inverse[:, None]
    if (
        not torch.isfinite(scaled).all()
        or ((source != 0) & (scaled.abs() < torch.finfo(torch.float16).tiny)).any()
        or not torch.equal(restored.view(torch.int32), source.view(torch.int32))
    ):
        raise ValueError("HC row cannot be scaled losslessly to normal FP16")
    return (
        torch.nn.functional.pad(scaled, (0, 0, 0, 12)),
        torch.nn.functional.pad(inverse, (0, 12), value=1.0),
        shift,
    )


@cache
def _load(path):
    lib = ct.CDLL(str(path))
    lib.short_init.argtypes = []
    lib.short_init.restype = ct.c_int
    lib.short_run.argtypes = [ct.c_uint32, ct.c_uint32, *([ct.c_void_p] * 6)]
    lib.short_run.restype = ct.c_int
    rc = lib.short_init()
    if rc:
        raise RuntimeError(f"Short FP16 projection registration failed: {rc}")
    return lib


class ShortProjection:
    """Private eager scratch on one selected 910A stream; output is FP32."""

    def __init__(self, weight, library, device):
        import torch_npu

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index != torch.npu.current_device():
            raise ValueError("Select the target NPU first")
        if torch_npu.npu.get_soc_version() != 102:
            raise ValueError("Short projection requires 910A")
        w = pack(weight)
        self.n, self.k = weight.shape
        self.stream = torch.npu.current_stream(self.device)
        self.weight = w.to(self.device)
        self.az = torch.zeros((self.k // 16, 16, 16), dtype=torch.float16, device=self.device)
        self.params = {}
        with _REGISTER:
            self.lib = _load(Path(library).resolve(strict=True))

    def __call__(self, x):
        import torch_npu

        if (
            x.ndim != 2
            or x.device != self.device
            or x.dtype != torch.float16
            or x.shape[1] != self.k
            or not 1 <= len(x) <= 16
            or torch_npu.get_npu_format(x) not in (0, 2)
        ):
            raise ValueError("Expected 1..16 dense FP16 rows on the selected device")
        if (
            torch.npu.current_device() != self.device.index
            or torch.npu.current_stream(self.device) != self.stream
            or torch.npu.is_current_stream_capturing()
        ):
            raise RuntimeError("Short projection is single-stream and eager-only")
        rows = len(x)
        if rows not in self.params:
            self.params[rows] = torch.tensor([rows, self.k, self.n], device=self.device, dtype=torch.int32)
        x = x.contiguous()
        if x.data_ptr() % 32:
            x = x.clone()
        out = torch.empty((rows, self.n), device=self.device, dtype=torch.float32)
        # Direct rt launches bypass the PyTorch host queue. Do not let the
        # scratch buffers outlive their stream or overlap another producer.
        self.stream.synchronize()
        args = (x, self.az, self.weight, out, self.params[rows])
        rc = self.lib.short_run(rows, self.n // 16, *(t.data_ptr() for t in args), self.stream.npu_stream)
        if rc:
            raise RuntimeError(f"Short FP16 projection launch failed: {rc}")
        return out
