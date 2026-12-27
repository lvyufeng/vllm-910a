# SPDX-License-Identifier: Apache-2.0
"""Opt-in eager INT8 projection on one local FP16 Qwen4 vocabulary shard.

Keep torch_npu in charge of the device and stream. No loading, monkeypatching
or compilation at import time. The native bridge is not a graph capture ABI.
"""

import ctypes
import threading
from functools import cache
from pathlib import Path

import torch

_REGISTER = threading.Lock()


def pack_weight(weight, chunk_rows=4096):
    """Pack [V,H] into [V/32,H/32,2,16,32] on CPU, with one scale per row."""
    if weight.device.type != "cpu" or weight.dtype != torch.float16 or weight.ndim != 2:
        raise ValueError("expected a CPU FP16 matrix")
    vocab, hidden = weight.shape
    if not (0 < vocab <= 248320 and vocab % 32 == 0 and 0 < hidden <= 2048 and hidden % 32 == 0):
        raise ValueError(f"unsupported INT8 head shape {tuple(weight.shape)}")
    if chunk_rows < 32 or chunk_rows % 32:
        raise ValueError("chunk_rows must be a positive multiple of 32")
    packed = torch.empty((vocab // 32, hidden // 32, 2, 16, 32), dtype=torch.int8, device="cpu")
    scales = torch.empty(vocab, dtype=torch.float16, device="cpu")
    for start in range(0, vocab, chunk_rows):
        end = min(start + chunk_rows, vocab)
        rows = weight[start:end].detach().float()
        absmax = rows.abs().amax(-1)
        if not torch.isfinite(absmax).all():
            raise ValueError("non-finite output weights")
        scale = absmax.clamp_min(1e-8) / 127
        scales[start:end] = scale
        if ((scales[start:end] == 0) & (absmax != 0)).any():
            raise ValueError("FP16 scale underflow")
        q = (rows / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
        packed[start // 32 : end // 32].copy_(q.reshape(-1, 2, 16, hidden // 32, 32).permute(0, 3, 1, 2, 4))
    return packed, scales


@cache
def _library(path):
    lib = ctypes.CDLL(str(path))
    lib.head_init.argtypes = []
    lib.head_init.restype = ctypes.c_int
    lib.head_run.argtypes = [ctypes.c_uint32, *([ctypes.c_void_p] * 9)]
    lib.head_run.restype = ctypes.c_int
    rc = lib.head_init()
    if rc:
        raise RuntimeError(f"INT8 head kernel registration failed: {rc}")
    return lib


class Int8Head:
    """Single-worker, single-stream projection. The caller owns the FP16 fallback."""

    def __init__(self, weight, library, device):
        import torch_npu

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index != torch.npu.current_device():
            raise ValueError("select the target NPU before registering the output head")
        if torch_npu.npu.get_soc_version() != 102:
            raise RuntimeError("this head requires an Ascend 910A")
        packed, scales = pack_weight(weight)
        self.vocab, self.hidden = weight.shape
        self.stream = torch.npu.current_stream(self.device)
        self.weight, self.scales = packed.to(self.device), scales.to(self.device)
        self.az = torch.zeros((self.hidden // 32, 16, 32), device=self.device, dtype=torch.int8)
        self.sx = torch.zeros((16, 8), device=self.device, dtype=torch.float32)
        self.params = {}
        with _REGISTER:
            self.lib = _library(Path(library).resolve(strict=True))

    def __call__(self, x):
        import torch_npu

        if x.ndim != 2 or x.shape[1] != self.hidden or x.dtype != torch.float16 or x.device != self.device:
            raise ValueError("INT8 projection expects local [T,H] FP16 activations")
        if torch.npu.current_device() != self.device.index or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("INT8 scratch buffers must stay on their original stream")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("the INT8 head is eager-only")
        if torch_npu.get_npu_format(x) not in (0, 2):
            raise ValueError("INT8 input must have a dense base storage format")
        if not x.numel():
            return torch.empty((0, self.vocab), dtype=torch.float32, device=self.device)
        if len(x) > 16:
            return torch.cat([self(part) for part in x.split(16)])
        x = x.contiguous()
        if x.data_ptr() % 32:
            x = x.clone()
        rows = len(x)
        out = torch.empty((rows, self.vocab), device=self.device, dtype=torch.float32)
        if rows not in self.params:
            self.params[rows] = tuple(
                torch.tensor(values, dtype=torch.int32, device=self.device)
                for values in ([rows, self.hidden], [rows, self.vocab, self.hidden, self.hidden // 32, 64])
            )
        # Direct CANN calls bypass the torch_npu host queue. Drain pending
        # producers before handing their device addresses to the eager bridge.
        self.stream.synchronize()
        tensors = (x, self.az, self.sx, self.weight, self.scales, out, *self.params[rows])
        rc = self.lib.head_run(rows, *(t.data_ptr() for t in tensors), self.stream.npu_stream)
        if rc:
            raise RuntimeError(f"INT8 head launch failed: {rc}")
        return out


class _Projection:
    def __init__(self, head, op):
        self.head, self.op = head, op
        self.rows = 0

    def __call__(self, head, hidden, head_dtype):
        if head is not self.head:
            raise RuntimeError("the target projection must not be used for another head")
        result = self.op(hidden)
        self.rows += len(hidden)
        return result


def install_projection(model, library, tp):
    """Replace only the local projection, retaining FP16 weights for diagnostics."""
    head, processor = model.lm_head, model.logits_processor
    if not hasattr(processor, "projection_hook") or processor.projection_hook is not None:
        raise ValueError(f"expected a free Ascend projection hook, got {type(processor)}")
    if getattr(head, "projection_hook", None) is not None or getattr(head, "bias", None) is not None:
        raise ValueError("expected a bias-free head without a custom projection")
    w = head.weight.detach()
    if tp not in (4, 8) or head.tp_size != tp or tuple(w.shape) != (248320 // tp, 2048):
        raise ValueError(f"unexpected Qwen4 local head: tp={head.tp_size}, shape={tuple(w.shape)}")
    op = Int8Head(w.cpu(), library, w.device)
    processor.projection_hook = hook = _Projection(head, op)
    return hook
