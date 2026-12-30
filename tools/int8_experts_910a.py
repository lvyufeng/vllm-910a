# SPDX-License-Identifier: Apache-2.0
"""Pack local FP16 routed experts into the 910A INT8 MoE kernel layouts.

For the dav-c100 kernels, gate/up is ``[E, I/16, H/32, 2, 16, 32]`` with each 16-channel gate
group interleaved with its up group, and down is
``[E, H/256, I/32, 16, 16, 32]``.  Scales follow ``tools/int8_head_910a.py``:
one FP16 scale per output row, quantized against the unrounded FP32 scale.
"""

import ctypes
import threading
from functools import cache
from pathlib import Path

import torch

_E = 256
_H = 2048
_I = (64, 128)
_CHUNK_ROWS = 1024
_REGISTER = threading.Lock()


def _quantize_rows(rows):
    """Quantize [R, K] FP16 output rows to int8 with FP16 per-row scales."""
    values = rows.detach().float()
    absmax = values.abs().amax(-1)
    if not torch.isfinite(absmax).all():
        raise ValueError("non-finite output weights")
    scale = absmax.clamp_min(1e-8) / 127
    scales = scale.to(torch.float16)
    if ((scales == 0) & (absmax != 0)).any():
        raise ValueError("FP16 scale underflow")
    quantized = (values / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
    return quantized, scales


def _validate(w13, w2, exact):
    if not isinstance(w13, torch.Tensor) or not isinstance(w2, torch.Tensor):
        raise ValueError("expected CPU FP16 expert weights")
    if w13.device.type != "cpu" or w2.device.type != "cpu":
        raise ValueError("expected CPU FP16 expert weights")
    if w13.dtype != torch.float16 or w2.dtype != torch.float16:
        raise ValueError("expected CPU FP16 expert weights")
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected [E,2I,H] and [E,H,I] expert weights")
    experts, two_i, hidden = w13.shape
    if two_i % 2:
        raise ValueError(f"incompatible expert shapes {tuple(w13.shape)} and {tuple(w2.shape)}")
    intermediate = two_i // 2
    if w2.shape != (experts, hidden, intermediate):
        raise ValueError(f"incompatible expert shapes {tuple(w13.shape)} and {tuple(w2.shape)}")
    if exact and (experts != _E or hidden != _H or intermediate not in _I):
        raise ValueError(f"unsupported Qwen4 local expert shape {tuple(w13.shape)} / {tuple(w2.shape)}")
    if not exact and not (0 < experts <= _E and 0 < hidden <= _H and hidden % 256 == 0 and intermediate in _I):
        raise ValueError(f"unsupported expert geometry {tuple(w13.shape)} / {tuple(w2.shape)}")
    return experts, intermediate, hidden


def pack_experts(w13, w2, chunk_rows=_CHUNK_ROWS):
    """Pack local Qwen4 FP16 experts into INT8 kernel layouts on CPU.

    ``w13`` is ``[E, 2I, H]`` (gate rows followed by up rows) and ``w2`` is
    ``[E, H, I]``; real local shards use ``E=256, H=2048, I in {64, 128}``.
    Returns contiguous ``(gate_up_packed, gate_up_scales_packed, down_packed,
    down_scales)`` on CPU.  Rows are quantized in ``chunk_rows`` slices so the
    temporary FP32 tile stays bounded; ``chunk_rows`` must be a multiple of 16.
    """
    if not isinstance(chunk_rows, int) or chunk_rows < 16 or chunk_rows % 16:
        raise ValueError("chunk_rows must be a positive multiple of 16")
    experts, intermediate, hidden = _validate(w13, w2, exact=True)
    return _pack(w13, w2, experts, intermediate, hidden, chunk_rows)


def _pack(w13, w2, experts, intermediate, hidden, chunk_rows):
    groups_gu = intermediate // 16
    k_blocks_h = hidden // 32
    groups_dn = hidden // 256
    k_blocks_i = intermediate // 32
    gate_up = w13.new_empty((experts, groups_gu, k_blocks_h, 2, 16, 32), dtype=torch.int8)
    gate_up_scales = w13.new_empty((experts, groups_gu, 32))
    down = w2.new_empty((experts, groups_dn, k_blocks_i, 16, 16, 32), dtype=torch.int8)
    down_scales = w2.new_empty((experts, hidden))

    for e in range(experts):
        source = w13[e]
        for part in (0, 1):
            for start in range(0, intermediate, chunk_rows):
                end = min(start + chunk_rows, intermediate)
                q, scales = _quantize_rows(source[part * intermediate + start : part * intermediate + end])
                blocks = (end - start) // 16
                group = start // 16
                gate_up[e, group : group + blocks, :, part] = q.reshape(blocks, 16, k_blocks_h, 32).permute(
                    0, 2, 1, 3
                )
                gate_up_scales[e, group : group + blocks, 16 * part : 16 * (part + 1)] = scales.reshape(blocks, 16)

        source = w2[e]
        for start in range(0, hidden, chunk_rows):
            end = min(start + chunk_rows, hidden)
            q, scales = _quantize_rows(source[start:end])
            down_scales[e, start:end] = scales
            blocks = (end - start) // 16
            q = q.reshape(blocks, 16, k_blocks_i, 32)
            first = start // 16
            # Copy whole 256-row groups at once, including chunks that cross a
            # group boundary. Avoid 32,768 tiny Python copies per layer.
            offset = 0
            while offset < blocks:
                group, row = divmod(first + offset, 16)
                n = min(16 - row, blocks - offset)
                down[e, group, :, row : row + n] = q[offset : offset + n].permute(2, 0, 1, 3)
                offset += n

    return gate_up, gate_up_scales, down, down_scales


def _pack_small(w13, w2, chunk_rows=_CHUNK_ROWS):
    """Private entry point that accepts small E/H for cheap layout tests."""
    if not isinstance(chunk_rows, int) or chunk_rows < 16 or chunk_rows % 16:
        raise ValueError("chunk_rows must be a positive multiple of 16")
    experts, intermediate, hidden = _validate(w13, w2, exact=False)
    return _pack(w13, w2, experts, intermediate, hidden, chunk_rows)


@cache
def _library(path):
    lib = ctypes.CDLL(str(path))
    lib.moe_init.argtypes = []
    lib.moe_init.restype = ctypes.c_int
    lib.moe_run.argtypes = [ctypes.c_uint32, ctypes.c_uint32, *([ctypes.c_void_p] * 18)]
    lib.moe_run.restype = ctypes.c_int
    rc = lib.moe_init()
    if rc:
        raise RuntimeError(f"INT8 expert registration failed: {rc}")
    return lib


def _check_routes(x, weights, ids, device):
    if x.ndim != 2 or x.shape[1] != _H or x.dtype != torch.float16:
        raise ValueError("expected [T,2048] FP16 activations")
    if any(t.device != device for t in (x, ids, weights)):
        raise ValueError("all expert inputs must be on the same device")
    if ids.shape != (len(x), 8) or weights.shape != ids.shape:
        raise ValueError("expected [T,8] routing IDs and weights")
    if ids.dtype not in (torch.int32, torch.int64) or weights.dtype not in (torch.float16, torch.float32):
        raise ValueError("expected integer expert IDs and FP16/FP32 routing weights")
    # Check before narrowing; arbitrary IDs would be raw GM addresses in the kernels.
    host_ids = ids.detach().cpu()
    if ((host_ids < 0) | (host_ids >= _E)).any():
        raise ValueError("expert ID outside [0, 256)")
    if not torch.isfinite(weights.detach().cpu().half()).all():
        raise ValueError("non-finite FP16 routing weights")


def _dense(t):
    import torch_npu

    if torch_npu.get_npu_format(t) not in (0, 2):
        raise ValueError("expected a dense base storage format")
    value = t.contiguous()
    return value.clone() if value.data_ptr() % 32 else value


class Int8Experts:
    """One trusted local weight shard. Not reentrant; eager on the original stream only."""

    def __init__(self, w13, w2, library, device):
        import torch_npu

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index != torch.npu.current_device():
            raise ValueError("select the target NPU before registering the routed experts")
        if torch_npu.npu.get_soc_version() != 102 or torch.npu.is_current_stream_capturing():
            raise RuntimeError("the INT8 routed experts require an eager Ascend 910A worker")
        self.stream = torch.npu.current_stream(self.device)
        self.packed = tuple(_dense(t.to(self.device)) for t in pack_experts(w13, w2))
        self.width = i = w2.shape[-1]
        self.xz = torch.zeros((16, _H // 32, 16, 32), device=self.device, dtype=torch.int8)
        self.sx = torch.zeros((16, 8), device=self.device, dtype=torch.float32)
        self.act = torch.empty((128, i), device=self.device, dtype=torch.float16)
        self.az = torch.zeros((128, i // 32, 16, 32), device=self.device, dtype=torch.int8)
        self.sa = torch.zeros((128, 8), device=self.device, dtype=torch.float32)
        self.params = {}
        with _REGISTER:
            self.lib = _library(Path(library).resolve(strict=True))

    def __call__(self, x, topk_weights, topk_ids):
        if torch.npu.current_device() != self.device.index or torch.npu.current_stream(self.device) != self.stream:
            raise RuntimeError("INT8 expert buffers must stay on their original stream")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("the INT8 routed experts are eager-only")
        _check_routes(x, topk_weights, topk_ids, self.device)
        if not len(x):
            return torch.empty_like(x)
        x, ids, weights = _dense(x), _dense(topk_ids.int()), _dense(topk_weights.half())
        out = torch.empty(x.shape, device=self.device, dtype=torch.float16)
        for start in range(0, len(x), 16):
            self._chunk(x[start : start + 16], ids[start : start + 16], weights[start : start + 16], out[start:])
        return out

    def _chunk(self, x, ids, weights, out):
        n, i = len(x), self.width
        if n not in self.params:
            self.params[n] = tuple(
                torch.tensor(values, dtype=torch.int32, device=self.device)
                for values in ([n, _H], [n, 8, i, _H, i // 16, 4], [n * 8, i], [n, 8, i, _H, 0])
            )
        scratch = self.xz, self.sx, self.act, self.az, self.sa
        tensors = x, ids, weights, *self.packed, *scratch, out, *self.params[n]
        # CANN does not participate in torch_npu's asynchronous host queue.
        self.stream.synchronize()
        rc = self.lib.moe_run(n, i, *(t.data_ptr() for t in tensors), self.stream.npu_stream)
        if rc:
            raise RuntimeError(f"INT8 routed expert launch failed: {rc}")


class _RoutedCall:
    """Replace only local expert computation on a private method instance."""

    def __init__(self, layer, op, result_type, pair):
        self.layer = layer
        self.op = op
        self.result_type = result_type
        self.reference = layer.quant_method.apply if pair else None
        self.rows = 0
        self.min_cosine = 1.0
        self.max_abs = 0.0

    def __call__(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if layer is not self.layer or shared_experts is not None or shared_experts_input is not None:
            raise RuntimeError("expected only the target layer's routed contribution")
        if getattr(layer, "_ascend_moe_lora_context", None) is not None:
            raise RuntimeError("INT8 routed experts cannot run with LoRA")
        routed = self.op(x, topk_weights, topk_ids)
        if self.reference is not None and len(x):
            ref = self.reference(layer, x, topk_weights, topk_ids, None, None).routed_out
            a, b = ref.detach().cpu().float(), routed.detach().cpu().float()
            if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("invalid paired expert outputs")
            cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1)
            self.min_cosine = min(self.min_cosine, float(torch.where((a == b).all(-1), 1.0, cosine).min()))
            self.max_abs = max(self.max_abs, float((a - b).abs().max()))
        self.rows += len(x)
        return self.result_type(routed_out=routed, expert_tokens=None)


def _check_layer(layer, method_type, tp=8):
    if type(tp) is not int or tp not in (4, 8):
        raise ValueError("Expected TP4 or TP8 expert weights")
    if layer is None or type(layer.quant_method) is not method_type or "apply" in vars(layer.quant_method):
        raise ValueError("expected an unmodified Ascend unquantized expert method")
    if (
        layer.moe_config.num_experts != _E
        or layer.moe_config.has_bias
        or layer.use_ep
        or layer.apply_router_weight_on_input
        or layer.router.eplb_state is not None
        or getattr(layer, "mix_placement", False)
        or getattr(layer, "swigluoai_uninterleave", False)
        or getattr(layer.activation, "value", layer.activation) != "silu"
    ):
        raise ValueError("requires bias-free TP-only SiLU experts without EPLB or shared routing")
    gu, down = layer.w13_weight, layer.w2_weight
    width = 512 // tp
    if (
        gu.shape != (_E, 2 * width, _H)
        or down.shape != (_E, _H, width)
        or gu.device != down.device
        or gu.dtype != torch.float16
        or down.dtype != torch.float16
    ):
        raise ValueError(f"expected TP{tp} FP16 expert shards, got {gu.shape} and {down.shape}")


def install_experts(model, library, pair):
    """Prepare all shards before installing any override. Keep FP16 parameters."""
    from qwen4_trace import _dispatch_owner
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod, FusedExpertsResult

    layers = [_dispatch_owner(block.mlp) for block in model.model.layers]
    for layer in layers:
        _check_layer(layer, AscendUnquantizedFusedMoEMethod)
    if len(layers) != 40 or len({id(layer.quant_method) for layer in layers}) != 40:
        raise ValueError("expected 40 distinct target expert methods")
    calls = []
    for layer in layers:
        gu, down = layer.w13_weight.detach(), layer.w2_weight.detach()
        op = Int8Experts(gu.cpu(), down.cpu(), library, gu.device)
        calls.append(_RoutedCall(layer, op, FusedExpertsResult, pair))
    for call in calls:
        call.layer.quant_method.apply = call
    return calls
