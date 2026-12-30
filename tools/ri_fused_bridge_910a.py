# SPDX-License-Identifier: Apache-2.0
"""Record the v2 fused HC combine immediately after the bridge's private TP sum.

Outside the 1/2-row bridge, use the ordinary synchronized fused HC runtime.
The reference uses a second set of eager workspaces, not the graph's scale,
padded injection, launch descriptor or output buffers.
"""

import ctypes as ct
import os
import struct
from functools import partial

import torch

if __package__:
    from . import ri_bridge_910a as bridge
else:
    import ri_bridge_910a as bridge


def runtimes(fused, path, verify):
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Fused HC bridge requires TASK_QUEUE_ENABLE=0")
    with fused._LOCK:
        resolved = fused._resolve_library(path)
        lib = fused._load_library(resolved)
        if not hasattr(lib, "hc_bridge_bytes") or not hasattr(lib, "hc_bridge_record_v2"):
            raise RuntimeError("Rebuild the HC library with the v2 bridge recording ABI")
        lib.hc_bridge_bytes.argtypes = []
        lib.hc_bridge_bytes.restype = ct.c_size_t
        lib.hc_bridge_record_v2.argtypes = [
            ct.c_void_p,
            ct.c_size_t,
            ct.c_uint32,
            ct.POINTER(ct.c_void_p),
            ct.c_size_t,
            ct.c_void_p,
        ]
        lib.hc_bridge_record_v2.restype = ct.c_int
        # Even performance runs check the first replay of each graph against
        # both the synchronized fused kernel and the original FP16 operation.
        return (
            fused._Runtime(resolved, verify, True, library=lib),
            fused._Runtime(resolved, True, True, library=lib),
        )


class FusedRegion(bridge._Region):
    def __init__(self, hc, reduce, receiver, states, *, oracle):
        super().__init__(hc, reduce, receiver, states)
        self.oracle = oracle
        self.n = n = len(states)
        if (
            n not in (1, 2)
            or states.shape != (n, 2048)
            or states.dtype != torch.float16
            or self.layout[2] != 4
            or self.weight.shape != (8192,)
            or not self.weight.is_floating_point()
            or self.weight.device != self.device
        ):
            raise ValueError("Expected 1/2 rows of a four-stream FP16 HC bridge")
        # The native kernel reads 16 injection lanes even with only one row.
        # Stage the actual, often strided, logits directly into the valid prefix.
        self.padded = states.new_zeros(16)
        local, hidden, _ = self.inputs
        self.inputs = local, hidden, self.padded[: n * 4].view(n, 4)
        self.scale = states.new_empty(8192, dtype=torch.float32)
        eps_bits = struct.unpack("<i", struct.pack("<f", self.layout[1]))[0]
        self.params = torch.tensor([n, 4, 2048, 1, 16, eps_bits], dtype=torch.int32, device=self.device)
        self.operands = self.buffers()
        if any(t.data_ptr() % 32 or not t.is_contiguous() for t in self.operands):
            raise ValueError("Expected aligned dense native HC buffers")
        if self.device.type == "npu":
            import torch_npu

            if any(torch_npu.get_npu_format(t) not in (0, 2) for t in self.operands):
                raise ValueError("Native HC bridge requires base-format operand storage")
        self.addresses = tuple(t.data_ptr() for t in self.operands)
        self.pointers = (ct.c_void_p * 7)(*self.addresses)
        size = oracle._lib.hc_bridge_bytes()
        if not 0 < size <= 4096:
            raise RuntimeError("Invalid native HC bridge descriptor size")
        self.warmup = ct.create_string_buffer(size)
        self.command = ct.create_string_buffer(size)

    def buffers(self):
        reduced, combined, normalized = self.outputs
        return self.inputs[1], reduced, self.padded, self.scale, combined, normalized, self.params

    def stage(self, receiver, *values):
        if any(
            saved is not current or current.data_ptr() != addr
            for saved, current, addr in zip(self.operands, self.buffers(), self.addresses, strict=True)
        ):
            raise RuntimeError("Native HC bridge storage changed after recording")
        super().stage(receiver, *values)

    def local_shard(self):
        return self.inputs[0]

    def compute(self):
        # The private sum and FP32 weight conversion are on the same stream as
        # the raw kernel. Do not borrow eager scratch or synchronize in capture.
        self.outputs[0].copy_(self.reduce(self.local_shard()))
        self.submit_hc(self)

    def submit_hc(self, region):
        """Record just the HC operation when the enclosing region owns the sum."""
        stream = torch.npu.current_stream(self.device).npu_stream
        capture = getattr(region, "capture_stream", None)
        if capture is not None and capture.npu_stream == region.execution.npu_stream:
            raise RuntimeError("HC recording stream must differ from the execution stream")
        if stream == region.execution.npu_stream:
            command = self.warmup
        elif capture is not None and stream == capture.npu_stream:
            command = self.command
        else:
            raise RuntimeError("Unexpected native HC bridge recording stream")
        self.scale.copy_(self.weight)
        rc = self.oracle._lib.hc_bridge_record_v2(command, ct.sizeof(command), self.n, self.pointers, 7, stream)
        if rc:
            raise RuntimeError(f"hc_bridge_record_v2 failed: {rc}")

    def reference(self, hidden, ref, injection):
        result = self.oracle.hc_combine_norm(hidden, ref, injection, self.weight, *self.layout[1:])
        if result is None:
            raise RuntimeError("Synchronized HC bridge reference skipped")
        return result


class FusedBridge(bridge.Bridge):
    """Own the single HC hook, dispatching all non-bridge calls to the same v2 DSO."""

    def __init__(self, *args, eager, oracle, **kwargs):
        super().__init__(*args, **kwargs)
        self.eager, self.oracle = eager, oracle
        self.attention = None
        self.region_type = partial(FusedRegion, oracle=oracle)

    def _dispatch(self, op, *args):
        self._pass_through()
        if self.attention is not None and (self.attention.ready is not None or self.attention.pending is not None):
            raise RuntimeError("Unexpected HC operation during attention replay")
        result = op(*args)
        if result is None:
            raise RuntimeError("Fused HC bridge does not allow eager fallback")
        return result

    def hc_combine_norm(self, *args):
        if self.attention is not None and self.attention.ready is not None:
            self._pass_through()
            return self.attention.consume(*args)
        if self.ready is None:
            return self._dispatch(self.eager.hc_combine_norm, *args)
        return super().hc_combine_norm(*args)

    def grouped_gemma_rmsnorm(self, *args):
        return self._dispatch(self.eager.grouped_gemma_rmsnorm, *args)

    def hc_gate_mix(self, *args):
        return self._dispatch(self.eager.hc_gate_mix, *args)

    def hc_combine(self, *args):
        return self._dispatch(self.eager.hc_combine, *args)

    def stats(self):
        totals = super().stats()
        outside, reference = self.eager.stats(), self.oracle.stats()
        for s in (outside, reference):
            if (
                not s["sync"]
                or s["fallbacks"]
                or s["errors"]
                or s["verify_mismatches"]
                or s["calls"] != s["attempts"]
            ):
                raise RuntimeError("Invalid fused HC dispatch coverage")
        if reference["calls"] != reference["verify_calls"] or reference["calls"] != self.checked:
            raise RuntimeError("Missing fused bridge comparison")
        totals.update(
            native_checked=reference["verify_calls"],
            eager_calls=outside["calls"],
            eager_checked=outside["verify_calls"],
            eager_gates=outside["gate_mean_calls"],
            bridge_fp16_max=reference["max_abs_error"],
            eager_fp16_max=outside["max_abs_error"],
        )
        return totals


def attach(stack, runner, verify, path):
    from vllm_ascend.models.qwen4_exp import fused_hc_910a

    eager, oracle = runtimes(fused_hc_910a, path, verify)
    return bridge.attach(stack, runner, verify, factory=partial(FusedBridge, eager=eager, oracle=oracle))
