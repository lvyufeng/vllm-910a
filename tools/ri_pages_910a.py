# SPDX-License-Identifier: Apache-2.0
"""Dynamic GDN page gather, recurrence and commit on one persistent ACL stream.

Only the addresses of the layer's base pools are recorded. Column numbers,
physical page IDs and the write permission are runtime device operands. The
first invocation of each graph runs read-only before publication, as does every
checked invocation. The vLLM worker still owns all page allocation and reuse.
"""

import ctypes as ct
import os
from contextlib import ExitStack
from functools import cache, partial
from pathlib import Path

import torch

if __package__:
    from .ri_decode_910a import _Region, _bitwise_equal, _record
else:
    from ri_decode_910a import _Region, _bitwise_equal, _record


@cache
def library(path):
    import torch_npu

    if torch_npu.npu.get_soc_version() != 102 or os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Page RI requires a 910A with TASK_QUEUE_ENABLE=0")
    lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    lib.gdn_pages_init.argtypes = []
    lib.gdn_pages_init.restype = ct.c_int
    lib.gdn_pages_bytes.argtypes = []
    lib.gdn_pages_bytes.restype = ct.c_size_t
    lib.gdn_pages_record.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_void_p]
    lib.gdn_pages_record.restype = ct.c_int
    rc = lib.gdn_pages_init()
    if rc:
        raise RuntimeError(f"gdn_pages_init failed: {rc}")
    return lib


def _layout(conv, ssm, width, heads):
    if (
        conv.ndim != 3
        or conv.shape[1:] not in ((3, width), (4, width), (width, 3), (width, 4))
        or conv.dtype != torch.float16
        or ssm.shape != (len(conv), heads, 128, 128)
        or ssm.dtype not in (torch.float16, torch.float32)
        or conv.device != ssm.device
        or not 1 < len(conv) < 2**31
    ):
        raise ValueError("Unexpected physical GDN cache shape or dtype")
    stride, words = [], []
    for pool in (conv, ssm):
        item = pool.element_size() // 2
        stride.append(pool.stride(0) * item)
        words.append(pool[0].numel() * item)
        if (
            not pool[0].is_contiguous()
            or not words[-1] <= stride[-1] < 2**31
            or stride[-1] % 16
            or pool.data_ptr() % 32
        ):
            raise ValueError("Expected aligned dense components in non-overlapping physical pages")
    # Conv and SSM commonly share a padded allocation. Accept separate planes
    # or disjoint components with the same physical stride, never overlapping.
    left, right = conv.data_ptr(), ssm.data_ptr()
    if left > right:
        raise_if_overlap = right + 2 * ((len(ssm) - 1) * stride[1] + words[1]) > left
    else:
        raise_if_overlap = left + 2 * ((len(conv) - 1) * stride[0] + words[0]) > right
    if raise_if_overlap and not (
        stride[0] == stride[1] and 2 * words[0] <= right - left <= 2 * (stride[0] - words[1])
    ):
        raise ValueError("Aliased or unsupported GDN cache placement")
    if conv.device.type == "npu":
        import torch_npu

        if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (conv, ssm)):
            raise ValueError("GDN page access requires dense base storage")
    return len(conv), *stride, *words


class _Transfer:
    def __init__(self, region, write):
        self.lib = region.lib
        self.buffer = ct.create_string_buffer(self.lib.gdn_pages_bytes())
        # A warm-up launch must not overwrite RI's descriptors or vice versa.
        self.warmup = ct.create_string_buffer(len(self.buffer))
        self.params = torch.tensor(
            (*region.layout, region.n, int(write), 0), dtype=torch.int32, device=region.device
        )
        tensors = (
            *region.pools,
            region.physical,
            region.updates if write else region.inputs[1],
            self.params,
            region.step,
        )
        self.pointers = (ct.c_void_p * 6)(*(t.data_ptr() for t in tensors))

    def __call__(self, region):
        stream = torch.npu.current_stream(region.device).npu_stream
        cmd = self.warmup if stream == region.execution.npu_stream else self.buffer
        rc = self.lib.gdn_pages_record(cmd, ct.sizeof(cmd), self.pointers, 6, stream)
        if rc:
            raise RuntimeError(f"gdn_pages_record failed: {rc}")


class _PagedRegion(_Region):
    def __init__(self, gdn, layer, x, b, a, lib, transfer):
        self.lib = lib
        self.pools = conv, state = tuple(layer.kv_cache)
        self.layout = _layout(conv, state, x.shape[1], b.shape[1])
        self.signatures = tuple(self.signature(t) for t in self.pools)
        self.n = len(x)
        self.physical = torch.empty_like(conv[0])
        self.wide = self.physical if conv.shape[2] == x.shape[1] else self.physical.T
        taps = gdn._conv_module(layer).weight
        super().__init__(gdn, layer, (self.wide[:3], state[0], x, b, a, taps, layer.A_log, layer.dt_bias))
        self.updates = state.new_empty((self.n, *state.shape[1:]))
        self.step = torch.zeros(8, dtype=torch.int32, device=self.device)
        self.ones = torch.ones_like(self.inputs[0], dtype=torch.int32)
        self.load, self.commit = transfer(self, False), transfer(self, True)

    @staticmethod
    def signature(t):
        return t.data_ptr(), t.shape, t.stride(), t.dtype, t.device

    def prepare(self, layer, slots, offset, x, b, a, publish):
        self.bind_stream()
        if self.signatures != tuple(self.signature(t) for t in layer.kv_cache):
            raise RuntimeError("GDN page storage or layout changed after recording")
        self.route(slots, offset, publish)
        values = (x, b, a, self.gdn._conv_module(layer).weight, layer.A_log, layer.dt_bias)
        for dst, src in zip(self.inputs[2:], values, strict=True):
            if src.shape != dst.shape or src.device != dst.device or src.dtype != dst.dtype:
                raise ValueError("GDN input layout changed after recording")
            dst.copy_(src)

    def route(self, slots, offset, publish):
        values = [slots[0], slots[1] if len(slots) == 2 else 0, offset, int(publish), 0, 0, 0, 0]
        self.step.copy_(torch.tensor(values, device="cpu", dtype=torch.int32))

    def compute(self):
        self._transition()
        self.commit(self)

    def _transition(self):
        self.load(self)
        if len(self.wide) == 4:
            # Conditions must be full-sized on dav-c100. Never read a scalar
            # into Python while recording the accepted-1 recovery decision.
            flags = torch.eq(self.ones, self.step[2:3])
            torch.where(flags, self.wide[1:], self.wide[:3], out=self.inputs[0])
        else:
            self.inputs[0].copy_(self.wide)
        super().compute()
        self.wide[: len(self.window)].copy_(self.window)
        for i, value in enumerate(self.states):
            self.updates[i].copy_(value)

    def checked_replay(self, replay, layer, slots, offset, x, b, a):
        conv, state = self.pools
        spec = len(slots) == 2
        previous = conv[slots[0]].clone()
        old = [state[i].clone() for i in slots]
        hist = previous if previous.shape[1] == x.shape[1] else previous.T
        for t in (self.out, self.window, *self.states, self.physical, self.updates, *self.inputs[:2]):
            t.fill_(float("nan"))
        replay()  # route[3] == 0: exercise the full read and compute without committing
        self.check(layer, hist if spec else hist[:3], old[offset], x, b, a, offset, spec)
        expected = previous.clone()
        dest = expected if expected.shape[1] == x.shape[1] else expected.T
        dest[: len(self.window)].copy_(self.window)
        result = self.out.clone()
        updates = [t.to(state.dtype).clone() for t in self.states]
        if not _bitwise_equal(expected, self.physical) or not _bitwise_equal(torch.stack(updates), self.updates):
            raise AssertionError("GDN state packing mismatch before page commit")
        try:
            self.route(slots, offset, True)
            replay()
            if not _bitwise_equal(self.out, result) or not _bitwise_equal(conv[slots[0]], expected):
                raise AssertionError("GDN output or window mismatch during publication")
            for i, slot in enumerate(slots):
                if not _bitwise_equal(state[slot], updates[i] if i < self.n else old[i]):
                    raise AssertionError("GDN column mismatch during publication")
        except BaseException:
            conv[slots[0]].copy_(previous)
            for i, slot in enumerate(slots):
                state[slot].copy_(old[i])
            raise


class PagedGdn:
    def __init__(self, gdn, lib, verify=False, *, record=_record, transfer=_Transfer):
        self.gdn, self.lib, self.verify = gdn, lib, verify
        self.record, self.transfer = record, transfer
        self.stack = ExitStack()
        self.graphs = {}
        self.calls = self.checked = self.rows = self.second_column = self.remaps = 0
        self.last = {}
        self.closed = False

    def _validate(self, layer, slots, offset, x, b, a):
        if self.closed or getattr(self.gdn, "_fused_ssm", None) is not None:
            raise RuntimeError("Inactive or conflicting GDN page replay")
        conv, state = layer.kv_cache
        n = len(x)
        tp = layer.tp_size
        if tp not in (4, 8) or len(slots) not in (1, 2) or not 1 <= n <= len(slots):
            raise ValueError("Expected a TP4/8 decode or k=1 verification step")
        width, heads = 8192 // tp, 32 // tp
        if (
            type(offset) is not int
            or not 0 <= offset < len(slots)
            or len(set(slots)) != len(slots)
            or any(type(s) is not int or not 0 < s < len(state) for s in slots)
            or (len(slots) == 2 and 4 not in conv.shape[1:])
        ):
            raise ValueError("Invalid physical GDN slots or recovery offset")
        module = self.gdn._conv_module(layer)
        if (
            x.device != state.device
            or x.shape != (n, width)
            or x.dtype != torch.float16
            or b.shape != (n, heads)
            or a.shape != b.shape
            or b.device != x.device
            or a.device != x.device
            or layer.num_k_heads != 16
            or layer.conv_kernel_size != 4
            or module.bias is not None
            or module.weight.numel() != width * 4
            or layer.A_log.numel() != heads
            or layer.dt_bias.numel() != heads
        ):
            raise ValueError("Invalid Qwen4 paged recurrence inputs")

    def __call__(self, layer, slots, offset, x, b, a):
        self._validate(layer, slots, offset, x, b, a)
        n = len(x)
        key = (id(layer), n)
        first = key not in self.graphs
        checking = first or self.verify
        try:
            if first:
                region = _PagedRegion(self.gdn, layer, x, b, a, self.lib, self.transfer)
                region.prepare(layer, slots, offset, x, b, a, False)
                replay = self.stack.enter_context(self.record(region))
            else:
                region, replay = self.graphs[key]
                region.prepare(layer, slots, offset, x, b, a, not checking)
            if checking:
                region.checked_replay(replay, layer, slots, offset, x, b, a)
                self.checked += 1
            else:
                replay()
            if first:
                self.graphs[key] = region, replay
            self.calls += 1
            self.rows += n
            self.second_column += offset
            self.remaps += int(self.last.get(id(layer), slots) != slots)
            self.last[id(layer)] = slots
            return region.out.clone()
        except BaseException:
            self.close()
            raise

    def stats(self):
        return dict(
            calls=self.calls,
            verify_calls=self.checked,
            rows=self.rows,
            second_column=self.second_column,
            sites=len(self.last),
            graphs=len(self.graphs),
            remaps=self.remaps,
        )

    def close(self):
        if not self.closed:
            self.closed = True
            self.stack.close()
            self.graphs.clear()


def attach(stack, model, path, verify):
    from vllm_ascend.attention import gdn_910a

    layers = [b.linear_attn for b in model.model.layers if getattr(b, "linear_attn", None) is not None]
    if len(layers) != 30 or len({id(layer) for layer in layers}) != 30:
        raise ValueError("Expected 30 target GDN layers")
    op = PagedGdn(gdn_910a, library(path), verify)
    stack.callback(op.close)
    for layer in layers:
        if hasattr(layer, "_ri_recurrent_910a") or hasattr(layer, "_ri_pages_910a"):
            raise RuntimeError("Another GDN graph is installed")
        layer._ri_pages_910a = partial(op, layer)
        stack.callback(delattr, layer, "_ri_pages_910a")
    return op
