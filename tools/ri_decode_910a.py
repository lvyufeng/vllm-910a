# SPDX-License-Identifier: Apache-2.0
"""Single-stream 910A model-RI islands for the offline Qwen4 decode worker.

Only compute is recorded. The caller resolves live pages, recovery offsets and
write destinations for *every* step. No address in a recorded task points into
vLLM's cache, input batch or model parameters. One workspace per row count is
shared by all target GDN layers on the runner's execution stream.
"""

import os
from contextlib import contextmanager, ExitStack
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode

if __package__:
    from .probe_graph_910a import _Acl, _bitwise_equal, model_ri
else:
    from probe_graph_910a import _Acl, _bitwise_equal, model_ri


class _KeepOutputs(TorchDispatchMode):
    """As in the original 910A runner: RI has no PyTorch graph memory pool."""

    def __init__(self):
        super().__init__()
        self.tensors = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.tensors.extend(t for t in torch.utils._pytree.tree_leaves(result) if torch.is_tensor(t))
        return result


class _StreamBound:
    """Validate the stream before writing into any reusable workspace."""

    def bind_stream(self):
        if self.device.type != "npu":
            return
        if torch.npu.current_device() != self.device.index:
            raise RuntimeError("Current device changed under model-RI")
        current = torch.npu.current_stream(self.device)
        if not hasattr(self, "execution"):
            self.execution = current
        elif current.npu_stream != self.execution.npu_stream:
            raise RuntimeError("Execution stream changed under model-RI")


@contextmanager
def _record(region, *, before_capture=None):
    if os.environ.get("TASK_QUEUE_ENABLE") != "0" or region.device.type != "npu":
        raise RuntimeError("Explicit model-RI needs TASK_QUEUE_ENABLE=0 on a 910A worker")
    region.bind_stream()
    stream = region.execution
    keep = _KeepOutputs()

    def record(handle):
        region.capture_stream = torch.npu.ExternalStream(handle)
        with torch.npu.stream(region.capture_stream), keep:
            region.compute()

    # All staging, executions and output copies stay ordered on this one stream.
    region.compute()  # initialize any lazy kernels before the persistent stream
    stream.synchronize()
    if before_capture is not None:
        before_capture()
    with model_ri(_Acl(), record, stream, sync_each=False) as execute:
        if not keep.tensors:
            raise RuntimeError("No torch operations recorded for model-RI")

        def replay():
            if torch.npu.current_stream(region.device).npu_stream != stream.npu_stream:
                raise RuntimeError("Execution stream changed under model-RI")
            execute()

        yield replay


class _Region(_StreamBound):
    def __init__(self, gdn, layer, operands):
        self.gdn = gdn
        self.device = operands[0].device
        self.inputs = tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in operands)
        history, state, x, b, a, taps, scale, bias = self.inputs
        self.layer = SimpleNamespace(
            conv1d=SimpleNamespace(weight=taps, bias=None),
            conv_kernel_size=4,
            tp_size=layer.tp_size,
            num_k_heads=16,
            A_log=scale,
            dt_bias=bias,
        )
        self.window = history.new_empty((2 + len(x), x.shape[1]))
        self.states = tuple(torch.empty_like(state, dtype=torch.float32) for _ in range(len(x)))
        self.out = x.new_empty((len(x), len(state), 128), dtype=torch.float32)

    def stage(self, operands):
        self.bind_stream()
        for dst, src in zip(self.inputs, operands, strict=True):
            if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                raise ValueError("GDN operand layout changed under a recorded graph")
            dst.copy_(src)

    def compute(self):
        # The model sees precisely the same functions as the eager fallback.
        hist, state, x, b, a = self.inputs[:5]
        gdn, owner = self.gdn, self.layer
        window, y = gdn._conv_output(owner, owner.conv1d, hist, x, len(x))
        args = gdn._prepare_qkv(owner, y, b, a, len(state), len(state) // 2, 128, 128)
        raw = self._ssm(state.float().clone(), *args, store_prefix=lambda i, s: self.states[i].copy_(s))
        self.out.copy_(raw)
        self.window.copy_(window[1:])

    def _ssm(self, state, *args, store_prefix):
        return self.gdn._ssm_run(state, *args, store_prefix=store_prefix)

    def reference(self, layer, conv, state, x, b, a, offset, spec):
        # Use current (not staged) inputs and the unmodified state transition.
        reference = SimpleNamespace(
            tp_size=layer.tp_size,
            num_k_heads=layer.num_k_heads,
            conv_kernel_size=4,
            conv1d=self.gdn._conv_module(layer),
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
        )
        window, ssm = conv.clone(), state.clone()
        states = []
        result = self.gdn._recurrent(
            reference,
            window,
            ssm,
            x,
            b,
            a,
            True,
            conv_offset=offset,
            spec_conv=spec,
            store=(lambda i, s: states.append(s.clone())) if spec else None,
        )
        if not spec:
            states.append(ssm)
        return result, window[: len(self.window)], *states

    def check(self, layer, conv, state, x, b, a, offset, spec):
        expected = self.reference(layer, conv, state, x, b, a, offset, spec)
        got = (self.out, self.window, *self.states)
        for j, (value, ref) in enumerate(zip(got, expected, strict=True)):
            if not _bitwise_equal(value.to(ref.dtype), ref) or not torch.isfinite(ref.cpu()).all():
                raise AssertionError(f"GDN replay mismatch before page commit: component={j}, rows={len(x)}")


class LiveGdn:
    """Bind once per TP worker. Never cache a request, physical slot or callback."""

    def __init__(self, gdn, verify=False, *, record=_record):
        self.gdn = gdn
        self.verify = verify
        self.record = record
        self.stack = ExitStack()
        self.graphs = {}
        self.closed = False
        self.calls = self.checked = self.rows = self.second_column = 0
        self.sites = set()

    def __call__(self, layer, conv, state, qkv, b, a, *, conv_offset=0, spec_conv=False, store=None):
        if self.closed or getattr(self.gdn, "_fused_ssm", None) is not None:
            raise RuntimeError("Inactive or conflicting GDN replay")
        n = len(qkv)
        module = self.gdn._conv_module(layer)
        tp = layer.tp_size
        if tp not in (4, 8) or layer.num_k_heads != 16 or layer.conv_kernel_size != 4 or module.bias is not None:
            raise ValueError("Expected a Qwen4 TP4/TP8 GDN shard with four bias-free taps")
        heads, width = 32 // tp, 8192 // tp
        if (
            n not in (1, 2)
            or (not spec_conv and n != 1)
            or spec_conv != callable(store)
            or conv_offset not in (0, 1)
            or conv_offset > int(spec_conv)
            or conv.shape != (3 + int(spec_conv), width)
            or state.shape != (heads, 128, 128)
            or state.dtype not in (torch.float16, torch.float32)
            or qkv.shape != (n, width)
            or qkv.dtype != torch.float16
            or conv.dtype != qkv.dtype
            or b.shape != (n, heads)
            or a.shape != b.shape
            or module.weight.numel() != width * 4
            or layer.A_log.numel() != heads
            or layer.dt_bias.numel() != heads
        ):
            raise ValueError("Invalid GDN replay span, state, projection or recovery column")
        history = conv[conv_offset : conv_offset + 3]
        operands = (history, state, qkv, b, a, module.weight, layer.A_log, layer.dt_bias)
        if any(t.device != qkv.device for t in operands):
            raise ValueError("Mixed devices in GDN replay")
        first = n not in self.graphs
        if first:
            region = _Region(self.gdn, layer, operands)
            region.stage(operands)
            replay = self.stack.enter_context(self.record(region))
        else:
            region, replay = self.graphs[n]
        region.stage(operands)
        if self.verify or first:
            for tensor in (region.out, region.window, *region.states):
                tensor.fill_(float("nan"))
        try:
            replay()
            if self.verify or first:
                region.check(layer, conv, state, qkv, b, a, conv_offset, spec_conv)
                self.checked += 1
        except BaseException:
            self.close()
            raise
        if first:
            self.graphs[n] = region, replay
        # Commit only after verification. A one-token k=1 tail leaves the last
        # history row and second SSM column alone, exactly as in _recurrent.
        conv[: len(region.window)].copy_(region.window)
        if store is None:
            state.copy_(region.states[0])
        else:
            for i, ssm in enumerate(region.states):
                store(i, ssm)
        self.calls += 1
        self.rows += n
        self.second_column += conv_offset
        self.sites.add(id(layer))
        return region.out.clone()

    def stats(self):
        return dict(
            calls=self.calls,
            checked=self.checked,
            rows=self.rows,
            second_column=self.second_column,
            sites=len(self.sites),
            shapes=sorted(self.graphs),
        )

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stack.close()
        self.graphs.clear()
