# SPDX-License-Identifier: Apache-2.0
"""Fixed 16-row GDN recurrence for fresh single-request Qwen4 prompts.

Only the projected input is padded. A private RI computes all prefixes, but
only the real rows and the window and state at the last live row are consumed.
No padded token, address from the page pool or scheduler metadata is captured.
"""

from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace

import torch

if __package__:
    from .ri_decode_910a import _bitwise_equal, _record, _StreamBound
else:
    from ri_decode_910a import _bitwise_equal, _record, _StreamBound


_ROWS = 16


class _Prompt(_StreamBound):
    def __init__(self, gdn, layer, values):
        conv, state, x, b, _, taps = values
        self.gdn, self.device = gdn, x.device
        self.layer = SimpleNamespace(conv_kernel_size=layer.conv_kernel_size)
        self.module = SimpleNamespace(weight=taps.new_empty(taps.shape), bias=None)
        self.history = conv.new_zeros(conv.shape)
        self.state = state.new_zeros(state.shape, dtype=torch.float32)
        self.x = x.new_empty((_ROWS, x.shape[1]))
        self.decay = b.new_empty((_ROWS, b.shape[1]), dtype=torch.float32)
        self.beta = torch.empty_like(self.decay)
        self.out = self.state.new_empty((_ROWS, len(state), 128))
        self.states = tuple(torch.empty_like(self.state) for _ in range(_ROWS))
        self.window = x.new_empty((_ROWS + 3, x.shape[1]))

    def prepare(self, layer, values):
        self.bind_stream()
        _, _, x, b, a, taps = values
        if (
            x.shape[1] != self.x.shape[1]
            or taps.shape != self.module.weight.shape
            or taps.dtype != self.module.weight.dtype
        ):
            raise ValueError("Prompt GDN operand layout changed")
        # Softplus/exp can round differently for the vector tail of a short
        # input. Keep gate preparation at the exact original length and mask
        # the unused steps to identity before entering the fixed recording.
        decay, beta = self.gdn._prepare_gates(layer, b, a)
        self.x.zero_()
        self.decay.fill_(1)
        self.beta.zero_()
        self.x[: len(x)].copy_(x)
        self.decay[: len(x)].copy_(decay)
        self.beta[: len(x)].copy_(beta)
        self.module.weight.copy_(taps)

    def compute(self):
        window, y = self.gdn._conv_output(self.layer, self.module, self.history, self.x, _ROWS)
        heads = len(self.state)
        q, k, v = self.gdn._prepare_vectors(y, heads, heads // 2, 128, 128)
        raw = self.gdn._ssm_eager(
            self.state.clone(), q, k, v, self.decay, self.beta, store_prefix=lambda i, s: self.states[i].copy_(s)
        )
        self.out.copy_(raw)
        self.window.copy_(window)

    def live(self, n):
        return self.out[:n], self.window[n : n + 3], self.states[n - 1]

    def check_live(self, layer, conv, state, qkv, b, a):
        gdn = self.gdn
        reference = SimpleNamespace(
            tp_size=layer.tp_size,
            num_k_heads=layer.num_k_heads,
            conv_kernel_size=layer.conv_kernel_size,
            conv1d=gdn._conv_module(layer),
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
        )
        window, column = torch.empty_like(conv), torch.empty_like(state)
        raw = gdn._recurrent(reference, window, column, qkv, b, a, False)
        for label, value, ref in zip(
            ("output", "conv", "ssm"), self.live(len(qkv)), (raw, window, column), strict=True
        ):
            if not torch.isfinite(ref.cpu()).all() or not _bitwise_equal(value.to(ref.dtype), ref):
                raise RuntimeError(f"Fixed GDN prompt differs before publication: {label}, rows={len(qkv)}")


class PromptReplay:
    def __init__(self, gdn, verify=False, *, record=_record):
        self.gdn, self.verify, self.record = gdn, verify, record
        self.stack = ExitStack()
        self.region = self.replay = None
        self.closed = False
        self.calls = self.rows = self.checked = 0
        self.shapes = {}
        self.sites = set()

    def __call__(self, layer, conv, state, qkv, b, a):
        if self.closed or self.gdn._fused_ssm is not None:
            raise RuntimeError("Inactive or conflicting prompt GDN graph")
        tp, n = layer.tp_size, len(qkv)
        module = self.gdn._conv_module(layer)
        if (
            tp not in (4, 8)
            or not 2 <= n <= _ROWS
            or layer.conv_kernel_size != 4
            or layer.num_k_heads != 16
            or module.bias is not None
        ):
            raise ValueError("Expected a fresh 2..16 row Qwen4 TP4/TP8 GDN prompt")
        heads, width = 32 // tp, 8192 // tp
        values = (conv, state, qkv, b, a, module.weight)
        if (
            qkv.shape != (n, width)
            or b.shape != (n, heads)
            or a.shape != b.shape
            or conv.shape != (3, width)
            or conv.dtype != qkv.dtype
            or qkv.dtype != torch.float16
            or state.shape != (heads, 128, 128)
            or state.dtype not in (torch.float16, torch.float32)
            or module.weight.numel() != width * 4
            or layer.A_log.numel() != heads
            or layer.dt_bias.numel() != heads
            or any(v.device != qkv.device for v in (*values, layer.A_log, layer.dt_bias))
        ):
            raise ValueError("Invalid prompt operand layout")
        try:
            if self.region is None:
                self.region = _Prompt(self.gdn, layer, values)
                self.region.prepare(layer, values)
                self.replay = self.stack.enter_context(self.record(self.region))
            else:
                self.region.prepare(layer, values)
            check = self.verify or n not in self.shapes
            raw, window, column = self.region.live(n)
            if check:
                for t in (raw, window, column):
                    t.fill_(float("nan"))
            self.replay()
            if check:
                self.region.check_live(layer, conv, state, qkv, b, a)
                self.checked += 1
            # All checks precede the only writes to the live cache. Gating
            # remains outside this graph, over the caller's original rows.
            result = raw.clone()
            conv.copy_(window)
            state.copy_(column)
            self.calls += 1
            self.rows += n
            self.sites.add(id(layer))
            self.shapes[n] = self.shapes.get(n, 0) + 1
            return result
        except BaseException:
            self.close()
            raise

    def stats(self):
        return dict(
            calls=self.calls,
            verify_calls=self.checked,
            sites=len(self.sites),
            rows=self.rows,
            graphs=int(self.replay is not None),
            padded_rows=_ROWS * self.calls,
            shapes={str(k): v for k, v in sorted(self.shapes.items())},
        )

    def close(self):
        self.closed = True
        self.stack.close()
        self.region = self.replay = None


def attach(stack, runner, verify):
    from vllm_ascend.attention import gdn_910a

    layers = [b.linear_attn for b in runner.get_model().model.layers if getattr(b, "linear_attn", None) is not None]
    if getattr(runner, "speculator", None) is not None or len(layers) != 30 or len(set(map(id, layers))) != 30:
        raise ValueError("Expected a Qwen4 AR target with 30 GDN blocks")
    op = PromptReplay(gdn_910a, verify)
    stack.callback(op.close)
    for layer in layers:
        if hasattr(layer, "_ri_prompt_910a"):
            raise ValueError("A prompt graph is already installed")
        layer._ri_prompt_910a = partial(op, layer)
        stack.callback(delattr, layer, "_ri_prompt_910a")
    return op
