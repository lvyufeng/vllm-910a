# SPDX-License-Identifier: Apache-2.0
"""One independent k=1 GDN graph, including convolution, page selection and both state writes."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

if __package__:
    from . import probe_conv_pages_910a as conv
    from .probe_gdn_graph_910a import GdnStepGraph
else:
    import probe_conv_pages_910a as conv
    from probe_gdn_graph_910a import GdnStepGraph


# A page number denotes a private pair of SSM columns with a shared four-row
# convolution window. 0 starts fresh; 1/2 resumes after rejection/acceptance.
PLAN = tuple((*entry[:3], 2 if i in (2, 6, 9) else entry[3]) for i, entry in enumerate(conv.PLAN))


def validate(plan):
    if any(len(e) != 4 or type(e[3]) is not int or e[3] not in (0, 1, 2) for e in plan):
        raise ValueError("Invalid k=1 recovery column")
    conv.validate([(*e[:3], int(e[3] != 0)) for e in plan])


class _Norm:
    """Keep the two 64-wide partial sums used for up to eight head rows on dav-c100."""

    def __init__(self, like):
        self.square = torch.empty_like(like)
        self.partial = like.new_empty((*like.shape[:-1], 2))
        self.scale = like.new_empty((*like.shape[:-1], 1))
        self.out = torch.empty_like(like)

    def run(self, x, eps, rms=False):
        torch.mul(x, x, out=self.square)
        torch.sum(self.square.view(*x.shape[:-1], 2, 64), dim=-1, out=self.partial)
        torch.add(self.partial[..., :1], self.partial[..., 1:], out=self.scale)
        if rms:
            self.scale.mul_(1.0 / 128)
        self.scale.add_(eps)
        self.scale.rsqrt_()
        torch.mul(x, self.scale, out=self.out)
        return self.out


class BankedStep:
    """A fixed two-row verification span. Only meta and x are supplied at replay."""

    def __init__(self, layer, windows, states):
        if (
            windows.shape != (4, 4, 1024)
            or windows.dtype != torch.float16
            or states.shape != (4, 2, 4, 128, 128)
            or states.dtype != torch.float32
            or windows.device != states.device
            or layer.conv_kernel_size != 4
            or layer.conv1d.bias is not None
            or layer.conv1d.weight.numel() != 4096
            or layer.norm.activation != "sigmoid"
            or not layer.norm.norm_before_gate
            or layer.norm.group_size is not None
            or layer.norm.weight.numel() != 128
            or layer.A_log.numel() != 4
            or layer.dt_bias.numel() != 4
        ):
            raise ValueError("Expected Qwen4 TP8 k=1 private page pairs and sigmoid output gate")
        self.pages, self.states = windows.clone().contiguous(), states.clone().contiguous()
        self.x = windows.new_zeros((2, 1544))  # QKV, Z, B, A
        self.meta = torch.zeros(4, dtype=torch.int32, device=states.device)
        self.out = windows.new_empty((2, 4, 128))
        taps = layer.conv1d.weight.reshape(1024, 4).float().T.contiguous()
        self.conv = conv.ConvPages(self.pages[:, :3], taps)
        # The narrow convolution graph always reads the history selected below.
        self.conv.meta[3] = 1
        self.history = torch.empty_like(self.conv.pages)
        self.zero_history = torch.zeros_like(self.conv.pages)
        self.window = torch.empty_like(self.pages[0])
        self.merged = torch.empty_like(self.pages[1:])
        self.narrow_flags = torch.empty_like(self.history, dtype=torch.bool)
        self.wide_flags = torch.empty_like(self.window, dtype=torch.bool)
        state = self.states[0, 0]
        self.bank_ids = torch.stack([torch.full_like(state, i, dtype=torch.int32) for i in (1, 2, 3)])
        self.flags = torch.empty((7, *state.shape), dtype=torch.bool, device=state.device)
        self.masks = torch.empty_like(self.bank_ids, dtype=torch.bool)
        self.loaded = torch.empty_like(self.states[0])
        self.mixed = torch.empty_like(state)
        self.updated = torch.empty_like(self.states[1:])
        self.zero_state = torch.zeros_like(state)
        self.pair = torch.empty_like(self.states[0])
        self.raw = state.new_empty((2, 4, 128))
        self.qkv = state.new_empty((2, 1024))
        self.z = state.new_empty((2, 4, 128))
        self.qk_norm = _Norm(state.new_empty((2, 2, 128)))
        self.out_norm = _Norm(self.raw)
        self.a_bias = layer.dt_bias.float().reshape(4).contiguous()
        self.a_scale = -layer.A_log.float().exp().reshape(4)
        self.norm_weight = layer.norm.weight.float().reshape(128).contiguous()
        self.eps = layer.norm.eps
        self.a, self.b, self.decay = (state.new_empty((2, 4)) for _ in range(3))
        self.gate, self.result = torch.empty_like(self.raw), torch.empty_like(self.raw)
        self.zero_output = torch.zeros_like(self.raw)
        self.step = GdnStepGraph(
            state.new_zeros((3, *state.shape)),
            *(state.new_zeros((4, 128)) for _ in range(3)),
            state.new_zeros(4),
            state.new_zeros(4),
        )
        self.step.set_slot(1)  # scratch only; external state is always reselected

    def _load(self):
        one, two, first, second, live, left, right = self.flags.unbind()
        torch.eq(self.bank_ids[0], self.meta[3:4], out=one)
        torch.eq(self.bank_ids[1], self.meta[3:4], out=two)
        torch.eq(self.bank_ids[0], self.meta[:1], out=first)
        torch.eq(self.bank_ids[1], self.meta[:1], out=second)
        torch.logical_or(first, second, out=live)
        self.conv.meta[:3].copy_(self.meta[:3])
        self.narrow_flags.copy_(two.flatten()[: self.history.numel()].view_as(self.history))
        torch.where(self.narrow_flags, self.pages[:, 1:], self.pages[:, :3], out=self.history)
        torch.logical_or(one, two, out=left)
        self.narrow_flags.copy_(left.flatten()[: self.history.numel()].view_as(self.history))
        torch.where(self.narrow_flags, self.history, self.zero_history, out=self.conv.pages)
        last = self.zero_state
        for i in range(3):
            torch.eq(self.bank_ids[i], self.meta[1:2], out=left)
            torch.eq(self.bank_ids[i], self.meta[2:3], out=right)
            torch.logical_and(first, left, out=left)
            torch.logical_and(second, right, out=right)
            torch.logical_or(left, right, out=self.masks[i])
            torch.where(one, self.states[i + 1, 0], self.zero_state, out=self.mixed)
            torch.where(two, self.states[i + 1, 1], self.mixed, out=self.loaded[0])
            torch.where(self.masks[i], self.loaded[0], last, out=self.loaded[1])
            self.step.state[1].copy_(self.loaded[1])
            last = self.step.state[1]

    def _project(self):
        for j in range(2):
            self.conv.x.copy_(self.x[j, :1024])
            self.conv.run()
            self.qkv[j].copy_(self.conv.out)
            self.window[j : j + 3].copy_(self.conv.window[1:])
        self.z.copy_(self.x[:, 1024:1536].view_as(self.z))
        self.b.copy_(self.x[:, 1536:1540])
        self.a.copy_(self.x[:, 1540:])
        self.b.sigmoid_()
        self.a.add_(self.a_bias)
        torch.ops.aten.softplus.out(self.a, out=self.decay)
        self.decay.mul_(self.a_scale)
        self.decay.exp_()
        for j in range(2):
            for col, dst in enumerate((self.step.q, self.step.k)):
                values = self.qkv[:, col * 256 : (col + 1) * 256].view(2, 2, 128)
                normalized = self.qk_norm.run(values, 1e-6)
                for head in range(4):
                    dst[head].copy_(normalized[j, head // 2])
            self.step.q.mul_(128**-0.5)
            self.step.v.copy_(self.qkv[j, 512:].view(4, 128))
            self.step.beta.copy_(self.b[j])
            self.step.decay.copy_(self.decay[j])
            self.step.run()
            self.raw[j].copy_(self.step.out)
            self.pair[j].copy_(self.step.state[1])
        norm = self.out_norm.run(self.raw, self.eps, rms=True)
        torch.mul(norm, self.norm_weight, out=self.result)
        torch.sigmoid(self.z, out=self.gate)
        self.result.mul_(self.gate)
        live = self.flags[4].flatten()[: self.raw.numel()].view_as(self.raw)
        torch.where(live, self.result, self.zero_output, out=self.raw)
        self.out.copy_(self.raw)

    def run(self):
        self._load()
        self._project()
        for i in range(3):
            self.wide_flags.copy_(self.masks[i].flatten()[: self.window.numel()].view_as(self.window))
            torch.where(self.wide_flags, self.window, self.pages[i + 1], out=self.merged[i])
            for column in (0, 1):
                torch.where(
                    self.masks[i], self.pair[column], self.states[i + 1, column], out=self.updated[i, column]
                )
        self.pages[1:].copy_(self.merged)
        self.states[1:].copy_(self.updated)


def oracle(gdn, layer, initial, states, rows, plan):
    """Use unmodified eager helpers and ordinary page indexing, never the graph masks."""
    validate(plan)
    owner = SimpleNamespace(
        conv1d=layer.conv1d, conv_kernel_size=4, num_k_heads=16, tp_size=8, A_log=layer.A_log, dt_bias=layer.dt_bias
    )
    windows, states = initial.clone(), states.clone()
    result = []
    for entry, x in zip(plan, rows, strict=True):
        logical, _, _, resume = entry
        if logical:
            page, offset = entry[logical], max(0, resume - 1)
            pair = states[page]
            raw = gdn._recurrent(
                owner,
                windows[page],
                pair[offset],
                x[:, :1024],
                x[:, 1536:1540],
                x[:, 1540:],
                bool(resume),
                conv_offset=offset,
                spec_conv=True,
                store=lambda j, s, p=pair: p[j].copy_(s),
            )
            out = gdn._gated_norm(layer.norm, raw, x[:, 1024:1536].view_as(raw)).half()
        else:
            out = x.new_zeros((2, 4, 128))
        result.append(tuple(v.detach().cpu().clone() for v in (windows, out, states)))
    return result


def compare(expected, snapshots, plan):
    validate(plan)
    for i, (ref, got) in enumerate(zip(expected, snapshots, strict=True)):
        for key, x, y in zip(("window", "output", "states"), ref, got, strict=True):
            if not conv._bitwise_equal(x, y):
                delta = (x.float() - y.cpu().float()).abs()
                raise AssertionError(f"Step {i}: {key} mismatch, max_abs={delta.max().item()}")
        if not torch.isfinite(ref[1]).all():
            raise ValueError("Invalid eager GDN output")
    if len(snapshots) != len(plan):
        raise ValueError("Incomplete banked GDN snapshots")
    return dict(
        steps=len(plan),
        empty=sum(e[0] == 0 for e in plan),
        first=sum(e[3] == 1 for e in plan),
        second=sum(e[3] == 2 for e in plan),
        writes=2 * sum(e[0] != 0 for e in plan),
    )


@torch.inference_mode()
def verify(gdn, layer, packed, ba):
    if packed.shape != (5, 1536) or ba.shape != (5, 8) or packed.dtype != torch.half or ba.dtype != packed.dtype:
        raise ValueError("Expected five rows of real TP8 projection outputs")
    validate(PLAN)
    window = packed.new_full((4, 4, 1024), -778)
    states = packed.new_full((4, 2, 4, 128, 128), -779, dtype=torch.float32)
    samples = torch.cat([packed, ba], dim=1)
    rows = [torch.stack([samples[i % 5], samples[(i + 1) % 5]]) for i in range(len(PLAN))]
    expected = oracle(gdn, layer, window, states, rows, PLAN)
    graph = BankedStep(layer, window, states)
    inputs = [
        (torch.tensor(e, device=packed.device, dtype=torch.int32), x) for e, x in zip(PLAN, rows, strict=True)
    ]
    snapshots = [tuple(torch.empty_like(t) for t in (graph.pages, graph.out, graph.states)) for _ in PLAN]
    streams = [torch.npu.Stream() for _ in range(3)]
    events = []
    # Validate the fixed buffers separately from recording and event ordering.
    for i, (meta, x) in enumerate(inputs):
        graph.meta.copy_(meta)
        graph.x.copy_(x)
        graph.run()
        for name, v, ref in zip(
            ("window", "output", "state"), (graph.pages, graph.out, graph.states), expected[i], strict=True
        ):
            if not conv._bitwise_equal(v, ref):
                raise AssertionError(
                    f"Eager fixed buffers differ at {i}: {name}, max_abs={(v.cpu().float() - ref.float()).abs().max().item()}"
                )
    print("BANKED_EAGER_OK", flush=True)

    def record(handle):
        with conv._external_stream(handle):
            graph.run()

    graph.pages.copy_(window)
    graph.states.copy_(states)
    torch.npu.synchronize()
    with conv.model_ri(conv._Acl(), record, streams[1], sync_each=False) as replay:
        graph.pages.copy_(window)
        graph.states.copy_(states)
        torch.npu.synchronize()
        try:
            conv.enqueue(graph, inputs, snapshots, streams, torch.npu.stream, replay, events)
        finally:
            torch.npu.synchronize()
        stats = compare(expected, snapshots, PLAN)
    return dict(**stats, events=len(events), streams=len(streams))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), default=4)
    args = parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 for explicit model-RI")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.attention import gdn_910a as gdn
    from vllm_ascend.models.qwen4_exp import hc_910a as hc

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("select one allocated 910A")
    torch.npu.set_device(0)
    layer, _, packed, ba = conv.load_inputs(args.model, args.rank, hc)
    print(
        "BANKED_GDN_OK",
        json.dumps(dict(rank=args.rank, **verify(gdn, layer, packed, ba)), allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
