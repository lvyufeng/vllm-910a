# SPDX-License-Identifier: Apache-2.0
"""Single-card model-RI diagnostic: page selection and one real GDN causal convolution.

All pages are independent test buffers. No vLLM engine or scheduler cache is attached.
"""

import argparse
import json
import os
from pathlib import Path

import torch

if __package__:
    from .probe_gdn_910a import load_inputs
    from .probe_gdn_graph_910a import _bitwise_equal, _external_stream
    from .probe_graph_910a import _Acl, model_ri
else:
    from probe_gdn_910a import load_inputs
    from probe_gdn_graph_910a import _bitwise_equal, _external_stream
    from probe_graph_910a import _Acl, model_ri


# Logical row (0 is idle), physical pages for the two rows, read history.
# A new owner must reset, even when a physical page already holds valid bytes.
PLAN = (
    (1, 1, 3, 0),
    (2, 1, 3, 0),
    (1, 1, 3, 1),
    (0, 1, 3, 0),
    (1, 2, 3, 0),
    (2, 2, 3, 1),
    (1, 2, 3, 1),
    (2, 2, 1, 0),
    (0, 2, 1, 0),
    (2, 2, 1, 1),
    (1, 2, 1, 1),
    (1, 3, 1, 0),
    (0, 3, 1, 0),
)


def validate(plan):
    owners = {}
    if not plan or len(plan) > 64:
        raise ValueError("Expected 1..64 convolution steps")
    for entry in plan:
        if len(entry) != 4 or any(type(v) is not int for v in entry):
            raise ValueError("Expected four integer fields")
        row, a, b, resume = entry
        if (
            row not in (0, 1, 2)
            or not 1 <= a <= 3
            or not 1 <= b <= 3
            or a == b
            or resume not in (0, 1)
            or (not row and resume)
        ):
            raise ValueError("Invalid logical row, page table or resume flag")
        # A remap invalidates previous ownership, including for the idle row.
        owners = {r: p for r, p in owners.items() if entry[r] == p}
        if row:
            if resume and owners.get(row) != entry[row]:
                raise ValueError("Cannot resume an uninitialized or reassigned page")
            owners[row] = entry[row]


class ConvPages:
    """Three active pages and an untouched null page. All recording addresses are fixed."""

    def __init__(self, pages, taps):
        if (
            pages.ndim != 3
            or pages.shape[:2] != (4, 3)
            or not pages.shape[-1]
            or taps.shape != (4, pages.shape[-1])
            or pages.device != taps.device
            or pages.dtype != torch.float16
            or taps.dtype != torch.float32
        ):
            raise ValueError("Expected four [3, channels] FP16 pages and four FP32 taps")
        self.pages = pages.detach().contiguous().clone()
        self.taps = taps.detach().contiguous().clone()
        width = pages.shape[-1]
        self.meta = torch.zeros(4, dtype=torch.int32, device=pages.device)
        self.x = torch.zeros_like(pages[0, 0])
        self.out = torch.zeros_like(self.x)
        self.zero = torch.zeros_like(pages[0])
        self.ids = torch.stack([torch.full_like(self.zero, i, dtype=torch.int32) for i in (1, 2, 3)])
        self.flags = torch.empty((6, 3, width), dtype=torch.bool, device=pages.device)
        self.masks = torch.empty_like(self.ids, dtype=torch.bool)
        self.selected = torch.empty_like(pages[1:])
        self.updates = torch.empty_like(self.selected)
        self.window = torch.empty_like(pages[:, 0], memory_format=torch.contiguous_format)
        self.expanded = torch.empty_like(self.taps)
        self.total = torch.empty_like(taps[0])
        self.product = torch.empty_like(self.total)
        self.activated = torch.empty_like(self.total)
        self.half = torch.empty_like(self.x)

    def run(self):
        # Upload only four int32 values, not a page mask selected by the host.
        # Materialize full-sized conditions for the dav-c100 Select operator.
        first, second, active, resume, left, right = self.flags.unbind(0)
        torch.eq(self.ids[0], self.meta[:1], out=first)
        torch.eq(self.ids[1], self.meta[:1], out=second)
        torch.logical_or(first, second, out=active)
        torch.eq(self.ids[0], self.meta[3:4], out=resume)
        previous = self.zero
        for i in range(3):
            torch.eq(self.ids[i], self.meta[1:2], out=left)
            torch.eq(self.ids[i], self.meta[2:3], out=right)
            torch.logical_and(first, left, out=left)
            torch.logical_and(second, right, out=right)
            torch.logical_or(left, right, out=self.masks[i])
            torch.where(self.masks[i], self.pages[i + 1], previous, out=self.selected[i])
            previous = self.selected[i]
        torch.where(resume, previous, self.zero, out=self.window[:3])
        self.window[3].copy_(self.x)
        self.expanded.copy_(self.window)
        self.total.zero_()
        for j in range(4):
            torch.mul(self.expanded[j], self.taps[j], out=self.product)
            self.total.add_(self.product)
        torch.ops.aten.silu.out(self.total, out=self.activated)
        self.half.copy_(self.activated)
        torch.where(active[0], self.half, self.zero[0], out=self.out)
        for i in range(3):
            torch.where(self.masks[i], self.window[1:], self.pages[i + 1], out=self.updates[i])
        self.pages[1:].copy_(self.updates)


def oracle(gdn, layer, initial, rows, plan):
    """Eager reference uses ordinary indexing, not any of the graph's comparisons."""
    validate(plan)
    if len(rows) != len(plan):
        raise ValueError("Missing convolution input rows")
    pages = initial.clone()
    expected = []
    for x, entry in zip(rows, plan, strict=True):
        logical, _, _, resume = entry
        if logical:
            page = entry[logical]
            history = pages[page] if resume else torch.zeros_like(pages[page])
            window, y = gdn._conv_output(layer, layer.conv1d, history, x[None], 1)
            pages[page].copy_(window[1:])
            out = y[0]
        else:
            out = torch.zeros_like(x)
        expected.append((pages.cpu().clone(), out.cpu().clone()))
    return expected


def enqueue(graph, inputs, snapshots, streams, scope, replay, events):
    """No host fence per step. Keep events alive until all queued work is complete."""
    producer, execution, consumer = streams
    if len({s.npu_stream for s in streams}) != 3:
        raise ValueError("Expected independent producer, execution and consumer streams")
    outputs = (graph.pages, graph.out)
    if hasattr(graph, "states"):
        outputs += (graph.states,)
    for (meta, x), snapshot in zip(inputs, snapshots, strict=True):
        with scope(producer):
            if events:
                producer.wait_event(events[-1])
            graph.meta.copy_(meta, non_blocking=True)
            graph.x.copy_(x, non_blocking=True)
            graph.out.fill_(-1024)
            events.append(producer.record_event())
        with scope(execution):
            execution.wait_event(events[-1])
            replay()
            events.append(execution.record_event())
        with scope(consumer):
            consumer.wait_event(events[-1])
            for destination, source in zip(snapshot, outputs, strict=True):
                destination.copy_(source, non_blocking=True)
            events.append(consumer.record_event())


def compare(expected, snapshots, plan):
    validate(plan)
    selected = []
    for i, (entry, ref, got) in enumerate(zip(plan, expected, snapshots, strict=True)):
        page = entry[entry[0]] if entry[0] else 0
        selected.append(page)
        if not _bitwise_equal(ref[0], got[0]):
            raise AssertionError(f"Step {i}: page pool differs, selected page {page}")
        if not _bitwise_equal(ref[1], got[1]):
            raise AssertionError(f"Step {i}: convolution output differs, selected page {page}")
        if not torch.isfinite(ref[1]).all():
            raise AssertionError("Non-finite eager output")
    return dict(steps=len(selected), pages=selected, empty=selected.count(0), resumed=sum(e[-1] for e in plan))


@torch.inference_mode()
def verify(gdn, layer, packed):
    if (
        packed.shape != (5, 1536)
        or packed.dtype != torch.half
        or layer.conv_kernel_size != 4
        or layer.conv1d.bias is not None
        or layer.conv1d.weight.numel() != 4096
    ):
        raise ValueError("Expected a Qwen4 TP8 GDN shard without convolution bias")
    initial = packed.new_full((4, 3, 1024), -777.25)
    rows = [packed[i % 5, :1024].contiguous().clone() for i in range(len(PLAN))]
    expected = oracle(gdn, layer, initial, rows, PLAN)
    taps = layer.conv1d.weight.reshape(1024, 4).float().T.contiguous()
    graph = ConvPages(initial, taps)
    inputs = [
        (torch.tensor(e, device=packed.device, dtype=torch.int32), x) for e, x in zip(PLAN, rows, strict=True)
    ]
    snapshots = [(torch.empty_like(initial), torch.empty_like(graph.out)) for _ in PLAN]
    streams = [torch.npu.Stream() for _ in range(3)]
    events = []
    graph.meta.copy_(inputs[0][0])
    graph.x.copy_(inputs[0][1])
    graph.run()
    torch.npu.synchronize()
    compare(expected[:1], [(graph.pages, graph.out)], PLAN[:1])
    graph.pages.copy_(initial)
    torch.npu.synchronize()

    def record(handle):
        with _external_stream(handle):
            graph.run()

    with model_ri(_Acl(), record, streams[1], sync_each=False) as replay:
        graph.pages.copy_(initial)
        torch.npu.synchronize()
        try:
            enqueue(graph, inputs, snapshots, streams, torch.npu.stream, replay, events)
        finally:
            torch.npu.synchronize()
        result = compare(expected, snapshots, PLAN)
    return dict(**result, events=len(events), streams=len(streams))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(8), default=4)
    args = parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 for the explicit graph probe")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.attention import gdn_910a as gdn
    from vllm_ascend.models.qwen4_exp import hc_910a as hc

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("select one allocated 910A")
    torch.npu.set_device(0)
    layer, _, packed, _ = load_inputs(args.model, args.rank, hc)
    result = verify(gdn, layer, packed)
    print("CONV_PAGES_OK", json.dumps(dict(rank=args.rank, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
