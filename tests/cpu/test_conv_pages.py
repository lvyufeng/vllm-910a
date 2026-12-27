"""Independent eager oracles and ordering checks for the page-selection diagnostic."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

from tools import probe_conv_pages_910a as conv


def fixture(width=32):
    rng = torch.Generator().manual_seed(910)
    pages = torch.randn(4, 3, width, generator=rng).half()
    pages[0].view(torch.int16)[0, 0] = -32768
    pages[1:].fill_(float("nan"))
    taps = torch.randn(width, 4, generator=rng).half()
    layer = NS(conv1d=NS(weight=taps, bias=None), conv_kernel_size=4)
    inputs = [
        (torch.tensor(entry, dtype=torch.int32), torch.randn(width, generator=rng).half()) for entry in conv.PLAN
    ]
    for meta, x in inputs:
        if not meta[0]:
            x.fill_(float("nan"))
    gdn = load_overlay("attention/gdn_910a.py")
    expected = conv.oracle(gdn, layer, pages, [x for _, x in inputs], conv.PLAN)
    graph = conv.ConvPages(pages, taps.float().T)
    snapshots = [(torch.empty_like(pages), torch.empty_like(graph.out)) for _ in inputs]
    return pages, graph, inputs, snapshots, expected


@pytest.mark.parametrize("width", [16, 1024])
def test_replay_reassignment_fresh_page_and_untouched_bytes(width):
    initial, graph, inputs, snapshots, expected = fixture(width)
    addresses = {key: t.data_ptr() for key, t in vars(graph).items()}
    for (meta, x), (pages, y) in zip(inputs, snapshots, strict=True):
        graph.meta.copy_(meta)
        graph.x.copy_(x)
        graph.out.fill_(-1024)
        graph.run()
        assert addresses == {key: t.data_ptr() for key, t in vars(graph).items()}
        pages.copy_(graph.pages)
        y.copy_(graph.out)
    result = conv.compare(expected, snapshots, conv.PLAN)
    assert result == dict(steps=13, pages=[1, 3, 1, 0, 2, 3, 2, 1, 0, 1, 2, 3, 0], empty=3, resumed=5)
    assert initial[1:].isnan().all()
    for i, ((pages, y), page) in enumerate(zip(snapshots, result["pages"], strict=True)):
        before = initial if i == 0 else snapshots[i - 1][0]
        for p in range(4):
            if p == 0 or p != page:
                assert conv._bitwise_equal(pages[p], before[p])
        if page == 0:
            assert not y.view(torch.uint8).any()
        elif not conv.PLAN[i][3]:
            assert not pages[page, :2].view(torch.uint8).any()
    snapshots[6][1][0] += 1
    with pytest.raises(AssertionError, match="Step 6: convolution output"):
        conv.compare(expected, snapshots, conv.PLAN)
    snapshots[3][0][0][0, 0] = 0
    with pytest.raises(AssertionError, match="Step 3: page pool"):
        conv.compare(expected, snapshots, conv.PLAN)


@pytest.mark.parametrize(
    "entry", [(3, 1, 3, 0), (1, 0, 2, 0), (2, 1, 4, 1), (2, 1, 1, 0), (0, 2, 3, 1), (1, True, 2, 0), (1, 2, 3)]
)
def test_reject_invalid_table_before_computation(entry):
    with pytest.raises(ValueError):
        conv.validate([entry])


def test_resume_requires_uninterrupted_mapping_for_logical_row():
    with pytest.raises(ValueError, match="resume"):
        conv.validate([(2, 1, 3, 1)])
    with pytest.raises(ValueError, match="resume"):
        conv.validate([(2, 1, 3, 0), (1, 3, 1, 0), (2, 1, 3, 1)])
    with pytest.raises(ValueError, match="resume"):
        conv.validate([(1, 1, 2, 0), (1, 3, 2, 1)])
    conv.validate([(2, 1, 3, 0), (0, 1, 3, 0), (2, 1, 3, 1)])
    with pytest.raises(ValueError, match="FP16"):
        conv.ConvPages(torch.zeros(3, 3, 16), torch.zeros(4, 16))


def test_event_chain_protects_next_upload_and_output_snapshot():
    _, graph, inputs, snapshots, expected = fixture()
    history, events = [], []
    current = None

    class Stream:
        def __init__(self, name):
            self.npu_stream = name

        def wait_event(self, event):
            assert current is self
            history.append((self.npu_stream, "wait", event))

        def record_event(self):
            assert current is self
            event = len(events)
            history.append((self.npu_stream, "record", event))
            return event

    @contextmanager
    def scope(s):
        nonlocal current
        assert current is None
        current = s
        try:
            yield
        finally:
            current = None

    def replay():
        assert current is streams[1]
        history.append((1, "replay"))
        graph.run()

    streams = [Stream(i) for i in range(3)]
    conv.enqueue(graph, inputs, snapshots, streams, scope, replay, events)
    order = []
    for i in range(len(conv.PLAN)):
        if i:
            order.append((0, "wait", 3 * i - 1))
        order.extend(
            [
                (0, "record", 3 * i),
                (1, "wait", 3 * i),
                (1, "replay"),
                (1, "record", 3 * i + 1),
                (2, "wait", 3 * i + 1),
                (2, "record", 3 * i + 2),
            ]
        )
    assert history == order and len(events) == 39
    conv.compare(expected, snapshots, conv.PLAN)
    with pytest.raises(ValueError, match="independent"):
        conv.enqueue(graph, inputs, snapshots, [streams[0]] * 3, scope, replay, [])
