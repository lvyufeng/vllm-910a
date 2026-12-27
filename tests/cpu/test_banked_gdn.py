"""Compare the private paired-state graph to an independent eager GDN trajectory on CPU."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

from tools import probe_banked_gdn_910a as bank


@pytest.fixture(scope="module")
def gdn():
    return load_overlay("attention/gdn_910a.py")


def case():
    rng = torch.Generator().manual_seed(419)

    def random(*shape):
        return torch.randn(*shape, generator=rng).mul_(0.3).half()

    layer = NS(
        conv_kernel_size=4,
        conv1d=NS(weight=random(1024, 1, 4), bias=None),
        norm=NS(activation="sigmoid", norm_before_gate=True, group_size=None, weight=random(128), eps=1e-6),
        dt_bias=random(4),
        A_log=random(4).float(),
    )
    pages = random(4, 4, 1024)
    states = random(4, 2, 4, 128, 128).float()
    pages[0].view(torch.int16)[0, 0] = -32768
    states[0].view(torch.int32)[0, 0, 0, 0] = 0x7FC01234
    # The first use of a bank must discard all previous contents, including stale NaNs.
    pages[1:].fill_(float("nan"))
    states[1:].fill_(float("nan"))
    return layer, pages, states


def test_dual_column_recovery_writes_and_stream_snapshots(gdn):
    layer, pages, states = case()
    graph = bank.BankedStep(layer, pages, states)
    inputs, snapshots = [], []
    rng = torch.Generator().manual_seed(11)
    for entry in bank.PLAN:
        x = torch.randn((2, 1544), generator=rng).half()
        if not entry[0]:
            x.fill_(float("nan"))
        inputs.append((torch.tensor(entry, dtype=torch.int32), x))
        snapshots.append((torch.empty_like(pages), torch.empty_like(graph.out), torch.empty_like(states)))
    expected = bank.oracle(gdn, layer, pages, states, [x for _, x in inputs], bank.PLAN)
    events = []
    streams = [NS(npu_stream=i, record_event=object, wait_event=lambda e: None) for i in range(3)]
    buffers = [t for obj in (graph, graph.conv, graph.step) for t in vars(obj).values() if torch.is_tensor(t)]
    addresses = [t.data_ptr() for t in buffers]
    bank.conv.enqueue(graph, inputs, snapshots, streams, nullcontext, graph.run, events)
    assert [t.data_ptr() for t in buffers] == addresses and len(events) == 39
    assert bank.compare(expected, snapshots, bank.PLAN) == dict(steps=13, empty=3, first=2, second=3, writes=20)
    assert states[1:].isnan().all() and pages[1:].isnan().all()
    old_pages, old_states = pages, states
    for entry, (window, out, state), (_, x) in zip(bank.PLAN, snapshots, inputs, strict=True):
        logical = entry[0]
        for index in range(4):
            if not logical or index != entry[logical]:
                assert bank.conv._bitwise_equal(state[index], old_states[index])
                assert bank.conv._bitwise_equal(window[index], old_pages[index])
            else:
                assert state[index].isfinite().all() and not torch.equal(state[index, 0], state[index, 1])
                assert torch.equal(window[index, 2:], x[:, :1024])
                if entry[3] == 0:
                    assert not window[index, :2].view(torch.uint8).any()
        if not logical:
            assert not out.view(torch.uint8).any()
        old_pages, old_states = window, state
    with pytest.raises(ValueError, match="Incomplete"):
        bank.compare(expected[:-1], snapshots[:-1], bank.PLAN)
    for col, label in enumerate(("window", "output", "states")):
        snapshots[3][col].view(torch.uint8).flatten()[0] ^= 1
        with pytest.raises(AssertionError, match=f"Step 3: {label}"):
            bank.compare(expected, snapshots, bank.PLAN)
        snapshots[3][col].view(torch.uint8).flatten()[0] ^= 1


def test_rejected_draft_does_not_leak_into_either_next_state(gdn):
    layer, pages, states = case()
    rng = torch.Generator().manual_seed(64)
    rows = [torch.randn((2, 1544), generator=rng).half() for _ in range(2)]
    altered = [t.clone() for t in rows]
    altered[0][1].neg_()
    for resume in (1, 2):
        plan = [(1, 1, 2, 0), (1, 1, 2, resume)]
        end = []
        for inputs in (rows, altered):
            graph = bank.BankedStep(layer, pages, states)
            expected = bank.oracle(gdn, layer, pages, states, inputs, plan)
            got = []
            for step, x in zip(plan, inputs, strict=True):
                graph.x.copy_(x)
                graph.meta.copy_(torch.tensor(step, dtype=torch.int32))
                graph.run()
                got.append((graph.pages.clone(), graph.out.clone(), graph.states.clone()))
            bank.compare(expected, got, plan)
            end.append((graph.pages[1], graph.out, *graph.states[1]))
        assert all(torch.equal(a, b) == (resume == 1) for a, b in zip(*end, strict=True))


@pytest.mark.parametrize("entry", [(1, 2, 3, 2), (0, 1, 3, 1), (1, 1, 3, 3), (2, 1, 3, True), (2, 1, 2, -1)])
def test_validate_recovery_before_capture(entry):
    with pytest.raises(ValueError):
        bank.validate([(1, 1, 3, 0), entry])


def test_reject_wrong_precision_or_gate():
    layer, pages, states = case()
    with pytest.raises(ValueError, match="TP8"):
        bank.BankedStep(layer, pages, states.half())
    layer.norm.activation = "silu"
    with pytest.raises(ValueError, match="sigmoid"):
        bank.BankedStep(layer, pages, states)
