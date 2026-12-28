# SPDX-License-Identifier: Apache-2.0
"""Check the INT8 head replay contract without importing ACL or torch_npu."""

import ctypes as ct
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
import torch

from tools import ri_int8_910a as ri


class Head:
    device = torch.device("cpu")
    hidden, vocab = 32, 64

    def __init__(self):
        self.calls = 0
        self.stream = NS(npu_stream=123, synchronize=lambda: None)
        self.weight = torch.ones(64, 32, dtype=torch.int8)
        self.scales = torch.ones(64, dtype=torch.float16)
        self.az = torch.zeros((1, 16, 32), dtype=torch.int8)
        self.sx = torch.zeros((16, 8))
        self.params = {}

    def __call__(self, x):
        self.calls += 1
        if len(x) not in self.params:
            self.params[len(x)] = (torch.tensor([len(x), 32]), torch.tensor([len(x), 64, 32, 1, 64]))
        self.az.fill_(1)
        self.sx.fill_(1)
        return torch.cat((x.float(), -x.float()), 1)


@pytest.fixture
def head(monkeypatch):
    op = Head()
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            current_device=lambda: None,
            current_stream=lambda d: op.stream,
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )
    return op


@pytest.mark.parametrize("verify", [False, True])
def test_graph_owns_all_eight_addresses_and_reuses_rows(head, verify):
    closed = []

    @contextmanager
    def record(graph):
        assert len(graph.addresses) == 8
        assert graph.addresses == tuple(t.data_ptr() for t in graph.tensors)
        assert graph.tensors[3] is head.weight and graph.tensors[4] is head.scales
        assert graph.tensors[6] is head.params[len(graph.x)][0]

        def run():
            x = graph.x.float()
            if verify:
                assert graph.out.isnan().all() and not head.az.any() and not head.sx.any()
            graph.out.copy_(torch.cat((x, -x), 1))

        try:
            yield run
        finally:
            closed.append(len(graph.x))

    replay = ri.HeadReplay(head, verify, record=record)
    x = torch.arange(16 * 33).reshape(16, 33).half()[:, 1:]
    first = replay(x[:2])
    assert replay.graphs[2][0].x.data_ptr() != x.data_ptr()
    for n in (1, 5, 16, 2):
        y = replay(-x[:n])
        assert torch.equal(y[:, :32], -x[:n].float())
    assert torch.equal(first[:, :32], x[:2].float()) and first.data_ptr() != y.data_ptr()
    assert head.calls == (5 if verify else 4)
    assert replay.stats() == dict(calls=5, rows=26, verify_calls=head.calls, shapes=[1, 2, 5, 16])
    replay.close()
    replay.close()
    assert closed == [16, 5, 1, 2] and not replay.graphs
    with pytest.raises(RuntimeError, match="Inactive"):
        replay(x)


def test_invalid_head_inputs_and_stream_do_not_initialize(head, monkeypatch):
    replay = ri.HeadReplay(head)
    for bad in (
        torch.zeros(1, 32),
        torch.zeros(1, 31).half(),
        torch.zeros(17, 32).half(),
        torch.zeros(0, 32).half(),
    ):
        with pytest.raises(ValueError, match="1..16"):
            replay(bad)
    x = torch.zeros(1, 32).half()
    monkeypatch.setattr(torch.npu, "current_stream", lambda d: NS(npu_stream=456))
    with pytest.raises(RuntimeError, match="stream changed"):
        replay(x)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    with pytest.raises(RuntimeError, match="task queue"):
        replay(x)
    with pytest.raises(RuntimeError, match="TASK_QUEUE_ENABLE"):
        ri.HeadReplay(head)
    assert head.calls == 0


@pytest.mark.parametrize("fault", ["stale", "sign", "weight", "param", "storage"])
def test_mismatch_or_stale_addresses_disable_replay(head, fault):
    @contextmanager
    def record(graph):
        def run():
            if fault != "stale":
                graph.out.copy_(torch.cat((graph.x.float(), -graph.x.float()), 1))
            if fault == "sign":
                graph.out[0, 0] = -0.0

        yield run

    replay = ri.HeadReplay(head, record=record)
    x = torch.zeros(1, 32).half()
    if fault in ("weight", "param", "storage"):
        replay(x)
        if fault == "param":
            head.params[1] = tuple(p.clone() for p in head.params[1])
        elif fault == "weight":
            head.weight = head.weight.clone()
        else:
            head.weight.data = head.weight.clone()
    with pytest.raises(RuntimeError, match="bitwise|storage changed"):
        replay(x)
    assert replay.closed and not replay.graphs


def test_native_block_passes_all_addresses_and_rejects_record_failure(head, monkeypatch):
    x = torch.ones(2, 32).half()
    head(x)
    graph = ri._HeadGraph(head, x)
    invoked = []

    def submit(block, size, rows, buffers, count, stream):
        assert size == ct.sizeof(block) == 96 and rows == 2 and count == 8 and stream == 99
        assert tuple(buffers) == graph.addresses
        invoked.append(True)
        return 17

    @contextmanager
    def capture(acl, record, stream, sync_each):
        assert stream is head.stream and not sync_each
        record(99)
        yield

    head.lib = NS(head_record_bytes=lambda: 96, head_record=submit)
    monkeypatch.setattr(ri, "_Acl", object)
    monkeypatch.setattr(ri, "model_ri", capture)
    with pytest.raises(RuntimeError, match="head_record failed: 17"), ri._record_head(graph):
        pytest.fail("failed record became executable")
    assert invoked == [True]
