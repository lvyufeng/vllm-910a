# SPDX-License-Identifier: Apache-2.0
"""CPU controls for the opt-in 910A output projection and TP sum."""

import sys
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from tools import ri_projection_910a as projection
from tools.fast_worker_910a import validate_reports


class AscendUnquantizedLinearMethod:
    pass


class Layer:
    def __init__(self, scale=1):
        self.weight = torch.eye(4, dtype=torch.float16) * scale
        self.bias = self.custom_op = None
        self.input_is_parallel = self.reduce_results = self.return_bias = True
        self.tp_rank, self.tp_size = 0, 4
        self.quant_method = AscendUnquantizedLinearMethod()

    def forward(self, x, **kwargs):
        return torch.nn.functional.linear(x, self.weight) * 4, None


@pytest.fixture
def comm(monkeypatch):
    stream = NS(npu_stream=24)
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda _: stream), raising=False)

    def reduce(x, *, stream):
        assert stream.npu_stream == 24
        return x * 4

    return NS(device=torch.device("cpu"), all_reduce=reduce)


def test_projection_rebinds_input_and_preserves_prior_outputs(comm):
    op = projection.ProjectionReplay(comm, True, record=lambda region: nullcontext(region.compute))
    a, b = Layer(), Layer(2)
    x = torch.arange(8, dtype=torch.float16).reshape(2, 4)
    original = x.clone()
    first, bias = op(a, a.forward, False, x)
    assert bias is None and torch.equal(x, original)
    second, _ = op(a, a.forward, False, -x)
    third, _ = op(b, b.forward, True, x[:1])
    assert torch.equal(first, original * 4) and torch.equal(second, -first)
    assert torch.equal(third, original[:1] * 8)
    assert torch.equal(op(a, a.forward, False, x.repeat(2, 1))[0], first.repeat(2, 1))
    assert torch.equal(op(a, a.forward, False, x, scatter=True)[0], first)
    assert op.stats() == dict(calls=3, verify_calls=3, draft_calls=1, sites=2, graphs=2, fallbacks=2)
    op.close()
    assert not op.graphs


@pytest.mark.parametrize("failure", ["unwritten", "wrong_sum", "nonfinite", "address"])
def test_tp_guard_rejects_stale_or_invalid_result(comm, failure):
    events = []

    @contextmanager
    def record(region):
        region.compute()  # warmup must never count as a successful replay
        try:
            yield (lambda: None) if failure == "unwritten" else region.compute
        finally:
            events.append("closed")

    op = projection.ProjectionReplay(comm, False, record=record)
    layer = Layer()
    x = torch.ones(1, 4, dtype=torch.float16)
    if failure == "wrong_sum":
        comm.all_reduce = lambda x, *, stream: x * 3
    if failure == "nonfinite":
        x.fill_(float("inf"))
    if failure == "address":
        op(layer, layer.forward, False, x)
        layer.weight.data = layer.weight.clone()
    with pytest.raises(RuntimeError, match="differs|weight changed"):
        op(layer, layer.forward, False, x)
    assert not op.graphs and events == ["closed"]
    with pytest.raises(RuntimeError, match="Closed"):
        op(layer, layer.forward, False, x)


def model(draft):
    def block(i):
        layer = Layer()
        layer.weight = torch.empty((2048, 1024), dtype=torch.float16, device="meta")
        if i % 4 == 3:
            return NS(self_attn=NS(o_proj=layer))
        return NS(linear_attn=NS(out_proj=layer))

    target = NS(model=NS(layers=[block(i) for i in range(40)]))
    mtp = NS(model=NS(model=NS(layers=[block(3)]))) if draft else None
    return NS(get_model=lambda: target, speculator=mtp)


@pytest.mark.parametrize("draft", [False, True])
def test_resolve_target_and_optional_draft_sites(draft):
    runner = model(draft)
    group = NS(world_size=4, rank_in_group=0)
    sites = projection._sites(runner, group)
    assert len(sites) == 40 + int(draft) and sites[-1][1] is draft
    sites[-1][0].reduce_results = False
    with pytest.raises(ValueError, match="plain TP"):
        projection._sites(runner, group)


def test_requires_full_target_and_draft_coverage():
    report = dict(calls=81, verify_calls=41, graphs=41, sites=41, draft_calls=1, fallbacks=41)
    replies = [(i, {"ri_projection": dict(report)}) for i in range(8)]
    options = {"ri_projection": "mtp"}
    validate_reports(replies, 8, options, False)
    for key, value in (("sites", 40), ("draft_calls", 0), ("verify_calls", 40), ("fallbacks", 11)):
        replies[7][1]["ri_projection"] = dict(report, **{key: value})
        with pytest.raises(RuntimeError, match="coverage"):
            validate_reports(replies, 8, options, False)


def test_private_group_lifetime_and_failure_cleanup(monkeypatch):
    group = NS(cpu_group=object(), world_size=4, rank_in_group=0, device_communicator=NS())
    events = []
    runner = model(False)
    sites = projection._sites(runner, group)
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    fake = NS(device=lambda *args: torch.device("meta"), npu=torch.npu, float16=torch.float16)
    monkeypatch.setattr(projection, "torch", fake)
    monkeypatch.setitem(sys.modules, "vllm.distributed", NS(get_tp_group=lambda: group))

    def build(cpu_group, device, library_path):
        assert cpu_group is group.cpu_group and library_path == "libhccl.so"
        assert all("forward" not in vars(site) for site, _ in sites)
        return NS(available=True, disabled=False, world_size=4, rank=0, close=lambda: events.append("comm"))

    module = "vllm_ascend.distributed.device_communicators.pyhccl"
    monkeypatch.setitem(sys.modules, module, NS(PyHcclCommunicator=build))
    with ExitStack() as stack:
        op = projection.attach(stack, runner, False)
        assert all("forward" in vars(site) for site, _ in sites)
        op.stack.callback(lambda: events.append("record"))
    assert all("forward" not in vars(site) for site, _ in sites)
    assert events == ["record", "comm"]
