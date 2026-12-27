"""Regression tests for last-row MoE routing diagnostics in offline traces."""

import json
from collections import defaultdict
from copy import deepcopy

import pytest
import torch

from tools.compare_qwen4_logits import compare, compare_routes
from tools.qwen4_trace import ProbeWorker, record_layers, route_key


class FakeCPUMoE(torch.nn.Module):
    def __init__(self, width=4, num_experts=5, top_k=2, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(num_experts, width, generator=generator))
        self.num_experts, self.top_k = num_experts, top_k

    def forward(self, x):
        probs = (x @ self.weight.T).float().softmax(-1)
        self.last_probs = probs
        _values, indices = torch.topk(probs, k=self.top_k, dim=-1)
        return x * indices.float().sum(-1, keepdim=True)


class FakeLayer(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        self.mlp = FakeCPUMoE(seed=seed)

    def forward(self, x):
        return x, self.mlp(x), None


class FakeModel(torch.nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([FakeLayer(seed=i) for i in range(layers)])

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)[1]
        return x


def _expected_gap(probs_row, ids):
    mask = torch.zeros(probs_row.numel(), dtype=torch.bool)
    mask[ids] = True
    return float((probs_row[mask].min() - probs_row[~mask].max()).item())


def test_record_layers_records_actual_topk_ids_and_gap_for_last_row():
    torch.manual_seed(0)
    model = FakeModel(2)
    trace = defaultdict(list)
    original_topk, original_method = torch.topk, torch.Tensor.topk
    inputs = [torch.randn(3, 4), torch.randn(1, 4)]
    expected = defaultdict(list)
    with torch.no_grad():
        for x in inputs:
            hidden = x
            for i, layer in enumerate(model.model.layers):
                probs = (hidden @ layer.mlp.weight.T).float().softmax(-1)
                _values, ids = torch.topk(probs, k=layer.mlp.top_k, dim=-1)
                expected[route_key(i, "ids")].append(ids[-1])
                expected[route_key(i, "threshold_gap")].append(torch.tensor([_expected_gap(probs[-1], ids[-1])]))
                hidden = layer(hidden)[1]
    patched_during_forward = []
    handles = record_layers(model, trace)
    model.model.layers[0].mlp.register_forward_pre_hook(
        lambda *_: patched_during_forward.append(torch.topk is not original_topk)
    )
    assert torch.topk is original_topk and torch.Tensor.topk is original_method
    with torch.no_grad():
        for x in inputs:
            model(x)
    assert patched_during_forward == [True, True]
    for key, rows in expected.items():
        assert len(trace[key]) == len(rows) == 2
        for got, want in zip(trace[key], rows, strict=True):
            assert torch.equal(got, want), key
        assert trace[key][0].shape == rows[0].shape
    assert trace["layer.0.mlp"][0].shape == inputs[0].shape[1:]
    for handle in handles:
        handle.remove()
    assert torch.topk is original_topk and torch.Tensor.topk is original_method
    before = {key: len(rows) for key, rows in trace.items()}
    with torch.no_grad():
        model(inputs[0])
    assert {key: len(rows) for key, rows in trace.items()} == before


def test_moe_error_restores_both_topk_functions_before_trace_collection():
    model = FakeModel(1)
    original = torch.topk, torch.Tensor.topk
    handles = record_layers(model, defaultdict(list))
    try:
        with pytest.raises(RuntimeError, match="cannot be multiplied"):
            model(torch.zeros(1, 9))
        assert (torch.topk, torch.Tensor.topk) == original
    finally:
        for handle in handles:
            handle.remove()


class FakeExperts(torch.nn.Module):
    """Mimics an NPU expert wrapper that remaps selected IDs before dispatch."""

    def __init__(self, num_experts=5, top_k=2, remap=True):
        super().__init__()
        self.num_experts, self.top_k, self.remap = num_experts, top_k, remap
        self.calls = 0

    def _select_experts(self, hidden_states, router_logits):
        self.calls += 1
        probs = router_logits.float().softmax(-1)
        values, ids = torch.topk(probs, k=self.top_k, dim=-1)
        return values, (ids + 1) % self.num_experts if self.remap else ids


class FakeNPUMoE(torch.nn.Module):
    def __init__(self, seed=1, remap=True):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(5, 4, generator=generator))
        self.experts = FakeExperts(remap=remap)

    def forward(self, x):
        logits = x @ self.weight.T
        weights, ids = self.experts._select_experts(hidden_states=x, router_logits=logits)
        return x * (ids.float().sum(-1, keepdim=True) + weights.sum(-1, keepdim=True))


class FakeNPULayer(torch.nn.Module):
    def __init__(self, seed=1, remap=True):
        super().__init__()
        self.mlp = FakeNPUMoE(seed=seed, remap=remap)

    def forward(self, x):
        return x, self.mlp(x), None


def test_actual_dispatch_ids_take_precedence_over_topk_inference():
    torch.manual_seed(1)
    layer = FakeNPULayer()
    model = FakeModel(layers=0)
    model.model.layers = torch.nn.ModuleList([layer])
    experts = layer.mlp.experts
    trace = defaultdict(list)
    handles = record_layers(model, trace)
    x = torch.randn(3, 4)
    with torch.no_grad():
        model(x)
        probs = (x @ layer.mlp.weight.T).float().softmax(-1)
        _values, raw_ids = torch.topk(probs, k=2, dim=-1)
        mapped = (raw_ids + 1) % 5
    assert torch.equal(trace[route_key(0, "ids")][0], mapped[-1])
    assert not torch.equal(trace[route_key(0, "ids")][0], raw_ids[-1])
    # The top-k boundary gap belongs to the unmapped IDs, so do not borrow it.
    assert torch.isnan(trace[route_key(0, "threshold_gap")][0]).all()
    for handle in handles:
        handle.remove()
    assert "_select_experts" not in experts.__dict__

    direct_layer = FakeNPULayer(seed=2, remap=False)
    direct_model = FakeModel(layers=0)
    direct_model.model.layers = torch.nn.ModuleList([direct_layer])
    direct_trace = defaultdict(list)
    direct_handles = record_layers(direct_model, direct_trace)
    with torch.no_grad():
        direct_model(x)
        direct_probs = (x @ direct_layer.mlp.weight.T).float().softmax(-1)
        _values, direct_ids = torch.topk(direct_probs, k=2, dim=-1)
    assert torch.equal(direct_trace[route_key(0, "ids")][0], direct_ids[-1])
    assert direct_trace[route_key(0, "threshold_gap")][0].item() == pytest.approx(
        _expected_gap(direct_probs[-1], direct_ids[-1])
    )
    for handle in direct_handles:
        handle.remove()
    assert "_select_experts" not in direct_layer.mlp.experts.__dict__
    calls = experts.calls
    with torch.no_grad():
        experts._select_experts(hidden_states=x, router_logits=x @ layer.mlp.weight.T)
    assert experts.calls == calls + 1 and len(trace[route_key(0, "ids")]) == 1


def _base_trace():
    return {
        "logits": torch.tensor([[0.0, 3.0, 1.0, 5.0, 2.0], [2.0, 4.0, 0.0, 1.0, 3.0]]),
        "tokens": torch.tensor([3, 1]),
        "prompt_length": torch.tensor(2),
        "input_ids": torch.tensor([1, 2, 3]),
    }


def _with_routes(trace):
    trace["route.0.ids"] = torch.tensor([[0, 1], [1, 2]])
    trace["route.0.threshold_gap"] = torch.tensor([[0.2], [0.1]])
    trace["route.1.ids"] = torch.tensor([[2, 3], [3, 4]])
    trace["route.1.threshold_gap"] = torch.tensor([[0.0], [0.3]])
    return trace


def test_compare_reports_first_route_mismatch_order_and_ties():
    reference = _with_routes(_base_trace())
    report = compare(reference, deepcopy(reference))["routes"]
    assert report["compared"] and report["first_mismatch"] is None
    assert report["tie_selection_count"] == 1 and report["tie_mismatch_count"] == 0

    actual = deepcopy(reference)
    actual["route.0.ids"][1] = torch.tensor([1, 3])
    actual["route.0.threshold_gap"][1] = torch.tensor([0.05])
    actual["route.1.ids"][0] = torch.tensor([3, 4])
    actual["route.1.threshold_gap"][0] = torch.tensor([0.0])
    report = compare_routes(reference, actual)
    assert [(m["step"], m["layer"]) for m in report["mismatches"]] == [(0, 1), (1, 0)]
    first = report["first_mismatch"]
    assert (first["step"], first["layer"]) == (0, 1)
    assert first["same_set"] is False and first["tie"] is True
    assert [m["step"] for m in report["mismatches"] if m["tie"]] == [0]
    assert report["first_tie_mismatch"] == first
    assert report["tie_mismatch_count"] == 1

    reference2, actual2 = deepcopy(reference), deepcopy(actual)
    reference2["route.1.threshold_gap"][0] = torch.tensor([1e-7])
    actual2["route.1.threshold_gap"][0] = torch.tensor([2e-7])
    assert compare_routes(reference2, actual2)["first_mismatch"]["tie"] is False
    assert compare_routes(reference2, actual2, tie_tolerance=1e-6)["first_mismatch"]["tie"] is True

    order_actual = deepcopy(reference)
    order_actual["route.1.ids"][1] = torch.tensor([4, 3])
    order = compare_routes(reference, order_actual)
    assert order["first_mismatch"] is None
    assert order["first_order_mismatch"]["layer"] == 1
    assert order["order_only_mismatches"][0]["step"] == 1
    assert order["first_order_mismatch"]["same_set"] is True

    infinite = deepcopy(reference)
    infinite["route.0.threshold_gap"][0] = torch.tensor([float("inf")])
    infinite["route.0.threshold_gap"][1] = torch.tensor([float("nan")])
    report = compare_routes(reference, infinite)
    assert report["first_mismatch"] is None
    json.dumps(report, allow_nan=False)


def test_compare_keeps_legacy_traces_compatible():
    old_ref, old_actual = _base_trace(), _base_trace()
    report = compare(old_ref, old_actual)
    assert report["routes"] == {"compared": False, "reason": "no route records"}

    with_routes = _with_routes(_base_trace())
    mixed = compare(with_routes, old_actual)["routes"]
    assert mixed["compared"] is False and "only one trace" in mixed["reason"]

    bad = _with_routes(_base_trace())
    bad["route.0.ids"] = bad["route.0.ids"][:1]
    with pytest.raises(ValueError, match="route.0.ids"):
        compare(reference=bad, actual=with_routes)
    incomplete = _base_trace()
    incomplete["route.0.ids"] = torch.tensor([[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="Incomplete route"):
        compare_routes(incomplete, deepcopy(incomplete))


def test_probe_worker_saves_route_fields(tmp_path):
    tensors = pytest.importorskip("safetensors.torch")

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = FakeCPUMoE(width=1, seed=2)

        def forward(self, *, input_ids):
            x = input_ids[:, None].float()
            return x, self.mlp(x), None

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Decoder()])

        def forward(self, ids):
            return self.layers[0](input_ids=ids)[0]

    class Worker(ProbeWorker):
        rank = 0

        def get_model(self):
            return model

    model = torch.nn.Module()
    model.model = Backbone()
    model.logits_processor = torch.nn.Identity()
    worker = Worker()
    worker.start_qwen4_trace()
    for ids in ([1, 2], [3]):
        hidden = model.model.forward(torch.tensor(ids))
        model.logits_processor(hidden[-1:].expand(-1, 5))
    path = tmp_path / "routes.safetensors"
    worker.finish_qwen4_trace(str(path), [1, 2], [3, 4])
    data = tensors.load_file(path)
    assert data["route.0.ids"].shape == (2, 2)
    assert data["route.0.threshold_gap"].shape == (2, 1)
