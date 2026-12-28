# SPDX-License-Identifier: Apache-2.0
"""CPU mocks for the explicit FP16 expert model-RI graph."""

import ctypes as ct
import gc
import importlib.util
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay


def make_layer():
    return NS(
        # The mock never dereferences weights. Only their identity and address matter.
        w13_weight=torch.empty(1, dtype=torch.float16),
        w2_weight=torch.empty(1, dtype=torch.float16),
        moe_config=NS(num_experts=256, has_bias=False),
        router=NS(eplb_state=None),
        apply_router_weight_on_input=False,
    )


def make_inputs(rows=1):
    generator = torch.Generator().manual_seed(17 + rows)
    x = torch.randn(rows, 2048, generator=generator).half()
    if rows:
        ids = torch.stack([torch.randperm(256, generator=generator)[:8] for _ in range(rows)]).to(torch.int32)
    else:
        ids = torch.empty((0, 8), dtype=torch.int32)
    weights = torch.rand(rows, 8, generator=generator).softmax(-1)
    return x, weights, ids


class FakeStream:
    def __init__(self):
        self.npu_stream = 123
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


class FakeContext:
    def __init__(self, host, region, execution):
        self.host = host
        self.region = region
        self.execution = execution
        self.closed = 0

    def __enter__(self):
        self.host.records.append(self.region)
        self.region["record"](getattr(self.execution, "npu_stream", self.execution))

        def replay():
            graph = self.region["graph"]
            padded = graph.rows * graph.top_k
            total = graph.weights[:padded].float().reshape(graph.rows, graph.top_k).sum(-1, keepdim=True)
            graph.out.copy_((graph.x.float() * total).half())
            self.host.replays.append(self.region)

        self.host.last_context = self
        self.host.last_replay = replay
        return replay

    def __exit__(self, *exc):
        if not self.closed:
            self.host.closed += 1
            self.closed += 1
        if getattr(self.host, "last_context", None) is self:
            self.host.last_replay = None
        return False


class FakeBackend:
    def __init__(self):
        self.records = []
        self.replays = []
        self.closed = 0
        self.last_context = None
        self.last_replay = None

    def __call__(self, region, execution):
        context = FakeContext(self, region, execution)
        return context


class FakeRawLibrary:
    def __init__(self):
        self.calls = []
        self.sizes = []
        self.runs = []

    def fused_moe_record_bytes(self):
        return 128

    def fused_moe_record(self, commands, size, rows, intermediate, hidden, experts, pointers, count, stream):
        self.sizes.append(size)
        buffers = tuple(ct.cast(pointers[k], ct.c_void_p).value for k in range(count))
        self.calls.append((rows, intermediate, hidden, experts, buffers, commands))
        return 0

    def fused_moe_run(self, *args):
        self.runs.append(args)
        return 0


@pytest.fixture()
def modules():
    moe = load_overlay("ops/fused_moe/moe_910a.py")
    eager = load_overlay("ops/fused_moe/fused_fp16_910a.py")
    moe.set_fused_executor(None)
    yield moe, eager
    moe.set_fused_executor(None)


@pytest.fixture()
def ri():
    path = Path(__file__).resolve().parents[2] / "tools" / "ri_experts_910a.py"
    spec = importlib.util.spec_from_file_location("ri_experts_910a_cpu", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ri_experts_910a_cpu"] = module
    spec.loader.exec_module(module)
    return module


def setup_fake(modules, ri, monkeypatch, *, verify=False):
    moe, eager = modules
    stream = FakeStream()
    backend = FakeBackend()
    library = FakeRawLibrary()
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            current_device=lambda: 0,
            current_stream=lambda device=None: stream,
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", NS(get_npu_format=lambda tensor: 2))

    def inspect(layer, x, weights, ids):
        return None, (layer.w13_weight, layer.w2_weight, x.shape[0], ids.shape[1], 64, 2048)

    def validate(ids):
        host = ids.cpu().long()
        if (host < 0).any() or (host >= 256).any():
            raise ValueError("expert ID outside [0, 256)")

    def launch(layer, x, weights, ids, w13, w2, rows, top_k, intermediate, hidden):
        return (x.float() * weights.float().sum(-1, keepdim=True)).half()

    monkeypatch.setattr(eager.RoutedExpertsFP16, "_device_reason", lambda *args: None)
    monkeypatch.setattr(
        eager.RoutedExpertsFP16,
        "_launch",
        lambda self, layer, x, weights, ids, w13, w2, rows, top_k, intermediate, hidden: launch(
            layer, x, weights, ids, w13, w2, rows, top_k, intermediate, hidden
        ),
    )
    executor = ri.ExpertGraphReplay(
        NS(_lib=library),
        verify=verify,
        reference=lambda layer, x, weights, ids: launch(
            layer, x, weights, ids, layer.w13_weight, layer.w2_weight, x.shape[0], ids.shape[1], 64, 2048
        ),
        path="fake.so",
        eager_fused=eager,
        record=backend,
    )
    monkeypatch.setattr(executor._fused_module, "_inspect", inspect)
    monkeypatch.setattr(executor._fused_module, "_validate_routes", validate)
    return executor, backend, library, stream, eager, launch


def test_first_call_records_persistent_owned_state(modules, ri, monkeypatch):
    executor, backend, library, stream, eager, launch = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    x, weights, ids = make_inputs(1)
    output = executor(layer, x, weights, ids)
    expected = launch(layer, x, weights, ids, layer.w13_weight, layer.w2_weight, 1, 8, 64, 2048)
    assert torch.equal(output, expected)
    current = executor.stats()
    assert current["calls"] == 1 and current["first_checks"] == 1 and current["errors"] == 0
    assert current["graphs"] == 1 and current["recorded"] == 1
    graph = executor._graphs[(id(layer), 1)]
    assert graph.w13 is layer.w13_weight and graph.w2 is layer.w2_weight
    assert graph.w13.data_ptr() == layer.w13_weight.data_ptr()
    assert graph.w2.data_ptr() == layer.w2_weight.data_ptr()
    assert graph.x is not x and graph.out.data_ptr() != output.data_ptr()
    assert graph.act.shape == (8, 64) and graph.params_gu.tolist() == [1, 8, 64, 2048, 16]
    assert graph.params_dn.tolist() == [1, 8, 64, 2048, 128]
    assert graph.commands is not None and graph.pointers is not None and len(graph.pointers) == 9
    assert len(library.calls) == 1 and library.sizes == [128]
    recorded = library.calls[0]
    assert recorded[:4] == (1, 64, 2048, 256)
    assert recorded[4] == tuple(t.data_ptr() for t in graph.buffers())
    assert recorded[4][0] != x.data_ptr()
    assert recorded[4][3] == layer.w13_weight.data_ptr()
    assert stream.syncs >= 1
    assert graph.stream is stream


def test_replay_changes_routes_without_recording(modules, ri, monkeypatch):
    executor, backend, library, stream, _, launch = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    x1, weights1, ids1 = make_inputs(1)
    x2, weights2, ids2 = make_inputs(1)
    ids2 = 255 - ids2
    x2.neg_()
    first = executor(layer, x1, weights1, ids1)
    second = executor(layer, x2, weights2, ids2)
    assert torch.equal(second, launch(layer, x2, weights2, ids2, layer.w13_weight, layer.w2_weight, 1, 8, 64, 2048))
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(executor._graphs[(id(layer), 1)].ids, ids2.flatten())
    current = executor.stats()
    assert current["calls"] == 2 and current["graphs"] == 1 and current["recorded"] == 1
    assert len(backend.replays) == 2 and len(library.calls) == 1


def test_t2_and_two_layers_have_separate_graphs(modules, ri, monkeypatch):
    executor, _, library, _, _, launch = setup_fake(modules, ri, monkeypatch)
    layer_a, layer_b = make_layer(), make_layer()
    x1, w1, ids1 = make_inputs(1)
    x2, w2, ids2 = make_inputs(2)
    out_a = executor(layer_a, x1, w1, ids1)
    out_b = executor(layer_b, x2, w2, ids2)
    assert torch.equal(out_a, launch(layer_a, x1, w1, ids1, layer_a.w13_weight, layer_a.w2_weight, 1, 8, 64, 2048))
    assert torch.equal(out_b, launch(layer_b, x2, w2, ids2, layer_b.w13_weight, layer_b.w2_weight, 2, 8, 64, 2048))
    assert executor.stats()["graphs"] == 2 and executor.stats()["recorded"] == 2
    assert len(library.calls) == 2
    graph = executor._graphs[(id(layer_b), 2)]
    assert graph.params_gu.tolist() == [2, 8, 64, 2048, 16]
    assert graph.params_dn.tolist() == [2, 8, 64, 2048, 128]


def test_verify_every_call_and_mismatch_count(modules, ri, monkeypatch):
    executor, backend, _, _, _, _ = setup_fake(modules, ri, monkeypatch, verify=True)
    layer = make_layer()
    x, weights, ids = make_inputs(1)
    executor(layer, x, weights, ids)
    executor(layer, x, weights, ids)
    current = executor.stats()
    assert current["calls"] == 2 and current["verify_calls"] == 2 and current["errors"] == 0
    original_eager_call = executor.eager.__class__.__call__
    monkeypatch.setattr(
        executor.eager.__class__,
        "__call__",
        lambda self, *args: original_eager_call(self, *args) + 1,
    )
    with pytest.raises(RuntimeError, match="bitwise"):
        executor(layer, x, weights, ids)
    current = executor.stats()
    assert current["errors"] == 1 and current["verify_mismatches"] >= 1


def test_weight_identity_and_address_drift_are_detected(modules, ri, monkeypatch):
    executor, backend, _, _, _, _ = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    x, weights, ids = make_inputs(1)
    executor(layer, x, weights, ids)
    layer.w13_weight = torch.zeros_like(layer.w13_weight)
    with pytest.raises(RuntimeError, match="identity"):
        executor(layer, x, weights, ids)
    assert executor.stats()["errors"] == 1


def test_stream_guard_rejects_implicit_stream_change(modules, ri, monkeypatch):
    executor, backend, _, _, _, _ = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    x, weights, ids = make_inputs(1)
    executor(layer, x, weights, ids)
    other = FakeStream()
    other.npu_stream = 234
    monkeypatch.setattr(torch.npu, "current_stream", lambda device: other)
    with pytest.raises(RuntimeError, match="recorded stream"):
        executor(layer, x, weights, ids)
    assert executor.stats()["errors"] == 1


def test_unsupported_shapes_task_queue_and_device_reasons_fallback(modules, ri, monkeypatch):
    executor, _, _, _, _, _ = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    for rows in (0, 3):
        x, weights, ids = make_inputs(rows)
        assert executor(layer, x, weights, ids) is None
    assert executor.stats()["fallback_reasons"].get("shape") == 2
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    x, weights, ids = make_inputs(1)
    assert executor(layer, x, weights, ids) is None
    assert executor.stats()["fallback_reasons"].get("task_queue") == 1
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    executor.eager._device_reason = lambda *args: "capture"
    assert executor(layer, x, weights, ids) is None
    assert executor.stats()["fallback_reasons"].get("capture") == 1
    assert executor.stats()["calls"] == 0 and executor.stats()["graphs"] == 0


def test_bad_route_raises_before_graph(modules, ri, monkeypatch):
    executor, backend, library, _, _, _ = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    x, weights, ids = make_inputs(1)
    ids = ids.clone()
    ids[0, 0] = 256
    with pytest.raises(ValueError, match="outside"):
        executor(layer, x, weights, ids)
    assert executor.stats()["errors"] == 1
    assert executor.stats()["calls"] == 0 and not backend.records and not library.calls


def test_noop_replay_does_not_cache_an_unverified_graph(modules, ri, monkeypatch):
    executor, backend, _, _, _, _ = setup_fake(modules, ri, monkeypatch)
    monkeypatch.setattr(FakeContext, "__enter__", lambda self: lambda: None)
    with pytest.raises(RuntimeError, match="bitwise"):
        executor(make_layer(), *make_inputs(1))
    assert backend.closed == 1 and not executor._graphs and not executor._contexts
    assert executor.stats()["calls"] == 0 and executor.stats()["first_checks"] == 0


def test_close_releases_static_tensors_and_contexts(modules, ri, monkeypatch):
    executor, backend, _, _, _, _ = setup_fake(modules, ri, monkeypatch)
    layer = make_layer()
    x, weights, ids = make_inputs(1)
    executor(layer, x, weights, ids)
    graph = executor._graphs[(id(layer), 1)]
    weak_x, weak_out = weakref.ref(graph.x), weakref.ref(graph.out)
    executor.close()
    gc.collect()
    assert weak_x() is None and weak_out() is None
    assert executor.stats()["graphs"] == 0
    assert backend.closed == 1
    with pytest.raises(RuntimeError, match="closed"):
        executor(layer, x, weights, ids)
    executor.close()


def test_install_uninstall_registers_and_restores(modules, ri, monkeypatch, tmp_path):
    moe, eager = modules
    path = tmp_path / "lib910a_fused_moe.so"
    path.write_bytes(b"")
    raw = FakeRawLibrary()
    monkeypatch.setattr(eager, "_load_library", lambda p: NS(_lib=raw))
    executor = NS(path=str(path.resolve()), verify=True)
    executor.closed = 0
    executor.close = lambda: setattr(executor, "closed", executor.closed + 1)
    executor.stats = lambda: {"calls": 0, "errors": 0, "verify_calls": 0}

    def set_executor(executor_value):
        moe.set_fused_executor(executor_value)
        fake_package.moe_910a._fused_executor = executor_value

    fake_package = NS(
        fused_fp16_910a=NS(_load_library=eager._load_library),
        moe_910a=NS(
            _apply_unquantized_moe_fp16=moe._apply_unquantized_moe_fp16,
            set_fused_executor=set_executor,
            _fused_executor=moe._fused_executor,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend", NS())
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", NS())
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe", fake_package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.fused_fp16_910a", fake_package.fused_fp16_910a)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.moe_910a", fake_package.moe_910a)
    monkeypatch.setattr(ri, "ExpertGraphReplay", lambda *args, **kwargs: executor)
    installed = ri.install(path, verify=True)
    assert installed is executor and fake_package.moe_910a._fused_executor is executor
    assert ri.install(path, verify=True) is installed
    assert ri.stats()["installed"] is True
    ri.uninstall()
    assert executor.closed == 1 and fake_package.moe_910a._fused_executor is None
    assert ri.stats()["installed"] is False


def test_probe_route_cases_and_env_guard(monkeypatch):
    from tools import probe_ri_experts_910a as probe

    cases = list(probe.route_cases(2, 5, torch.device("cpu")))
    assert len(cases) == 5 and all(ids.shape == (2, 8) for ids, _ in cases)
    assert torch.equal(cases[0][0], cases[-1][0])
    assert not torch.equal(cases[0][0], cases[1][0])
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setattr(sys, "argv", ["probe", "--library", __file__])
    with pytest.raises(SystemExit):
        probe.main()
