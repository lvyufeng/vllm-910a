"""CPU tests for the optional fused FP16 routed-expert executor."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay


def small_layer(experts=4, hidden=8, intermediate=2, **attrs):
    layer = NS(
        w13_weight=torch.randn(experts, 2 * intermediate, hidden).half(),
        w2_weight=torch.randn(experts, hidden, intermediate).half(),
        moe_config=NS(num_experts=experts, has_bias=False),
        router=NS(eplb_state=None),
        apply_router_weight_on_input=False,
    )
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


def meta_layer(experts=256, hidden=2048, intermediate=64, **attrs):
    layer = NS(
        w13_weight=torch.empty(experts, 2 * intermediate, hidden, dtype=torch.float16, device="meta"),
        w2_weight=torch.empty(experts, hidden, intermediate, dtype=torch.float16, device="meta"),
        moe_config=NS(num_experts=experts, has_bias=False),
        router=NS(eplb_state=None),
        apply_router_weight_on_input=False,
    )
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


@pytest.fixture()
def modules():
    moe = load_overlay("ops/fused_moe/moe_910a.py")
    fused = load_overlay("ops/fused_moe/fused_fp16_910a.py")
    moe.set_fused_executor(None)
    try:
        yield moe, fused
    finally:
        fused.uninstall()
        moe.set_fused_executor(None)


def test_import_is_side_effect_free(monkeypatch):
    loaded = []
    monkeypatch.setattr("ctypes.CDLL", lambda *args, **kwargs: loaded.append(args))
    fused = load_overlay("ops/fused_moe/fused_fp16_910a.py")
    assert loaded == []
    assert fused._EXECUTOR is None
    current = fused.stats()
    assert current["installed"] is False and current["calls"] == 0 and current["path"] is None


def test_install_uninstall_and_fallback_counting(modules, monkeypatch, tmp_path):
    moe, fused = modules
    library = tmp_path / "lib910a_fused_moe.so"
    library.write_bytes(b"")
    loaded = []
    monkeypatch.setattr(fused, "_load_library", lambda path: loaded.append(path) or object())
    layer = small_layer()
    x = torch.randn(3, 8).half()
    weights = torch.rand(3, 2, dtype=torch.float32)
    ids = torch.tensor([[0, 3], [2, 1], [1, 0]], dtype=torch.int32)
    expected = moe._apply_unquantized_moe_fp16(layer, x, weights, ids)

    executor = fused.install(library, verify=False)
    assert loaded == [library.resolve()] and moe._fused_executor is executor
    assert fused.install(library, verify=False) is executor and len(loaded) == 1
    actual = moe.apply_unquantized_moe_910a(layer, x, weights, ids)
    assert torch.equal(actual, expected)
    current = fused.stats()
    assert current["installed"] is True
    assert current["calls"] == 0 and current["attempts"] == 1 and current["fallback"] == 1
    assert current["fallback_reasons"] == {"weight_shape": 1}

    fused.uninstall()
    assert moe._fused_executor is None and fused.stats()["installed"] is False
    assert fused.stats()["calls"] == 0
    assert torch.equal(moe.apply_unquantized_moe_910a(layer, x, weights, ids), expected)


def test_missing_library_fails_before_installing(modules):
    _, fused = modules
    with pytest.raises(FileNotFoundError):
        fused.install("/definitely/missing/lib910a_fused_moe.so")


def test_hook_is_optional_and_can_be_disabled(modules):
    moe, _ = modules
    layer = small_layer()
    x = torch.randn(3, 8).half()
    weights = torch.rand(3, 2, dtype=torch.float32)
    ids = torch.tensor([[0, 3], [2, 1], [1, 0]], dtype=torch.int32)
    expected = moe._apply_unquantized_moe_fp16(layer, x, weights, ids)
    seen = []

    def fallback_hook(*args):
        seen.append(1)
        return None

    moe.set_fused_executor(fallback_hook)
    assert torch.equal(moe.apply_unquantized_moe_910a(layer, x, weights, ids), expected)
    assert seen == [1]

    marker = torch.zeros_like(x)
    moe.set_fused_executor(lambda *args: marker)
    assert moe.apply_unquantized_moe_910a(layer, x, weights, ids) is marker
    moe.set_fused_executor(None)


@pytest.mark.parametrize(
    "mutate,reason",
    [
        (lambda layer, x, weights, ids: None, "device"),
        (lambda layer, x, weights, ids: setattr(layer, "w13_weight", layer.w13_weight[:128]), "weight_shape"),
        (lambda layer, x, weights, ids: setattr(layer, "w2_weight", layer.w2_weight[..., :32]), "weight_shape"),
        (lambda layer, x, weights, ids: setattr(layer, "w13_weight", layer.w13_weight[..., :1024]), "weight_shape"),
        (lambda layer, x, weights, ids: setattr(layer, "w13_weight", layer.w13_weight.float()), "weight_dtype"),
        (lambda layer, x, weights, ids: setattr(layer.moe_config, "has_bias", True), "bias"),
        (lambda layer, x, weights, ids: setattr(layer, "apply_router_weight_on_input", True), "router"),
        (lambda layer, x, weights, ids: setattr(layer.router, "eplb_state", object()), "eplb"),
        (lambda layer, x, weights, ids: setattr(layer, "_ascend_moe_lora_context", object()), "lora"),
        (lambda layer, x, weights, ids: setattr(layer, "use_ep", True), "placement"),
        (lambda layer, x, weights, ids: setattr(layer, "activation", "gelu"), "activation"),
        (lambda layer, x, weights, ids: setattr(layer, "swigluoai_uninterleave", True), "activation"),
        (lambda layer, x, weights, ids: None, "routes"),
    ],
)
def test_inspect_rejects_unsupported_layers_and_shapes(mutate, reason, modules):
    _, fused = modules
    layer = meta_layer()
    x = torch.empty(2, 2048, dtype=torch.float16, device="meta")
    weights = torch.empty(2, 8, dtype=torch.float16, device="meta")
    ids = torch.empty(2, 8, dtype=torch.int32, device="meta")
    # Build a fresh row-count case for the routes branch.
    if reason == "routes":
        ids = ids[:, :4]
    else:
        mutate(layer, x, weights, ids)
    actual, info = fused._inspect(layer, x, weights, ids)
    assert actual == reason and info is None


def test_inspect_accepts_real_geometry_on_device(modules):
    _, fused = modules
    layer = meta_layer()
    x = torch.empty(2, 2048, dtype=torch.float16, device="meta")
    weights = torch.empty(2, 8, dtype=torch.float16, device="meta")
    ids = torch.empty(2, 8, dtype=torch.int32, device="meta")
    reason, info = fused._inspect(layer, x, weights, ids)
    assert reason == "device" and info is None
    # Shape-only checks happen before the device check.
    ids = torch.empty(17, 8, dtype=torch.int32, device="meta")
    x = torch.empty(17, 2048, dtype=torch.float16, device="meta")
    weights = torch.empty(17, 8, dtype=torch.float16, device="meta")
    assert fused._inspect(layer, x, weights, ids)[0] == "slots"
    ids = torch.empty(0, 8, dtype=torch.int32, device="meta")
    x = torch.empty(0, 2048, dtype=torch.float16, device="meta")
    weights = torch.empty(0, 8, dtype=torch.float16, device="meta")
    assert fused._inspect(layer, x, weights, ids)[0] == "empty"
    ids = torch.empty(2, 8, dtype=torch.float32, device="meta")
    x = torch.empty(2, 2048, dtype=torch.float16, device="meta")
    weights = torch.empty(2, 8, dtype=torch.float16, device="meta")
    assert fused._inspect(layer, x, weights, ids)[0] == "routes_dtype"


def test_route_ids_are_validated_before_any_launch(modules, monkeypatch):
    _, fused = modules
    executor = fused.RoutedExpertsFP16(None)
    fused._validate_routes(torch.tensor([[0, 255]], dtype=torch.int32))
    for bad in ([[-1, 0]], [[0, 256]], [[7, 1000]]):
        with pytest.raises(ValueError, match="outside"):
            fused._validate_routes(torch.tensor(bad, dtype=torch.int64))

    layer = small_layer()
    x = torch.randn(1, 8).half()
    weights = torch.rand(1, 2).half()
    ids = torch.tensor([[-1, 0]], dtype=torch.int32)
    monkeypatch.setattr(fused, "_inspect", lambda *args: (None, (layer.w13_weight, layer.w2_weight, 1, 2, 2, 8)))
    executor._device_reason = lambda *args: None
    with pytest.raises(ValueError, match="outside"):
        executor(layer, x, weights, ids)
    assert executor._stats["attempts"] == 1
    assert executor._stats["calls"] == executor._stats["fallback"] == 0
    assert executor._stats["errors"] == 1


def test_device_reason_falls_back_for_format_capture_and_device(modules, monkeypatch):
    _, fused = modules
    executor = fused.RoutedExpertsFP16(None)
    state = {"format": 2, "capturing": False, "current": 0}
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        NS(get_npu_format=lambda tensor: state["format"]),
    )
    monkeypatch.setattr(
        torch,
        "npu",
        NS(
            current_device=lambda: state["current"],
            is_current_stream_capturing=lambda: state["capturing"],
        ),
        raising=False,
    )
    x = NS(device=NS(index=0))
    args = (None, x, None, None, None, None)
    assert executor._device_reason(*args) is None
    state["format"] = 29
    assert executor._device_reason(*args) == "format"
    state["format"] = 2
    state["capturing"] = True
    assert executor._device_reason(*args) == "capture"
    state["capturing"] = False
    state["current"] = 1
    assert executor._device_reason(*args) == "device"


def test_pad_weights_handles_non_multiple_of_sixteen(modules):
    _, fused = modules
    for total in (1, 7, 8, 15, 16, 17, 127, 128):
        source = torch.arange(total, dtype=torch.float16).reshape(1, total)
        padded = fused._pad_weights(source)
        assert padded.dtype == torch.float16 and padded.numel() % 16 == 0
        assert torch.equal(padded[:total], source.reshape(-1))
        assert not padded[total:].count_nonzero()


def make_fake_executor(fused, reference, *, verify=False):
    class Executor(fused.RoutedExpertsFP16):
        def __init__(self):
            super().__init__(None, verify=verify, reference=reference)
            self.launches = []

        def _device_reason(self, *args):
            return None

        def _launch(self, layer, x, weights, ids, w13, w2, rows, top_k, intermediate, hidden):
            self.launches.append((rows, top_k, intermediate, hidden, weights.dtype, ids.shape))
            return self.reference(layer, x, weights, ids)

    return Executor()


def test_fused_call_counts_and_verify(modules, monkeypatch):
    moe, fused = modules
    layer = small_layer()
    x = torch.randn(3, 8).half()
    weights = torch.rand(3, 2, dtype=torch.float32)
    ids = torch.tensor([[0, 3], [2, 1], [1, 0]], dtype=torch.int32)
    monkeypatch.setattr(
        fused,
        "_inspect",
        lambda layer, x, weights, ids: (None, (layer.w13_weight, layer.w2_weight, x.shape[0], ids.shape[1], 2, 8)),
    )
    executor = make_fake_executor(fused, moe._apply_unquantized_moe_fp16, verify=True)
    actual = executor(layer, x, weights, ids)
    expected = moe._apply_unquantized_moe_fp16(layer, x, weights, ids)
    assert torch.equal(actual, expected)
    assert executor.launches == [(3, 2, 2, 8, torch.float32, (3, 2))]
    assert executor._stats["calls"] == executor._stats["attempts"] == executor._stats["verify_calls"] == 1
    assert executor._stats["fallback"] == executor._stats["errors"] == executor._stats["verify_mismatches"] == 0
    assert executor._stats["verify_max_abs"] == 0.0


def test_verify_failure_marks_error(modules, monkeypatch):
    moe, fused = modules
    layer = small_layer()
    x = torch.randn(3, 8).half()
    weights = torch.rand(3, 2).half()
    ids = torch.tensor([[0, 3], [2, 1], [1, 0]], dtype=torch.int32)
    monkeypatch.setattr(
        fused,
        "_inspect",
        lambda layer, x, weights, ids: (None, (layer.w13_weight, layer.w2_weight, x.shape[0], ids.shape[1], 2, 8)),
    )

    class WrongExecutor(fused.RoutedExpertsFP16):
        def _device_reason(self, *args):
            return None

        def _launch(self, *args):
            return torch.zeros_like(args[1])

    executor = WrongExecutor(None, verify=True, reference=moe._apply_unquantized_moe_fp16)
    executor.rtol = executor.atol = 0.0
    with pytest.raises(RuntimeError, match="differs"):
        executor(layer, x, weights, ids)
    assert executor._stats["calls"] == 1
    assert executor._stats["errors"] == 1
    assert executor._stats["verify_mismatches"] == 1


def test_probe_helpers_and_compare(tmp_path):
    from tools import probe_fused_moe_910a as probe

    generator = torch.Generator().manual_seed(7)
    ids, weights = probe.make_routes(1, 8, 256, generator, torch.device("cpu"))
    assert ids.shape == (1, 8) and ids[0].tolist() == [0, 255, 1, 254, 2, 253, 127, 128]
    assert weights.dtype == torch.float16 and torch.allclose(weights.sum(-1).float(), torch.ones(1))
    actual = torch.ones(2, 3).half()
    expected = actual.clone()
    result = probe.compare_outputs(actual, expected, atol=0, rtol=0)
    assert result == {"max_abs": 0.0, "max_ref_abs": 1.0}
    expected[0, 0] = 2
    with pytest.raises(AssertionError):
        probe.compare_outputs(actual, expected, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="not taken"):
        probe.compare_outputs(None, actual, atol=0, rtol=0)
    with pytest.raises(ValueError):
        probe.load_shard(tmp_path, 0, 2, 0)
