"""CPU-only checks for the explicit 910A fused HyperConnection installation.

The native DSO is replaced by a small Python kernel emulator that reads and
writes the exact device buffers through their data pointers.  This exercises
the 0.36 weight/injection adaptation, hook dispatch, counters, verification
and fallback logic without CANN or an NPU.
"""

import ctypes
import json
import struct
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay


class _Function:
    def __init__(self, function):
        self.function = function
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.function(*args)


def _half(pointer, count):
    buffer = (ctypes.c_uint16 * count).from_address(pointer)
    return torch.frombuffer(buffer, dtype=torch.float16)


def _params(pointer, count):
    return list((ctypes.c_int32 * count).from_address(pointer)[:])


class FakeLibrary:
    """CPU emulator of native/fused_hc/launch.c and the two kernels."""

    def __init__(self, init_rc=0, corrupt=0.0, fail=None, events=None):
        self.init_rc = init_rc
        self.corrupt = corrupt
        self.fail = fail
        self.events = events if events is not None else []
        self.records = []
        self.hc_init = _Function(self._init)
        self.hc_combine_norm_run_v2 = _Function(self._combine)
        self.hc_gate_mean_run = _Function(self._gate)

    def _init(self):
        self.events.append("init")
        return self.init_rc

    def _combine(
        self, blocks, hidden_ptr, prev_block_ptr, prev_inj_ptr, scale_ptr, combined_ptr, xn_ptr, params_ptr, stream
    ):
        if self.fail == "combine":
            return 7
        rows, hc, width, mode, injection_count, eps_bits = _params(params_ptr, 6)
        epsilon = struct.unpack("<f", struct.pack("<i", eps_bits))[0]
        hidden = _half(hidden_ptr, rows * hc * width)
        scale = torch.frombuffer((ctypes.c_float * (hc * width)).from_address(scale_ptr), dtype=torch.float32)
        combined = _half(combined_ptr, rows * hc * width)
        normalized = _half(xn_ptr, rows * hc * width)
        injection = _half(prev_inj_ptr, injection_count)
        block = _half(prev_block_ptr, rows * width).view(rows, width) if mode == 1 else None
        record = {
            "kernel": "combine",
            "blocks": blocks,
            "params": [rows, hc, width, mode, injection_count, eps_bits],
            "stream": stream,
            "scale": scale.clone(),
            "scale_ptr": scale_ptr,
            "injection": injection.clone(),
            "combined_ptr": combined_ptr,
            "xn_ptr": xn_ptr,
            "hidden_ptr": hidden_ptr,
            "prev_block_ptr": prev_block_ptr,
            "prev_inj_ptr": prev_inj_ptr,
        }
        self.records.append(record)
        self.events.append("combine")
        if mode == 1:
            gates = 2.0 * torch.sigmoid(injection[: rows * hc].float().view(rows, hc) / hc)
            residual = hidden.float().view(rows, hc, width) + block.float().unsqueeze(1) * gates.unsqueeze(2)
            combined.copy_(residual.half().view(-1))
            source = residual.half().view(rows, hc, width).float()
        else:
            source = hidden.float().view(rows, hc, width)
        reciprocal = torch.rsqrt(source.square().mean(-1, keepdim=True) + epsilon)
        y = source * reciprocal
        result = (y + y * scale.view(1, hc, width)).half().view(-1)
        if self.corrupt:
            result = (result.float() + self.corrupt).half()
        normalized.copy_(result)
        return 0

    def _gate(self, blocks, gate_ptr, xn_ptr, out_ptr, params_ptr, stream):
        if self.fail == "gate":
            return 9
        rows, hc, width, chunk = _params(params_ptr, 4)
        gate = _half(gate_ptr, rows * hc * width)
        xn = _half(xn_ptr, rows * hc * width)
        out = _half(out_ptr, rows * width)
        self.records.append(
            {
                "kernel": "gate",
                "blocks": blocks,
                "params": [rows, hc, width, chunk],
                "stream": stream,
                "gate": gate.clone(),
                "xn": xn.clone(),
            }
        )
        self.events.append("gate")
        gates = torch.sigmoid(gate.float()).view(rows, hc, width)
        products = gates * xn.float().view(rows, hc, width)
        result = products.mean(dim=1).half()
        if self.corrupt:
            result = (result.float() + self.corrupt).half()
        out.copy_(result.view(-1))
        return 0


@pytest.fixture
def hc():
    module = load_overlay("models/qwen4_exp/hc_910a.py")
    # load_overlay creates a fresh module on every call; keep the synthetic
    # package's sibling attribute pointing at this instance so a later
    # ``from . import hc_910a`` in fused_hc_910a resolves to the same module.
    parent = sys.modules.get(module.__package__)
    if parent is not None:
        setattr(parent, "hc_910a", module)
    module._set_hook(None)
    yield module
    module._set_hook(None)


@pytest.fixture
def fused(monkeypatch, hc):
    module = load_overlay("models/qwen4_exp/fused_hc_910a.py")
    assert module.hc_910a is hc
    monkeypatch.setattr(module, "_DEVICE_TYPE", "cpu")
    monkeypatch.setattr(module, "_stream_for", lambda device: 0x5A)
    yield module
    module.uninstall()


def _case(rows=5, hc=4, width=256, seed=7, shared_weight=False):
    generator = torch.Generator().manual_seed(seed)
    lowrank = 16
    pad = (-(lowrank + hc)) % 16
    merged = (torch.randn(rows, lowrank + hc + pad, generator=generator) * 0.5).half()
    injection = merged[:, lowrank : lowrank + hc]
    weight = (torch.randn(hc * width if not shared_weight else width, generator=generator) * 0.1).half()
    return {
        "hidden": (torch.randn(rows, hc * width, generator=generator) * 0.5).half(),
        "block": (torch.randn(rows, width, generator=generator) * 0.5).half(),
        "injection": injection,
        "weight": weight,
        "gate": (torch.randn(rows, hc * width, generator=generator) * 0.5).half(),
        "hc": hc,
        "width": width,
    }


def _library(tmp_path):
    path = tmp_path / "lib910a_hc.so"
    path.write_bytes(b"cpu-test-placeholder")
    return path


def _install(fused, monkeypatch, tmp_path, fake, **kwargs):
    path = _library(tmp_path)
    seen = []
    monkeypatch.setattr(fused, "_load_library", lambda loaded: seen.append(loaded) or fake)
    result = fused.install(path, **kwargs)
    assert seen == [path.resolve()]
    return result


def test_no_relative_import_when_hc_is_standalone():
    code = (
        "import sys; sys.path.insert(0, 'tests/cpu');"
        "from helpers import load_overlay;"
        "module = load_overlay('models/qwen4_exp/hc_910a.py');"
        "assert module._hook is None;"
        "assert 'fused_hc_910a' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_combine_norm_adapts_036_layout_and_counts(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    stats = _install(fused, monkeypatch, tmp_path, fake, verify=True)
    assert stats["installed"] and stats["calls"] == 0 and stats["verify"]
    case = _case(rows=5, hc=4, width=256)
    hidden, block, injection, weight = case["hidden"], case["block"], case["injection"], case["weight"]
    assert not injection.is_contiguous()
    combined, normalized = hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    assert combined.shape == normalized.shape == hidden.shape
    assert combined.dtype == normalized.dtype == torch.float16
    assert len(fake.records) == 1
    record = fake.records[0]
    assert record["blocks"] == 5 * 4 and record["stream"] == 0x5A
    assert record["params"][:5] == [5, 4, 256, 1, 32]
    eps_bits = struct.unpack("<i", struct.pack("<f", 1e-6))[0]
    assert record["params"][5] == eps_bits
    expected_scale = weight.float()
    assert torch.equal(record["scale"], expected_scale)
    assert torch.equal(record["injection"][: 5 * 4], injection.reshape(-1))
    assert record["combined_ptr"] != record["hidden_ptr"]
    stats = fused.stats()
    assert stats["calls"] == stats["combine_norm_calls"] == 1
    assert stats["hook_calls"] == stats["verify_calls"] == 1
    assert stats["verify_mismatches"] == stats["errors"] == stats["skipped"] == 0
    assert stats["max_abs_error"] < fused._VERIFY_ATOL and stats["max_rel_error"] >= 0

    norm_only = hc.grouped_gemma_rmsnorm(hidden, weight, 1e-6, 4)
    assert norm_only.shape == hidden.shape and torch.isfinite(norm_only).all()
    record = fake.records[-1]
    assert record["params"] == [5, 4, 256, 0, 16, eps_bits]
    assert record["combined_ptr"] == record["hidden_ptr"] == record["prev_inj_ptr"]
    stats = fused.stats()
    assert stats["calls"] == 2 and stats["norm_only_calls"] == 1
    json.dumps(stats)


def test_shared_weight_and_scale_cache_invalidation(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    case = _case(rows=2, hc=4, width=256, shared_weight=True)
    hidden, block, injection, weight = case["hidden"], case["block"], case["injection"], case["weight"]
    hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    first = fake.records[-1]
    expected = weight.float().repeat(4)
    assert torch.equal(first["scale"], expected)
    hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    assert fake.records[-1]["scale_ptr"] == first["scale_ptr"]
    weight.add_(0.25)
    hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    updated = fake.records[-1]
    assert updated["scale_ptr"] != first["scale_ptr"]
    assert torch.equal(updated["scale"], weight.float().repeat(4))
    assert fused.stats()["calls"] == 3 and fused.stats()["verify_mismatches"] == 0


def test_gate_mean_and_combine_paths(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    case = _case(rows=5, hc=4, width=256)
    hidden, block, injection, gate = case["hidden"], case["block"], case["injection"], case["gate"]
    combined = hc.hc_combine(hidden, block, injection, 4)
    assert combined.shape == hidden.shape and torch.isfinite(combined).all()
    record = fake.records[-1]
    assert record["kernel"] == "combine" and record["params"][3] == 1
    assert torch.equal(record["scale"], torch.zeros(4 * 256, dtype=torch.float32))
    mixed = hc.hc_gate_mix(hidden, gate, 4)
    assert mixed.shape == (5, 256) and torch.isfinite(mixed).all()
    record = fake.records[-1]
    assert record["kernel"] == "gate" and record["blocks"] == 5 * (256 // 256)
    assert record["params"] == [5, 4, 256, 256]
    stats = fused.stats()
    assert stats["calls"] == stats["hc_combine_calls"] + stats["gate_mean_calls"] == 2
    assert stats["verify_calls"] == 2 and stats["verify_mismatches"] == 0


def test_unsupported_inputs_fall_back_without_launch(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    expected = hc._hc_combine_norm
    case = _case(rows=3, hc=4, width=128)
    hidden, block, injection, weight = case["hidden"], case["block"], case["injection"], case["weight"]
    result = hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    reference = expected(hidden, block, injection, weight, 1e-6, 4)
    assert torch.equal(result[0], reference[0]) and torch.equal(result[1], reference[1])

    empty = _case(rows=3, hc=4, width=256)
    zero = hc.hc_combine_norm(
        empty["hidden"][:0], empty["block"][:0], empty["injection"][:0], empty["weight"], 1e-6, 4
    )
    zero_reference = expected(
        empty["hidden"][:0], empty["block"][:0], empty["injection"][:0], empty["weight"], 1e-6, 4
    )
    assert torch.equal(zero[0], zero_reference[0]) and torch.equal(zero[1], zero_reference[1])

    fp32 = _case(rows=3, hc=4, width=256)
    result = hc.hc_combine_norm(
        fp32["hidden"].float(), fp32["block"].float(), fp32["injection"].float(), fp32["weight"].float(), 1e-6, 4
    )
    reference = expected(
        fp32["hidden"].float(), fp32["block"].float(), fp32["injection"].float(), fp32["weight"].float(), 1e-6, 4
    )
    assert torch.equal(result[0], reference[0]) and torch.equal(result[1], reference[1])

    skipped = fused.stats()["skipped"]
    hook = hc._hook
    assert skipped == 3 and not fake.records
    valid = _case(rows=2, hc=4, width=256)
    hidden, block, injection, weight = valid["hidden"], valid["block"], valid["injection"], valid["weight"]
    assert hook.hc_combine_norm(hidden.t(), block, injection, weight, 1e-6, 4) is None
    assert hook.hc_combine_norm(hidden, block, injection, weight[:7], 1e-6, 4) is None
    assert hook.hc_combine_norm(hidden, block, injection[:, :3], weight, 1e-6, 4) is None
    assert hook.hc_combine_norm(hidden, block, injection.to(torch.float32), weight, 1e-6, 4) is None
    for eps in (-1.0, float("nan"), float("inf")):
        assert hook.hc_combine_norm(hidden, block, injection, weight, eps, 4) is None
    for count in (0, 9, True, "4"):
        assert hook.hc_combine_norm(hidden, block, injection, weight, 1e-6, count) is None
    assert hook.hc_combine(hidden, block, injection, 4) is not None
    assert fused.stats()["skipped"] == skipped + 11
    assert len(fake.records) == 1


def test_verify_uses_same_inputs_and_reports_mismatch(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary(corrupt=1.0)
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    case = _case(rows=2, hc=4, width=256)
    hidden, block, injection, weight = case["hidden"], case["block"], case["injection"], case["weight"]
    before = (hidden.clone(), block.clone(), injection.clone(), weight.clone())
    with pytest.raises(fused.FusedHCVerificationError, match="hc_combine_norm mismatch"):
        hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    stats = fused.stats()
    assert stats["calls"] == 1 and stats["verify_calls"] == 1 and stats["verify_mismatches"] == 1
    assert "hc_combine_norm" in stats["last_error"]
    assert torch.equal(hidden, before[0]) and torch.equal(block, before[1])
    assert torch.equal(injection, before[2]) and torch.equal(weight, before[3])
    assert len(fake.records) == 1

    fused.uninstall()
    clean = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, clean, verify=False)
    result = hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    assert torch.isfinite(result[0]).all() and torch.isfinite(result[1]).all()
    stats = fused.stats()
    assert stats["calls"] == 1 and stats["verify_calls"] == 0 and stats["verify_mismatches"] == 0


def test_verify_calls_fallback_with_same_operands(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    seen = []
    original = fused._FALLBACK_HC_COMBINE

    def spy(residual, block_output, injection_logits, hc_count):
        seen.append((residual.clone(), block_output.clone(), injection_logits.clone(), hc_count))
        return original(residual, block_output, injection_logits, hc_count)

    monkeypatch.setattr(fused, "_FALLBACK_HC_COMBINE", spy)
    case = _case(rows=3, hc=4, width=256)
    hc.hc_combine(case["hidden"], case["block"], case["injection"], 4)
    assert len(seen) == 1
    assert torch.equal(seen[0][0], case["hidden"]) and torch.equal(seen[0][1], case["block"])
    assert torch.equal(seen[0][2], case["injection"]) and seen[0][3] == 4
    assert fused.stats()["verify_calls"] == 1 and not fused.stats()["verify_mismatches"]


def test_launch_error_propagates_and_is_counted(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary(fail="combine")
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    case = _case(rows=2, hc=4, width=256)
    with pytest.raises(fused.FusedHCError, match="launch failed"):
        hc.hc_combine_norm(case["hidden"], case["block"], case["injection"], case["weight"], 1e-6, 4)
    stats = fused.stats()
    assert stats["calls"] == 0 and stats["errors"] == 1 and stats["verify_calls"] == 0
    assert "launch failed" in stats["last_error"]


def test_stream_error_propagates_and_is_counted(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)

    def broken(device):
        raise fused.FusedHCError("stream mismatch")

    monkeypatch.setattr(fused, "_stream_for", broken)
    case = _case(rows=2, hc=4, width=256)
    with pytest.raises(fused.FusedHCError, match="stream mismatch"):
        hc.hc_gate_mix(case["hidden"], case["gate"], 4)
    stats = fused.stats()
    assert stats["calls"] == 0 and stats["errors"] == 1 and not fake.records
    assert "stream mismatch" in stats["last_error"]


def test_inference_tensor_weight_does_not_read_version(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    with torch.inference_mode():
        case = _case(rows=2, hc=4, width=256)
        weight = case["weight"]
        assert weight.is_inference()
        hc.hc_combine_norm(case["hidden"], case["block"], case["injection"], weight, 1e-6, 4)
        hc.hc_combine_norm(case["hidden"], case["block"], case["injection"], weight, 1e-6, 4)
    assert fake.records[-1]["scale_ptr"] == fake.records[-2]["scale_ptr"]
    assert torch.equal(fake.records[-1]["scale"], weight.float())
    stats = fused.stats()
    assert stats["calls"] == 2 and stats["errors"] == 0 and stats["verify_mismatches"] == 0


def test_unaligned_and_nondense_inputs_fall_back(fused, hc, monkeypatch, tmp_path):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    case = _case(rows=2, hc=4, width=256)
    storage = torch.randn(2 * 4 * 256 + 8, generator=torch.Generator().manual_seed(3)).half()
    offset = 1 if storage.data_ptr() % 32 == 0 else 0
    unaligned = storage[offset : offset + 2 * 4 * 256].view(2, 4 * 256)
    assert unaligned.is_contiguous() and unaligned.data_ptr() % 32
    result = hc.hc_combine_norm(unaligned, case["block"], case["injection"], case["weight"], 1e-6, 4)
    reference = hc._hc_combine_norm(unaligned, case["block"], case["injection"], case["weight"], 1e-6, 4)
    assert torch.equal(result[0], reference[0]) and torch.equal(result[1], reference[1])
    assert fused.stats()["skipped"] == 1 and not fake.records

    monkeypatch.setattr(fused, "_dense_format_ok", lambda tensor: False)
    assert hc.hc_combine_norm(case["hidden"], case["block"], case["injection"], case["weight"], 1e-6, 4) is not None
    assert fused.stats()["skipped"] == 2 and not fake.records


def test_sync_ordering_and_disable_option(fused, hc, monkeypatch, tmp_path):
    events = []
    fake = FakeLibrary(events=events)
    monkeypatch.setattr(fused, "_synchronize", lambda device: events.append("sync"))
    _install(fused, monkeypatch, tmp_path, fake, verify=True)
    case = _case(rows=2, hc=4, width=256)
    hc.hc_gate_mix(case["hidden"], case["gate"], 4)
    assert events == ["sync", "gate"]

    fused.uninstall()
    events.clear()
    _install(fused, monkeypatch, tmp_path, fake, verify=False, sync=False)
    hc.hc_gate_mix(case["hidden"], case["gate"], 4)
    assert events == ["gate"]
    assert fused.stats()["sync"] is False


@pytest.fixture
def bound_stream(fused, monkeypatch):
    events = []
    stream = NS(npu_stream=0x5A, synchronize=lambda: events.append("fence"))
    npu = NS(
        current_stream=lambda device: stream,
        is_current_stream_capturing=lambda: False,
        synchronize=lambda: events.append("device"),
    )
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setattr(fused, "_synchronize", lambda device: events.append("drain"))
    return events


@pytest.mark.parametrize("verify", [True, False])
def test_stream_checks_before_return_and_fences_once(fused, hc, monkeypatch, tmp_path, bound_stream, verify):
    fake = FakeLibrary(events=bound_stream)
    _install(fused, monkeypatch, tmp_path, fake, verify=verify, sync=False, single_stream=True)
    for n in (1, 2, 1):
        c = _case(rows=n)
        hc.hc_gate_mix(c["hidden"], c["gate"], 4)
    checks = 3 if verify else 2
    stats = fused.stats()
    assert stats["single_stream"] and not stats["sync"]
    assert stats["calls"] == 3 and stats["stream_checks"] == checks and stats["stream_shapes"] == 2
    assert stats["verify_calls"] == 3 * verify
    assert bound_stream == ["gate", "drain", "gate"] * 2 + (["gate", "drain", "gate"] if verify else ["gate"])
    with pytest.raises(fused.FusedHCError, match="active HC"):
        fused.install(tmp_path)
    fused.uninstall()
    fused.uninstall()
    assert bound_stream.count("fence") == 1 and hc._hook is None


@pytest.mark.parametrize("fault", ["queue", "capture", "stream"])
def test_stream_rejects_before_reusing_injection(fused, hc, monkeypatch, tmp_path, bound_stream, fault):
    fake = FakeLibrary(events=bound_stream)
    _install(fused, monkeypatch, tmp_path, fake, sync=False, single_stream=True)
    c = _case(rows=2)
    args = c["hidden"], c["block"], c["injection"], c["weight"], 1e-6, 4
    hc.hc_combine_norm(*args)
    assert fake.records[0]["prev_inj_ptr"] != fake.records[1]["prev_inj_ptr"]
    (buf,) = hc._hook._injection_buffers.values()
    saved = buf.clone()
    c["injection"].add_(1)
    if fault == "queue":
        monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    elif fault == "capture":
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    else:
        monkeypatch.setattr(fused, "_stream_for", lambda device: 99)
    with pytest.raises(fused.FusedHCError, match="Single-stream HC"):
        hc.hc_combine_norm(*args)
    assert torch.equal(saved, buf) and len(fake.records) == 2
    assert fused.stats()["errors"] == 1


def test_stream_rejects_wrong_queue_at_install(fused, hc, tmp_path, monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    with pytest.raises(fused.FusedHCError, match="TASK_QUEUE_ENABLE"):
        fused.install(_library(tmp_path), sync=False, single_stream=True)
    assert hc._hook is None


def test_stream_mismatch_does_not_qualify_shape(fused, hc, monkeypatch, tmp_path, bound_stream):
    fake = FakeLibrary(events=bound_stream)
    _install(fused, monkeypatch, tmp_path, fake, sync=False, single_stream=True)
    case = _case(rows=1)
    original = hc._hook._oracle.hc_gate_mix
    monkeypatch.setattr(hc._hook._oracle, "hc_gate_mix", lambda *args: original(*args) + 1)
    with pytest.raises(fused.FusedHCVerificationError, match="bitwise"):
        hc.hc_gate_mix(case["hidden"], case["gate"], 4)
    stats = fused.stats()
    assert stats["verify_mismatches"] == 1 and stats["stream_checks"] == stats["calls"] == 0
    assert not stats["stream_shapes"]


def test_stream_probe_compares_after_dependent_sequence(fused, hc, monkeypatch, tmp_path, bound_stream):
    from tools import probe_fused_hc_910a as probe

    fake = FakeLibrary(events=bound_stream)
    monkeypatch.setattr(fused, "_load_library", lambda path: fake)
    result = probe.check_stream(fused, hc, _library(tmp_path), torch.device("cpu"), [1, 2, 5], 3)
    assert result == dict(calls=36, shapes=12, outputs=45)
    assert bound_stream[-1] == "fence" and bound_stream.count("drain") == 36 + 12
    assert bound_stream[-37:-1] == ["combine", "gate", "combine", "combine"] * 9


def test_install_uninstall_contract(fused, hc, monkeypatch, tmp_path):
    with pytest.raises(fused.FusedHCError, match="not found"):
        fused.install(tmp_path / "missing.so")
    assert hc._hook is None
    fake = FakeLibrary()
    stats = _install(fused, monkeypatch, tmp_path, fake, verify=False)
    assert hc._hook is not None and stats["installed"] and stats["calls"] == 0
    case = _case(rows=2, hc=4, width=256)
    hc.hc_gate_mix(case["hidden"], case["gate"], 4)
    before = fused.stats()
    assert before["calls"] == 1 and isinstance(before["calls"], int) and before["calls"] >= 0
    json.dumps(before)
    removed = fused.uninstall()
    assert removed["installed"] is False and hc._hook is None and removed["calls"] == 1
    hc.hc_gate_mix(case["hidden"], case["gate"], 4)
    assert fused.stats()["calls"] == 1
    stats = _install(fused, monkeypatch, tmp_path, fake, verify=False)
    assert stats["calls"] == 0 and stats["installed"]

    def broken(loaded):
        raise fused.FusedHCError("registration failed")

    monkeypatch.setattr(fused, "_load_library", broken)
    with pytest.raises(fused.FusedHCError, match="registration failed"):
        fused.install(_library(tmp_path))
    assert hc._hook is not None and fused.stats()["installed"]


def test_probe_cpu_layout_and_digest():
    from tools import probe_fused_hc_910a as probe

    case = probe.make_case(5, hc_count=4, hidden=256, lowrank=16, seed=5)
    assert case["hidden"].shape == (5, 1024) and case["hidden"].dtype == torch.float16
    assert case["merged"].shape == (5, 16 + 4 + 12)
    assert not case["merged"][:, 16:20].is_contiguous()
    moved = probe._to_device(case, torch.device("cpu"))
    assert not moved["injection"].is_contiguous()
    assert torch.equal(moved["injection"], case["merged"][:, 16:20])
    assert probe._digest(case["hidden"]) == probe._digest(case["hidden"].clone())
    assert probe._digest(case["hidden"]) != probe._digest(case["hidden"] + 1)
    for kwargs in (
        {"rows": 0},
        {"rows": 129},
        {"rows": 1, "hc_count": 0},
        {"rows": 1, "hidden": 128},
        {"rows": 1, "hc_count": 2},
        {"rows": 1, "hidden": 4096},
    ):
        with pytest.raises(ValueError):
            probe.make_case(**kwargs)


@pytest.mark.parametrize("rows,hc_count,width", [(129, 4, 256), (1, 2, 2048), (1, 4, 4096)])
def test_native_bounds_reject_incompatible_geometry(fused, hc, monkeypatch, tmp_path, rows, hc_count, width):
    fake = FakeLibrary()
    _install(fused, monkeypatch, tmp_path, fake)
    case = _case(rows=rows, hc=hc_count, width=width)
    assert hc._hook.hc_combine(case["hidden"], case["block"], case["injection"], hc_count) is None
    assert not fake.records and fused.stats()["skipped"] == 1
