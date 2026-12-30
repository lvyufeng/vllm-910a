# SPDX-License-Identifier: Apache-2.0
"""Test native HC bridge ABI and handoff with CPU tensors and an emulated DSO."""

import ctypes as ct
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_fast_paths import options
from test_fused_hc import FakeLibrary, _Function
from test_ri_bridge import _bridge, _inputs
from tools import fast_worker_910a as fast
from tools import probe_fused_hc_910a as probe
from tools import ri_decode_910a as decode
from tools import ri_fused_bridge_910a as native


class Library(FakeLibrary):
    def __init__(self):
        super().__init__()
        self.hc_bridge_bytes = _Function(lambda: 128)
        self.hc_bridge_record_v2 = _Function(self._submit)
        self.descriptors = []
        self.rc = 0

    def _submit(self, cmd, size, n, pointers, count, stream):
        assert count == len(pointers) == 7 and n in (1, 2)
        assert ct.sizeof(cmd) == size == self.hc_bridge_bytes()
        assert all(p and not p % 32 for p in pointers)
        self.descriptors.append((ct.addressof(cmd), stream, tuple(pointers)))
        return self.rc or self._combine(4 * n, *pointers, stream)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    return make_rig(monkeypatch, tmp_path)


def make_rig(monkeypatch, tmp_path):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    library = Library()
    mod = load_overlay("models/qwen4_exp/fused_hc_910a.py")
    path = tmp_path / "hc.so"
    path.touch()
    stream = NS(npu_stream=88)
    monkeypatch.setattr(mod, "_load_library", lambda path: library)
    monkeypatch.setattr(mod, "_DEVICE_TYPE", "cpu")
    monkeypatch.setattr(mod, "_stream_for", lambda device: stream.npu_stream)
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda device: stream), raising=False)
    return NS(mod=mod, lib=library, path=path, stream=stream)


@contextmanager
def _record(stream, region, corrupt=None):
    region.execution = NS(npu_stream=88)
    region.compute()
    region.capture_stream = NS(npu_stream=95)
    stream.npu_stream = 95
    try:
        region.compute()
    finally:
        stream.npu_stream = 88

    def replay():
        # Simulate the recorded tasks from the live static addresses, not
        # by going through the eager reference or changing the descriptor.
        region.outputs[0].copy_(region.reduce(region.inputs[0]))
        region.scale.copy_(region.weight)
        assert region.oracle._lib._combine(4 * region.n, *region.pointers, 95) == 0
        if corrupt is not None:
            region.outputs[corrupt].add_(0.001)

    yield replay


def _control(rig, verify, corrupt=None, draft=False):
    op = _bridge(verify, draft=draft)
    eager, oracle = native.runtimes(rig.mod, rig.path, verify)
    return native.FusedBridge(
        op.hc,
        op.links,
        verify,
        op.reduce,
        op.context,
        op.agree,
        record=partial(_record, rig.stream, corrupt=corrupt),
        eager=eager,
        oracle=oracle,
    )


def _step(op, i, n, seed=1):
    # Use a third runtime for the test expectation. The simulated kernel uses
    # a single mean reduction; the FP16 fallback uses tiled sums. The two must
    # pass the existing tolerance test, not a different bitwise contract.
    source, runner, receiver, _ = op.links[i]
    hidden, shard, injection = _inputs(n, seed)
    runtime = type(op.oracle)(op.oracle.path, True, True, library=op.oracle._lib)
    weight = receiver.hc_norm.weight
    reduced = shard * 4
    expected = runtime.hc_combine_norm(hidden, reduced, injection, weight, 1e-6, 4)
    source.combine_and_mix(hidden, shard.clone(), injection)
    result = runner._maybe_reduce_final_output(shard, None, False)
    assert result.data_ptr() == shard.data_ptr() and native.bridge._bitwise_equal(shard, reduced)
    actual = op.hc.hc_combine_norm(hidden, result.view(n, -1), injection, weight, 1e-6, 4)
    assert all(native.bridge._bitwise_equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("verify", [True, False])
def test_descriptors_and_eager_dispatch(rig, verify):
    op = _control(rig, verify, draft=True)
    with ExitStack() as stack:
        op.install(stack)
        for i in (0, 1):
            _step(op, i, 5)
            for j, n in enumerate((1, 2, 1, 2)):
                _step(op, i, n, seed=100 * i + j)
                region, _ = op.graphs[i, n]
                assert region.padded.numel() == 16 and not region.padded[n * 4 :].any()
                assert region.scale.dtype == torch.float32
                assert torch.equal(region.scale, region.weight.float())
                assert region.params.tolist()[:5] == [n, 4, 2048, 1, 16]
                assert region.addresses[2] != op.oracle._injection_buffers[(torch.device("cpu"), 16)].data_ptr()
        hidden, states, inj = _inputs(2)
        weight = op.links[0].receiver.hc_norm.weight
        assert op.hc.hc_combine(hidden, states, inj, 4).shape == hidden.shape
        assert op.hc.grouped_gemma_rmsnorm(hidden, weight, 1e-6, 4).shape == hidden.shape
        assert op.hc.hc_gate_mix(hidden, hidden, 4).shape == states.shape
        stats = op.stats()
        assert stats["calls"] == 8 and stats["draft_calls"] == 4
        assert stats["graphs"] == 4 and stats["native_checked"] == stats["verify_calls"] == (8 if verify else 4)
        assert stats["eager_calls"] == 5 and stats["eager_checked"] == 5 * verify
        assert stats["eager_gates"] == 1
        desc = rig.lib.descriptors
        assert len({address for address, _, _ in desc}) == len(desc) == 8
        for warm, capture in zip(desc[::2], desc[1::2], strict=True):
            assert (warm[1], capture[1]) == (88, 95) and warm[2] == capture[2]
    assert op.hc._hook is None and not op.graphs


@pytest.mark.parametrize("corrupt", [0, 1, 2, "eager", "skip", "other"])
def test_no_publication_on_numerical_failure(rig, corrupt, monkeypatch):
    op = _control(rig, False, corrupt if isinstance(corrupt, int) else None)
    with ExitStack() as stack:
        op.install(stack)
        src, runner, _, _ = op.links[0]
        hidden, x, inj = _inputs(2)
        saved = x.clone()
        src.combine_and_mix(hidden, x.clone(), inj)
        if corrupt == "eager":
            # Both implementations agree with one another but fail the
            # independent FP16 tolerance comparison.
            rig.lib.corrupt = 1.0
        if corrupt == "skip":
            monkeypatch.setattr(op.oracle, "hc_combine_norm", lambda *args: None)
        votes = []
        op.agree = lambda local: votes.append(local) or ({2: ["norm"]} if corrupt == "other" else {})
        with pytest.raises(RuntimeError, match="differs from the original"):
            runner._maybe_reduce_final_output(x, None, False)
        assert len(votes) == 1 and bool(votes[0]) == (corrupt != "other")
        assert not op.graphs and op.checked == 0 and torch.equal(x, saved)


@pytest.mark.parametrize("scratch", ["params", "padded", "scale"])
def test_rebinding_native_operands_rejected(rig, scratch):
    op = _control(rig, False)
    with ExitStack() as stack:
        op.install(stack)
        _step(op, 0, 2)
        region, _ = op.graphs[0, 2]
        setattr(region, scratch, getattr(region, scratch).clone())
        with pytest.raises(RuntimeError, match="storage changed"):
            _step(op, 0, 2)


@pytest.mark.parametrize("fault", ["eager", "abi", "size", "launch", "queue"])
def test_incompatible_runtime_fails_closed(rig, fault, monkeypatch):
    if fault == "queue":
        monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    elif fault == "abi":
        del rig.lib.hc_bridge_record_v2
    elif fault == "size":
        rig.lib.hc_bridge_bytes = _Function(lambda: 0)
    elif fault == "launch":
        rig.lib.rc = 27
    if fault in ("abi", "queue"):
        with pytest.raises(RuntimeError, match="recording ABI|TASK_QUEUE_ENABLE"):
            _control(rig, True)
        return
    op = _control(rig, True)
    with ExitStack() as stack:
        op.install(stack)
        if fault == "eager":
            with pytest.raises(RuntimeError, match="fallback"):
                op.hc.hc_gate_mix(torch.ones(2, 64), torch.ones(2, 64), 4)
        else:
            with pytest.raises(RuntimeError, match="descriptor size|failed: 27"):
                _step(op, 0, 1)
        assert not op.graphs


def test_single_card_probe_exercises_both_shapes(rig, monkeypatch):
    monkeypatch.setattr(decode, "_record", partial(_record, rig.stream))
    report = probe.check_bridge(rig.mod, rig.mod.hc_910a, rig.path, torch.device("cpu"))
    assert (report["graphs"], report["checks"], report["rows"]) == (2, 6, 9)
    assert report["max_abs"] < 0.02


@pytest.mark.parametrize("verify", [True, False])
def test_conflicts_and_accounting(rig, verify):
    path = str(rig.path)
    k = "ri_fused_bridge"
    args = options("--ri-fused-bridge", path)
    args.mtp = True
    args.interleave_ids = None
    opts = fast.configuration(args)
    assert opts == {k: ("mtp", path)}
    for key, value in [("stream_hc", path), ("fused_hc", path), ("ri_bridge", True)]:
        with pytest.raises(ValueError, match="bridge"):
            fast.configuration(NS(**dict(vars(args), **{key: value})))
        with pytest.raises(ValueError, match="conflicting"):
            fast.FastWorker().install_fast_910a(dict(opts, **{key.removeprefix("fused_"): value}), verify)
    checked = 200 if verify else 40
    stats = dict(
        calls=200,
        rows=400,
        sites=40,
        graphs=40,
        verify_calls=checked,
        draft_calls=5,
        draft_rows=10,
        prefills=40,
        native_checked=checked,
        eager_calls=814,
        eager_gates=504,
        eager_checked=814 if verify else 0,
        bridge_fp16_max=0.002,
        eager_fp16_max=0.001,
    )
    reports = [(i, {k: dict(stats, bridge_fp16_max=i * 0.001)}) for i in range(8)]
    fast.validate_reports(reports, 8, opts, verify)
    for key, value in [
        ("bridge_fp16_max", float("nan")),
        ("eager_fp16_max", -1),
        ("eager_calls", 0),
        ("eager_gates", 0),
        ("native_checked", 0),
        ("eager_checked", 77),
        ("draft_calls", 0),
    ]:
        invalid = [(i, {k: dict(stats, **{key: value})}) for i in range(8)]
        with pytest.raises(RuntimeError, match="coverage"):
            fast.validate_reports(invalid, 8, opts, verify)
