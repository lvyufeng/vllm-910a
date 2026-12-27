"""Offline CPU checks for the explicit model-RI GDN one-step slot graph."""

from contextlib import contextmanager, nullcontext

import pytest
import torch
from helpers import load_overlay

import tools.probe_gdn_graph_910a as probe


@pytest.fixture(scope="module")
def gdn():
    return load_overlay("attention/gdn_910a.py")


def _case(seed=0, heads=2, dv=3, dk=4):
    generator = torch.Generator().manual_seed(seed)
    state = torch.randn((3, heads, dv, dk), generator=generator, dtype=torch.float32)
    state[probe.NULL_SLOT].fill_(-777.25)
    q = torch.randn((heads, dk), generator=generator)
    k = torch.randn((heads, dk), generator=generator)
    v = torch.randn((heads, dv), generator=generator)
    decay = torch.rand((heads,), generator=generator)
    beta = torch.rand((heads,), generator=generator)
    return state, q, k, v, decay, beta


def _reference(gdn, state, q, k, v, decay, beta, slot):
    reference = state.clone()
    if slot is None:
        return reference, torch.zeros((state.shape[1], state.shape[2]), dtype=state.dtype)
    out = gdn._ssm_run(reference[slot], q[None], k[None], v[None], decay[None], beta[None])[0]
    return reference, out.detach()


def test_dynamic_slots_empty_and_unselected_isolation(gdn):
    state, q, k, v, decay, beta = _case(1)
    state[2] = float("nan")  # dirty, unselected active slot must not be read arithmetically
    state[2].view(torch.int32)[0, 0, 0] = 0x7FC01234  # distinctive NaN payload
    state[2].view(torch.int32)[0, 0, 1] = -2147483648  # negative zero
    original = state.clone()
    graph = probe.GdnStepGraph(state, q, k, v, decay, beta)
    pointers = [tensor.data_ptr() for tensor in graph.buffers]
    assert len(set(pointers)) == len(pointers)
    assert graph.state.data_ptr() != state.data_ptr()

    reference, expected = _reference(gdn, state, q, k, v, decay, beta, 1)
    graph.set_slot(1)
    graph.run()
    assert [tensor.data_ptr() for tensor in graph.buffers] == pointers
    assert torch.equal(graph.out, expected)
    assert torch.equal(graph.state[1], reference[1])
    assert probe._bitwise_equal(graph.state[probe.NULL_SLOT], original[probe.NULL_SLOT])
    assert probe._bitwise_equal(graph.state[2], original[2])
    assert torch.isnan(graph.state[2][0, 0, 0])
    assert graph.state[2].view(torch.int32)[0, 0, 1] == -2147483648

    # Poison the selected slot after a real update, then switch to slot 2.
    finite = torch.randn_like(state[2])
    graph.state[2].copy_(finite)
    before_switch = graph.state.clone()
    reference[2].copy_(finite)
    switched, expected_out = _reference(gdn, reference, q, k, v, decay, beta, 2)
    expected_state = switched[2]
    graph.configure(2, q, k, v, decay, beta)
    graph.run()
    assert torch.equal(graph.out, expected_out)
    assert torch.equal(graph.state[2], expected_state)
    for slot in (probe.NULL_SLOT, 1):
        assert probe._bitwise_equal(graph.state[slot], before_switch[slot])

    # Empty step: no state slot changes; the output is exactly zero even with NaN inputs.
    before_empty = graph.state.clone()
    bad_q = torch.full_like(q, float("nan"))
    graph.configure(None, bad_q, k, v, decay, beta)
    graph.out.fill_(-1024)
    graph.run()
    assert probe._exact_zero(graph.out)
    for slot in range(3):
        assert probe._bitwise_equal(graph.state[slot], before_empty[slot])
    assert [tensor.data_ptr() for tensor in graph.buffers] == pointers

    for invalid in (0, 3, -1, True, 1.0, 2.0, "1"):
        with pytest.raises(ValueError, match="active slots"):
            graph.set_slot(invalid)
    with pytest.raises(ValueError, match="FP32"):
        probe.GdnStepGraph(state.half(), q, k, v, decay, beta)
    with pytest.raises(ValueError, match="shape"):
        graph.configure(1, q[:, :-1], k, v, decay, beta)
    assert torch.equal(state[probe.NULL_SLOT], original[probe.NULL_SLOT])


class _FakeExecution:
    def __init__(self):
        self.npu_stream = 100
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


def _fake_model_ri(recorded):
    @contextmanager
    def fake(acl, record, exec_stream):
        recorded["builds"] += 1
        record(123)
        try:

            def replay():
                recorded["replays"] += 1
                record(123)
                exec_stream.synchronize()

            yield replay
        finally:
            recorded["exits"] += 1

    return fake


def _steps(count=7):
    pattern = (1, None, 2, 1, 2, None, 2)
    steps = []
    for index in range(count):
        seed = 10 + index
        # Reuse one state shape but give every step distinct inputs.
        _, q, k, v, decay, beta = _case(seed)
        steps.append((pattern[index % len(pattern)], q, k, v, decay, beta))
    return steps


def test_verify_gdn_steps_zero_error_and_balanced_lifecycle(monkeypatch, gdn):
    state, _, _, _, _, _ = _case(5)
    steps = _steps()
    recorded = {"builds": 0, "replays": 0, "exits": 0}
    monkeypatch.setattr(probe, "_Acl", lambda: None)
    monkeypatch.setattr(probe, "_external_stream", lambda handle: nullcontext())
    monkeypatch.setattr(probe, "model_ri", _fake_model_ri(recorded))
    execution = _FakeExecution()
    original = state.clone()
    report = probe.verify_gdn_steps(gdn, state, steps, execution)

    assert recorded == {"builds": 1, "replays": len(steps), "exits": 1}
    assert report["steps"] == len(steps) and report["empty_steps"] == 2
    assert report["output_max_abs"] <= 1e-6 and report["output_max_rel"] <= 1e-6
    assert report["state_max_abs"] <= 1e-6 and report["state_max_rel"] <= 1e-6
    assert report["unselected_bitwise_unchanged"] is True
    assert report["empty_output_exact_zero"] is True
    assert [row["slot"] for row in report["per_step"]] == [1, None, 2, 1, 2, None, 2]
    assert all(row["output_max_abs"] <= 1e-6 for row in report["per_step"])
    assert probe._bitwise_equal(state, original)


@pytest.mark.parametrize("target", [0, 2])
def test_verify_rejects_unselected_slot_write(monkeypatch, gdn, target):
    state, _, _, _, _, _ = _case(6)
    recorded = {"builds": 0, "replays": 0, "exits": 0}
    original = probe.GdnStepGraph

    class Corrupt(original):
        def run(self):
            super().run()
            self.state[target].add_(1.0)

    monkeypatch.setattr(probe, "GdnStepGraph", Corrupt)
    monkeypatch.setattr(probe, "_Acl", lambda: None)
    monkeypatch.setattr(probe, "_external_stream", lambda handle: nullcontext())
    monkeypatch.setattr(probe, "model_ri", _fake_model_ri(recorded))
    with pytest.raises(AssertionError, match=f"unselected GDN state slot {target} changed"):
        probe.verify_gdn_steps(gdn, state, _steps(), _FakeExecution())
    assert recorded["exits"] == 1


def test_verify_reports_tolerance_and_detects_selected_state(monkeypatch, gdn):
    state, _, _, _, _, _ = _case(7)
    original = probe.GdnStepGraph
    recorded = {"builds": 0, "replays": 0, "exits": 0}
    monkeypatch.setattr(probe, "_Acl", lambda: None)
    monkeypatch.setattr(probe, "_external_stream", lambda handle: nullcontext())
    monkeypatch.setattr(probe, "model_ri", _fake_model_ri(recorded))

    class OutputOffset(original):
        def run(self):
            super().run()
            self.out.add_(1e-7)

    active_steps = [step for step in _steps(4) if step[0] is not None]
    monkeypatch.setattr(probe, "GdnStepGraph", OutputOffset)
    report = probe.verify_gdn_steps(gdn, state, active_steps, _FakeExecution(), atol=1e-5, rtol=1e-4)
    assert 0.0 < report["output_max_abs"] < 1e-6
    assert report["output_max_rel"] > 0
    with pytest.raises(AssertionError, match="output: max_abs="):
        probe.verify_gdn_steps(gdn, state, active_steps, _FakeExecution(), atol=0, rtol=0)

    class StateOffset(original):
        def run(self):
            super().run()
            self.state[1].add_(1e-3)

    monkeypatch.setattr(probe, "GdnStepGraph", StateOffset)
    with pytest.raises(AssertionError, match="state slot"):
        probe.verify_gdn_steps(gdn, state, _steps(1), _FakeExecution())


def test_empty_step_requires_exact_zero_output(monkeypatch, gdn):
    state, _, _, _, _, _ = _case(8)
    original = probe.GdnStepGraph
    recorded = {"builds": 0, "replays": 0, "exits": 0}

    class NonzeroEmpty(original):
        def run(self):
            super().run()
            if not self.mask[1:].any():
                self.out.add_(1e-7)

    monkeypatch.setattr(probe, "GdnStepGraph", NonzeroEmpty)
    monkeypatch.setattr(probe, "_Acl", lambda: None)
    monkeypatch.setattr(probe, "_external_stream", lambda handle: nullcontext())
    monkeypatch.setattr(probe, "model_ri", _fake_model_ri(recorded))
    with pytest.raises(AssertionError, match="empty step output is not exact zero"):
        probe.verify_gdn_steps(gdn, state, _steps(2), _FakeExecution(), atol=1e-5, rtol=1e-4)
    assert recorded["exits"] == 1


def test_tolerances_reject_nonfinite_and_negative(gdn):
    state, q, k, v, decay, beta = _case(9)
    steps = [(1, q, k, v, decay, beta)]
    for atol, rtol in (
        (float("nan"), 1e-4),
        (1e-5, float("inf")),
        (-1e-5, 1e-4),
        (1e-5, -1e-4),
    ):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            probe.verify_gdn_steps(gdn, state, steps, _FakeExecution(), atol=atol, rtol=rtol)
    with pytest.raises(AssertionError, match="non-finite"):
        probe._check_close(torch.tensor([float("nan")]), torch.zeros(1), 1e-5, 1e-4, "bad")


@pytest.mark.parametrize("case", ["negative", "out_of_range", "empty", "bool", "shape", "dtype"])
def test_reload_requires_one_active_fp32_lane(gdn, case):
    state, *_ = _case(12)
    steps = _steps(3)
    index = {"negative": -1, "out_of_range": 3, "empty": 1, "bool": False}.get(case, 0)
    lane = state[1]
    if case == "shape":
        lane = lane[:-1]
    if case == "dtype":
        lane = lane.half()
    with pytest.raises(ValueError, match="GDN reload"):
        probe.verify_gdn_steps(gdn, state, steps, _FakeExecution(), reloads={index: lane})


def test_reload_observer_never_owns_graph_storage(monkeypatch, gdn):
    state, *_ = _case(13)
    pristine = state.clone()
    steps = _steps(5)
    reload = torch.zeros_like(state[1])
    lifecycle = dict(builds=0, replays=0, exits=0)
    monkeypatch.setattr(probe, "_Acl", lambda: None)
    monkeypatch.setattr(probe, "_external_stream", lambda handle: nullcontext())
    monkeypatch.setattr(probe, "model_ri", _fake_model_ri(lifecycle))
    observed = []

    def observe(i, out, lane):
        observed.append(i)
        if i == 3:
            expected, value = _reference(gdn, torch.zeros_like(state), *steps[i][1:], steps[i][0])
            assert torch.equal(lane, expected[1]) and torch.equal(out, value)
        out.fill_(float("nan"))
        lane.fill_(float("nan"))

    probe.verify_gdn_steps(gdn, state, steps, _FakeExecution(), reloads={3: reload}, observe=observe)
    assert observed == [0, 2, 3, 4] and torch.equal(state, pristine) and not reload.count_nonzero()

    def fail(*args):
        raise RuntimeError("observer error")

    with pytest.raises(RuntimeError, match="observer error"):
        probe.verify_gdn_steps(gdn, state, steps, _FakeExecution(), observe=fail)
    assert lifecycle == dict(builds=2, replays=6, exits=2)


def test_run_allocates_no_new_storage():
    from torch.utils._python_dispatch import TorchDispatchMode

    state, q, k, v, decay, beta = _case(11)
    graph = probe.GdnStepGraph(state, q, k, v, decay, beta)
    allowed = {tensor.untyped_storage().data_ptr() for tensor in graph.buffers}

    class BufferOnly(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.new_storage = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.where.self_out:
                assert args[0].is_contiguous() and args[0].shape == args[1].shape == args[2].shape
            result = func(*args, **(kwargs or {}))

            def walk(value):
                if isinstance(value, torch.Tensor):
                    if value.device.type == "cpu" and value.numel():
                        if value.untyped_storage().data_ptr() not in allowed:
                            self.new_storage.append((str(func), tuple(value.shape)))
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        walk(item)

            walk(result)
            return result

    for slot in (1, None, 2):
        graph.configure(slot, q, k, v, decay, beta)
        with BufferOnly() as mode:
            graph.run()
        assert mode.new_storage == []


def test_bitwise_equal_compares_raw_bits():
    a = torch.tensor([0.0, 1.5, float("nan")], dtype=torch.float32)
    b = torch.tensor([-0.0, 1.5, float("nan")], dtype=torch.float32)
    assert probe._bitwise_equal(a, a.clone())
    assert not probe._bitwise_equal(a, b)
    payload = a.clone()
    payload.view(torch.int32)[2] += 1
    assert not probe._bitwise_equal(a, payload)
    assert not probe._bitwise_equal(a, a.half())


def test_main_requires_task_queue_zero(monkeypatch, capsys):
    import sys

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setattr(sys, "argv", ["probe_gdn_graph_910a.py", "--model", "unused"])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2
    assert "TASK_QUEUE_ENABLE=0" in capsys.readouterr().err


def test_main_rejects_nonfinite_tolerance(monkeypatch, capsys):
    import sys

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setattr(sys, "argv", ["probe_gdn_graph_910a.py", "--model", "unused", "--atol", "nan"])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2
    assert "finite and nonnegative" in capsys.readouterr().err
