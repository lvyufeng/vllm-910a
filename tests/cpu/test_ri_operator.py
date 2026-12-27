"""Offline CPU simulation of the explicit model-RI expert operator."""

import ctypes as ct
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

import tools.probe_graph_910a as graph_probe
from tools.probe_graph_910a import VerifiedExpertReplay


def _expected(x, ids, weights):
    ws = weights.float()
    idf = ids.int().float()
    scale = (ws * (idf + 1.0)).sum(-1, keepdim=True) * 0.001
    return (x.float() * scale + ws.sum(-1, keepdim=True)).half()


def _inputs(n, seed=1):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2048, generator=generator).half()
    if n:
        ids = torch.stack([torch.randperm(256, generator=generator)[:8] for _ in range(n)]).to(torch.int32)
    else:
        ids = torch.empty((0, 8), dtype=torch.int32)
    weights = torch.randn(n, 8, generator=generator).softmax(-1).half()
    return x, weights, ids


class _FakeStream:
    def __init__(self):
        self.npu_stream = 100
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


class _FakeOp:
    """Stand-in with the Int8Experts ABI and the eager reference contract."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.width = 64
        self.packed = tuple(torch.zeros(2, dtype=torch.int8) for _ in range(4))
        self.xz = torch.zeros((16, 64, 16, 32), dtype=torch.int8)
        self.sx = torch.zeros((16, 8), dtype=torch.float32)
        self.act = torch.empty((128, 64), dtype=torch.float16)
        self.az = torch.zeros((128, 2, 16, 32), dtype=torch.int8)
        self.sa = torch.zeros((128, 8), dtype=torch.float32)
        self.params = {}
        self.stream = _FakeStream()
        self.lib = SimpleNamespace(
            moe_record_bytes=lambda: 32,
            moe_record=lambda *args: 0,
        )
        self.calls = 0

    def __call__(self, x, topk_weights, topk_ids):
        self.calls += 1
        if x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.float16:
            raise ValueError("expected [T,2048] FP16 activations")
        if any(t.device != self.device for t in (x, topk_weights, topk_ids)):
            raise ValueError("all expert inputs must be on the same device")
        n = len(x)
        if topk_ids.shape != (n, 8) or topk_weights.shape != (n, 8):
            raise ValueError("expected [T,8] routing IDs and weights")
        if topk_ids.dtype not in (torch.int32, torch.int64) or topk_weights.dtype not in (
            torch.float16,
            torch.float32,
        ):
            raise ValueError("expected integer expert IDs and FP16/FP32 routing weights")
        host_ids = topk_ids.detach().cpu()
        if ((host_ids < 0) | (host_ids >= 256)).any():
            raise ValueError("expert ID outside [0, 256)")
        if not torch.isfinite(topk_weights.detach().cpu().half()).all():
            raise ValueError("non-finite FP16 routing weights")
        if not n:
            return torch.empty_like(x)
        if n not in self.params:
            self.params[n] = tuple(
                torch.tensor(values, dtype=torch.int32)
                for values in (
                    [n, 2048],
                    [n, 8, self.width, 2048, self.width // 16, 4],
                    [n * 8, self.width],
                    [n, 8, self.width, 2048, 0],
                )
            )
        for tensor in (self.xz, self.sx, self.act, self.az, self.sa):
            tensor.fill_(1)
        return _expected(x, topk_ids.int(), topk_weights.half())


class _Rig:
    def __init__(self):
        self.calls = []
        self.sims = {}
        self.model_to_stream = {}
        self.recorded = []
        self.executions = 0
        self.next_id = 0
        self.tamper = None
        self.record_failure = None

    def new_id(self):
        self.next_id += 1
        return self.next_id


def _make_acl(rig):
    def assign(pointer, value):
        ct.cast(pointer, ct.POINTER(ct.c_void_p)).contents.value = value

    class FakeAcl:
        def __call__(self, name, *args):
            rig.calls.append(name)
            if name == "aclrtCreateStreamWithConfig":
                assign(args[0], rig.new_id())
            elif name == "aclmdlRIBuildBegin":
                assign(args[0], rig.new_id())
            elif name == "aclmdlRIBindStream":
                rig.model_to_stream[args[0].value] = args[1].value
            elif name == "aclmdlRIExecuteAsync":
                model, stream = args[0].value, args[1]
                assert stream == 100
                rig.sims[rig.model_to_stream[model]]()
            elif name == "aclmdlRIDestroy":
                stream = rig.model_to_stream.pop(args[0].value, None)
                rig.sims.pop(stream, None)

    return FakeAcl


def _record(rig, lib, commands, n, width, tensors, stream):
    rig.recorded.append(tensors)
    if rig.record_failure is not None:
        raise RuntimeError(rig.record_failure)
    assert len(tensors) == 17
    x, ids, weights = tensors[:3]
    packed = tensors[3:7]
    scratch = tensors[7:12]
    out = tensors[12]
    params = tensors[13:]
    assert len(packed) == 4 and len(scratch) == 5 and len(params) == 4
    assert n == len(x) and width == 64

    def simulate():
        rig.executions += 1
        for tensor in scratch:
            if tensor.any():
                raise AssertionError("scratch was not cleared before replay")
        if not (out == -1024).all():
            raise AssertionError("output was not poisoned before replay")
        expected = _expected(x, ids, weights)
        if rig.tamper is not None:
            expected = rig.tamper(expected)
        scratch[0].fill_(1)
        out.copy_(expected)

    rig.sims[stream] = simulate
    return None


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    state = _Rig()
    monkeypatch.setattr(graph_probe, "_Acl", _make_acl(state))
    monkeypatch.setattr(
        graph_probe,
        "_record_experts",
        lambda *args: _record(state, *args),
    )
    return state


_EMPTY_STATS = {"rows": 0, "replays": 0, "graphs": 0, "route_changes": 0, "by_rows": {}}


def test_dynamic_routes_reuse_graphs_and_return_independent_results(rig):
    op = _FakeOp()
    replay = VerifiedExpertReplay(op)
    assert replay.stats() == _EMPTY_STATS

    x2a, w2a, ids2a = _inputs(2, 1)
    x2b, w2b, ids2b = _inputs(2, 2)
    x1, w1, ids1 = _inputs(1, 3)

    first = replay(x2a, w2a, ids2a)
    assert torch.equal(first, _expected(x2a, ids2a, w2a))
    assert replay.stats() == {
        "rows": 2,
        "replays": 1,
        "graphs": 1,
        "route_changes": 0,
        "by_rows": {"2": 1},
    }
    assert op.calls == 1 and set(op.params) == {2}
    assert rig.calls.count("aclmdlRIBuildBegin") == 1
    entry = replay._graphs[2]
    recorded = rig.recorded[-1]
    assert all(a is b for a, b in zip(recorded[:3], (entry.x, entry.ids, entry.weights), strict=True))
    assert all(a is b for a, b in zip(recorded[3:7], op.packed, strict=True))
    assert all(a is b for a, b in zip(recorded[7:12], (op.xz, op.sx, op.act, op.az, op.sa), strict=True))
    assert recorded[12] is entry.out
    assert all(a is b for a, b in zip(recorded[13:], op.params[2], strict=True))

    first_before = first.clone()
    second = replay(x2b, w2b, ids2b)
    assert torch.equal(second, _expected(x2b, ids2b, w2b))
    assert torch.equal(first, first_before)
    assert first.data_ptr() != second.data_ptr()
    assert rig.calls.count("aclmdlRIBuildBegin") == 1
    first.fill_(123)
    third = replay(x2a, w2a, ids2a)
    assert torch.equal(third, _expected(x2a, ids2a, w2a))
    assert replay.stats() == {
        "rows": 6,
        "replays": 3,
        "graphs": 1,
        "route_changes": 2,
        "by_rows": {"2": 3},
    }

    only_one = replay(x1, w1, ids1)
    assert torch.equal(only_one, _expected(x1, ids1, w1))
    assert rig.calls.count("aclmdlRIBuildBegin") == 2
    assert rig.calls.count("aclmdlRIExecuteAsync") == 4
    assert op.calls == 4 and set(op.params) == {1, 2}
    assert replay.stats() == {
        "rows": 7,
        "replays": 4,
        "graphs": 2,
        "route_changes": 2,
        "by_rows": {"1": 1, "2": 3},
    }


def test_requires_task_queue_disabled(monkeypatch):
    op = _FakeOp()
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    with pytest.raises(RuntimeError, match="TASK_QUEUE_ENABLE=0"):
        VerifiedExpertReplay(op)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    replay = VerifiedExpertReplay(op)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    x, weights, ids = _inputs(1)
    with pytest.raises(RuntimeError, match="TASK_QUEUE_ENABLE=0"):
        replay(x, weights, ids)
    assert op.calls == 0 and replay.stats() == _EMPTY_STATS


def test_close_destroys_graphs_is_idempotent_and_keeps_op_usable(rig):
    op = _FakeOp()
    replay = VerifiedExpertReplay(op)
    x1, w1, ids1 = _inputs(1, 10)
    x2, w2, ids2 = _inputs(2, 11)
    replay(x1, w1, ids1)
    replay(x2, w2, ids2)
    entry = replay._graphs[1]
    static_x, static_out = entry.x, entry.out
    weak_x, weak_out = weakref.ref(static_x), weakref.ref(static_out)
    del static_x, static_out, entry
    rig.recorded.clear()

    assert rig.calls.count("aclmdlRIBuildBegin") == 2
    assert rig.calls.count("aclmdlRIExecuteAsync") == 2
    assert rig.calls.count("aclmdlRIDestroy") == 0
    replay.close()
    assert rig.calls.count("aclmdlRIDestroy") == 2
    assert rig.calls.count("aclrtDestroyStream") == 2
    assert rig.calls[-2:] == ["aclmdlRIDestroy", "aclrtDestroyStream"]
    assert replay.stats() == {
        "rows": 3,
        "replays": 2,
        "graphs": 0,
        "route_changes": 0,
        "by_rows": {"1": 1, "2": 1},
    }
    gc.collect()
    assert weak_x() is None and weak_out() is None

    count = len(rig.calls)
    replay.close()
    assert len(rig.calls) == count
    with pytest.raises(RuntimeError, match="closed"):
        replay(x1, w1, ids1)
    assert op.calls == 2
    direct = op(x1, w1, ids1)
    assert torch.equal(direct, _expected(x1, ids1, w1))


def test_route_and_shape_errors_propagate_before_graph_creation(rig):
    op = _FakeOp()
    replay = VerifiedExpertReplay(op)
    x, weights, ids = _inputs(2, 20)
    bad_ids = ids.clone()
    bad_ids[0, 0] = 256
    with pytest.raises(ValueError, match="expert ID outside"):
        replay(x, weights, bad_ids)
    bad_weights = weights.clone()
    bad_weights[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        replay(x, bad_weights, ids)
    with pytest.raises(ValueError, match=r"\[T,2048\]"):
        replay(x.float(), weights, ids)
    assert rig.calls == [] and rig.recorded == []
    assert op.calls == 3 and op.params == {}
    assert replay.stats() == _EMPTY_STATS


@pytest.mark.parametrize("n", [0, 17])
def test_rows_outside_range_are_rejected_after_eager_reference(rig, n):
    op = _FakeOp()
    replay = VerifiedExpertReplay(op)
    x, weights, ids = _inputs(n, 30)
    with pytest.raises(ValueError, match="supports 1..16 rows"):
        replay(x, weights, ids)
    assert op.calls == 1 and rig.calls == [] and rig.recorded == []
    assert replay.stats() == _EMPTY_STATS


def test_record_failure_cleans_partial_graph_and_allows_retry(rig):
    op = _FakeOp()
    replay = VerifiedExpertReplay(op)
    x, weights, ids = _inputs(2, 40)
    rig.record_failure = "moe_record failed: -1"
    with pytest.raises(RuntimeError, match="moe_record failed"):
        replay(x, weights, ids)
    assert rig.calls.count("aclmdlRIBuildBegin") == 1
    assert rig.calls.count("aclmdlRIDestroy") == 1
    assert rig.calls.count("aclrtDestroyStream") == 1
    assert replay.stats() == _EMPTY_STATS
    assert op.calls == 1
    rig.record_failure = None
    out = replay(x, weights, ids)
    assert torch.equal(out, _expected(x, ids, weights))
    assert replay.stats()["graphs"] == 1 and replay.stats()["rows"] == 2


def test_mismatch_closes_failed_graph_and_rebuilds_on_retry(rig):
    op = _FakeOp()
    replay = VerifiedExpertReplay(op)
    x2, w2, ids2 = _inputs(2, 50)
    x1, w1, ids1 = _inputs(1, 51)
    replay(x2, w2, ids2)
    rig.tamper = lambda value: value + 1
    with pytest.raises(AssertionError, match="differs from the eager"):
        replay(x1, w1, ids1)
    assert rig.calls.count("aclmdlRIBuildBegin") == 2
    assert rig.calls.count("aclmdlRIDestroy") == 1
    assert replay.stats() == {
        "rows": 2,
        "replays": 1,
        "graphs": 1,
        "route_changes": 0,
        "by_rows": {"2": 1},
    }
    rig.tamper = None
    out = replay(x1, w1, ids1)
    assert torch.equal(out, _expected(x1, ids1, w1))
    assert rig.calls.count("aclmdlRIBuildBegin") == 3
    assert rig.calls.count("aclmdlRIDestroy") == 1
    assert replay.stats() == {
        "rows": 3,
        "replays": 2,
        "graphs": 2,
        "route_changes": 0,
        "by_rows": {"1": 1, "2": 1},
    }

    rig.tamper = lambda value: value + 1
    with pytest.raises(AssertionError, match="differs from the eager"):
        replay(x2, w2, ids2)
    assert rig.calls.count("aclmdlRIDestroy") == 2
    assert replay.stats()["graphs"] == 1 and replay.stats()["replays"] == 2
    rig.tamper = None
    assert torch.equal(replay(x2, w2, ids2), _expected(x2, ids2, w2))
    assert rig.calls.count("aclmdlRIBuildBegin") == 4
    assert replay.stats()["graphs"] == 2 and replay.stats()["replays"] == 3


def test_record_experts_preserves_abi_order_and_checks_status():
    tensors = [torch.empty(1, dtype=torch.int8) for _ in range(17)]
    seen = []

    def moe_record(commands, size, n, width, pointers, count, stream):
        seen.append((size, n, width, count, stream, [pointers[i] for i in range(count)]))
        return 0

    lib = SimpleNamespace(moe_record_bytes=lambda: 32, moe_record=moe_record)
    graph_probe._setup_experts_lib(lib)
    commands = ct.create_string_buffer(lib.moe_record_bytes())
    graph_probe._record_experts(lib, commands, 2, 64, tensors, 77)
    assert seen == [(32, 2, 64, 17, 77, [tensor.data_ptr() for tensor in tensors])]

    lib.moe_record = lambda *args: 7
    with pytest.raises(RuntimeError, match="moe_record failed: 7"):
        graph_probe._record_experts(lib, commands, 2, 64, tensors, 77)
