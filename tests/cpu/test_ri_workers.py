"""Check the explicit expert-replay switch, shutdown evidence and probe guards on CPU."""

import copy
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tools import probe
from tools.qwen4_steps import StepWorker


class FakeOp:
    def __init__(self, layer):
        self.layer = layer
        self.calls = []

    def __call__(self, x, weights, ids):
        self.calls.append((len(x), weights, ids))
        return ("routed", self.layer, len(x))


class FakeCall:
    def __init__(self, layer):
        self.layer = layer
        self.op = FakeOp(layer)
        self.original = self.op
        self.reference = None
        self.rows = 0
        self.min_cosine = 1.0
        self.max_abs = 0.0


class FakeReplay:
    instances = []

    def __init__(self, op):
        self.op = op
        self.calls = []
        self.closed = 0
        self.rows = 0
        self.replays = 0
        self.route_changes = 0
        self.by_rows = {}
        self.last_ids = {}
        FakeReplay.instances.append(self)

    def __call__(self, x, weights, ids):
        result = self.op(x, weights, ids)
        n = len(x)
        self.calls.append((n, weights, ids))
        self.rows += n
        self.replays += 1
        self.by_rows[n] = self.by_rows.get(n, 0) + 1
        current = tuple(tuple(row) for row in ids)
        if n in self.last_ids and self.last_ids[n] != current:
            self.route_changes += 1
        self.last_ids[n] = current
        return result

    def stats(self):
        return {
            "rows": self.rows,
            "replays": self.replays,
            "graphs": len(self.by_rows),
            "route_changes": self.route_changes,
            "by_rows": {str(n): count for n, count in sorted(self.by_rows.items())},
        }

    def close(self):
        self.closed += 1


class Runner:
    def get_model(self):
        return object()


class Worker(StepWorker):
    rank = 0

    def __init__(self):
        self.model_runner = Runner()


def fake_modules(monkeypatch):
    calls = []

    def install_experts(_model, _library, _pair):
        calls[:] = [FakeCall(layer) for layer in range(40)]
        return calls

    experts = ModuleType("int8_experts_910a")
    experts.install_experts = install_experts
    graph = ModuleType("probe_graph_910a")
    FakeReplay.instances = []
    graph.VerifiedExpertReplay = FakeReplay
    monkeypatch.setitem(sys.modules, "int8_experts_910a", experts)
    monkeypatch.setitem(sys.modules, "probe_graph_910a", graph)
    return calls


def enabled_worker(monkeypatch):
    calls = fake_modules(monkeypatch)
    worker = Worker()
    assert worker.enable_int8_experts("lib910a_moe.so", False, verify_ri=True) == (0, 40)
    return worker, calls


def test_only_layer_zero_op_is_wrapped(monkeypatch):
    worker, calls = enabled_worker(monkeypatch)
    assert len(FakeReplay.instances) == 1
    replay = calls[0].op
    assert replay is FakeReplay.instances[0] and replay.op is calls[0].original
    assert all(call.op is call.original for call in calls[1:])

    assert replay([1, 2, 3], [[1, 0]] * 3, [[0] * 8] * 3) == ("routed", 0, 3)
    assert calls[1].op([1], [[1, 0]], [[0] * 8]) == ("routed", 1, 1)
    assert replay.calls == [(3, [[1, 0]] * 3, [[0] * 8] * 3)]
    assert len(calls[0].original.calls) == 1
    assert len(calls[1].original.calls) == 1

    rows = replay.stats()["rows"]
    for call in calls:
        call.rows = rows
    _, stats = worker.int8_expert_counts()
    assert stats["ri"] == replay.stats()
    assert stats["rows"] == [rows] * 40


def test_release_restores_original_op_and_is_idempotent(monkeypatch, capsys):
    worker, calls = enabled_worker(monkeypatch)
    replay = calls[0].op
    original = calls[0].original

    result = worker.release_ri_moe()
    assert result[0] == 0
    evidence = result[1]
    assert evidence == {
        "rank": 0,
        "layer": 0,
        "source": "rpc",
        "restored": True,
        "closed": True,
        "already": False,
    }
    assert calls[0].op is original and replay.closed == 1
    printed = capsys.readouterr().out
    assert "RI_MOE_CLOSE source=rpc rank=0 layer=0 restored=True closed=True already=False" in printed

    again = worker.release_ri_moe()[1]
    assert again["already"] is True and again["restored"] is True and again["source"] == "rpc"
    assert calls[0].op is original and replay.closed == 1
    assert capsys.readouterr().out == ""

    worker.destroy_worker_extension()
    assert calls[0].op is original and replay.closed == 1
    assert capsys.readouterr().out == ""


def test_destroy_worker_extension_is_fallback_cleanup(monkeypatch, capsys):
    worker, calls = enabled_worker(monkeypatch)
    replay = calls[0].op
    worker.destroy_worker_extension()
    assert calls[0].op is calls[0].original and replay.closed == 1
    assert (
        "RI_MOE_CLOSE source=shutdown rank=0 layer=0 restored=True closed=True already=False"
        in capsys.readouterr().out
    )
    worker.destroy_worker_extension()
    assert replay.closed == 1
    assert capsys.readouterr().out == ""


def test_release_requires_success_from_each_distinct_worker(monkeypatch):
    replies = []
    for rank in range(8):
        worker, _ = enabled_worker(monkeypatch)
        worker.rank = rank
        replies.append(worker.release_ri_moe())
    assert probe.check_ri_release(replies, 8) == dict(replies)
    for bad in (replies[:-1], replies + replies[:1], replies[:-1] + replies[:1]):
        with pytest.raises(RuntimeError, match="cleanup"):
            probe.check_ri_release(bad, 8)
    replies[2][1]["closed"] = False
    with pytest.raises(RuntimeError, match="cleanup"):
        probe.check_ri_release(replies, 8)


def test_failed_sync_does_not_report_release_success(monkeypatch):
    worker, calls = enabled_worker(monkeypatch)
    replay = calls[0].op
    original_close = replay.close

    def failure():
        raise RuntimeError("sync failed")

    replay.close = failure
    with pytest.raises(RuntimeError, match="sync failed"):
        worker.release_ri_moe()
    assert calls[0].op is calls[0].original
    replay.close = original_close
    worker.destroy_worker_extension()
    assert replay.closed == 1


def test_release_checks_ownership_before_restoring(monkeypatch, capsys):
    worker, calls = enabled_worker(monkeypatch)
    replay = calls[0].op
    sentinel = object()
    calls[0].op = sentinel
    with pytest.raises(RuntimeError, match="ownership"):
        worker.release_ri_moe()
    assert calls[0].op is sentinel and replay.closed == 0
    assert capsys.readouterr().out == ""

    calls[0].op = replay
    assert worker.release_ri_moe()[1]["restored"] is True
    assert calls[0].op is calls[0].original and replay.closed == 1


def test_disabled_path_keeps_original_behavior(monkeypatch, capsys):
    calls = fake_modules(monkeypatch)
    monkeypatch.setitem(sys.modules, "probe_graph_910a", None)
    monkeypatch.setitem(sys.modules, "tools.probe_graph_910a", None)
    worker = Worker()
    assert worker.enable_int8_experts("lib910a_moe.so", False) == (0, 40)
    assert all(call.op is call.original for call in calls)
    assert getattr(worker, "_ri_moe", None) is None
    _, stats = worker.int8_expert_counts()
    assert "ri" not in stats
    assert worker.release_ri_moe() == (0, {"enabled": False})
    worker.destroy_worker_extension()
    assert capsys.readouterr().out == ""


def test_second_verified_install_is_rejected(monkeypatch):
    worker, calls = enabled_worker(monkeypatch)
    installed = worker._int8_experts
    with pytest.raises(RuntimeError, match="already enabled"):
        worker.enable_int8_experts("lib910a_moe.so", False, verify_ri=True)
    assert worker._int8_experts is installed is calls and len(FakeReplay.instances) == 1


def ri_args(tmp_path, **overrides):
    library = tmp_path / "lib910a_moe.so"
    library.write_bytes(b"")
    values = dict(
        model=tmp_path,
        tp_size=8,
        real=True,
        init_only=False,
        mtp=False,
        trace=None,
        trace_steps=None,
        trace_prefill=None,
        pad_qkvz=False,
        prompt_ids=[1, 2, 3],
        max_tokens=2,
        logprobs=None,
        repeat=2,
        interleave_ids=None,
        kv_cache_mib=256,
        max_num_batched_tokens=16,
        pd_role=None,
        pd_dir=None,
        int8_head=None,
        pair_head=False,
        int8_moe=library,
        pair_moe=False,
        verify_ri_moe=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_ri_moe_accepts_explicit_safe_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    args = ri_args(tmp_path, interleave_ids=[4, 5])
    assert probe.verify_ri_moe_error(args) is None
    args.verify_ri_moe = False
    assert probe.verify_ri_moe_error(ri_args(tmp_path, verify_ri_moe=False, repeat=1, int8_moe=None)) is None


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"int8_moe": None}, "requires --int8-moe"),
        ({"repeat": 1}, "repeat >= 2"),
        ({"max_num_batched_tokens": 0}, "1..16"),
        ({"max_num_batched_tokens": 17}, "1..16"),
        ({"max_num_batched_tokens": 16, "prompt_ids": list(range(17))}, "batch budget"),
        ({"max_num_batched_tokens": 2, "interleave_ids": [4, 5, 6]}, "batch budget"),
        ({"int8_head": "head.so"}, "no INT8 head"),
        ({"pair_head": True}, "no INT8 head"),
        ({"pair_moe": True}, "no INT8 head"),
        ({"pd_role": "producer"}, "no INT8 head"),
        ({"pd_dir": "transfer"}, "no INT8 head"),
        ({"mtp": True}, "no INT8 head"),
        ({"trace": "trace.safetensors"}, "no INT8 head"),
        ({"trace_steps": "steps"}, "no INT8 head"),
        ({"trace_prefill": "prefill"}, "no INT8 head"),
        ({"pad_qkvz": True}, "no INT8 head"),
    ],
)
def test_ri_moe_rejects_unsupported_configuration(tmp_path, monkeypatch, changes, message):
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    assert message in probe.verify_ri_moe_error(ri_args(tmp_path, **changes))


def test_ri_moe_requires_eager_task_queue(tmp_path, monkeypatch):
    args = ri_args(tmp_path)
    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    assert "TASK_QUEUE_ENABLE=0" in probe.verify_ri_moe_error(args)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    assert "TASK_QUEUE_ENABLE=0" in probe.verify_ri_moe_error(args)


def test_probe_rejects_ri_moe_without_repeats(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"architectures": ["Qwen4ExpForCausalLM"]}')
    library = tmp_path / "lib910a_moe.so"
    library.write_bytes(b"")
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe.py",
            "--model",
            str(tmp_path),
            "--real",
            "--int8-moe",
            str(library),
            "--kv-cache-mib",
            "256",
            "--verify-ri-moe",
            "--repeat",
            "1",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        probe.main()


def valid_ri(**overrides):
    values = {
        "rows": 100,
        "replays": 80,
        "graphs": 2,
        "route_changes": 2,
        "by_rows": {"1": 70, "3": 10},
    }
    values.update(overrides)
    return values


def valid_stats(ri=None, ranks=8):
    ri = valid_ri() if ri is None else ri
    return {rank: {"rows": [ri["rows"]] * 40, "ri": copy.deepcopy(ri)} for rank in range(ranks)}


def test_ri_stats_accept_all_ranks_and_progress():
    stats = valid_stats()
    first = probe.check_ri_stats(stats, 8)
    assert first == valid_ri()
    previous = valid_ri(rows=97, replays=79, by_rows={"1": 70, "3": 9}, route_changes=1)
    later = valid_ri()
    assert probe.check_ri_stats(valid_stats(later), 8, previous) == later
    probe.check_ri_route_change(first)
    with pytest.raises(RuntimeError, match="no routing change"):
        probe.check_ri_route_change(valid_ri(route_changes=0))


def test_ri_stats_fail_on_missing_rank_or_rank_fields():
    stats = valid_stats()
    del stats[7]
    with pytest.raises(RuntimeError, match="missing ranks"):
        probe.check_ri_stats(stats, 8)
    stats = valid_stats()
    del stats[3]["ri"]
    with pytest.raises(RuntimeError, match="Missing RI expert stats"):
        probe.check_ri_stats(stats, 8)
    stats = valid_stats()
    stats[2]["ri"]["extra"] = 1
    with pytest.raises(RuntimeError, match="Missing RI expert stats"):
        probe.check_ri_stats(stats, 8)


@pytest.mark.parametrize(
    "ri,message",
    [
        (valid_ri(rows=99), "Inconsistent RI expert row counts"),
        (valid_ri(by_rows={"1": 70, "17": 10}, rows=240, replays=80), "Invalid RI expert row shape"),
        (valid_ri(by_rows={"1": 70, "03": 10}), "Invalid RI expert row shape"),
        (valid_ri(by_rows={"1": 70, "3": 0}), "Invalid RI expert row shape"),
        (valid_ri(graphs=1), "graph count"),
        (valid_ri(route_changes=81), "Implausible"),
        (valid_ri(replays=0), "Implausible"),
    ],
)
def test_ri_stats_reject_implausible_counters(ri, message):
    with pytest.raises(RuntimeError, match=message):
        probe.check_ri_stats(valid_stats(ri), 8)


def test_ri_stats_reject_row_and_rank_disagreement():
    stats = valid_stats()
    stats[1]["rows"][0] = 99
    with pytest.raises(RuntimeError, match="disagree with layer 0"):
        probe.check_ri_stats(stats, 8)
    stats = valid_stats()
    stats[4] = {"rows": [101] * 40, "ri": valid_ri(rows=101, replays=81, by_rows={"1": 71, "3": 10})}
    with pytest.raises(RuntimeError, match="differ across TP ranks"):
        probe.check_ri_stats(stats, 8)


def test_ri_stats_require_strict_request_progress():
    current = valid_ri()
    with pytest.raises(RuntimeError, match="went backwards"):
        probe.check_ri_stats(valid_stats(current), 8, valid_ri(rows=101, replays=81, by_rows={"1": 71, "3": 10}))
    with pytest.raises(RuntimeError, match="did not advance"):
        probe.check_ri_stats(valid_stats(current), 8, current)
    with pytest.raises(RuntimeError, match="row shape counts went backwards"):
        probe.check_ri_stats(valid_stats(current), 8, valid_ri(rows=98, by_rows={"1": 71, "3": 9}))
