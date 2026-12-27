"""Offline simulated tests for tools/probe_pd_pair_910a.py (no devices, no vLLM)."""

import io
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from tools import probe_pd_pair_910a as pair

PROMPT = [10, 20, 30, 40, 50]
PREFIX = PROMPT[:-1]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("FAKE_PAIR_SCENARIO", raising=False)
    monkeypatch.delenv("FAKE_PAIR_PROMPT", raising=False)


def _model(tmp_path):
    model = tmp_path / "model"
    if not model.exists():
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    return model


def _pair_args(tmp_path, *, work=None, prompt=PROMPT, max_tokens=2, extra=()):
    parser = pair._build_parser()
    argv = [
        "--model",
        str(_model(tmp_path)),
        "--real",
        "--prompt-ids",
        *[str(t) for t in prompt],
        "--max-tokens",
        str(max_tokens),
        "--kv-cache-mib",
        "256",
        "--max-num-batched-tokens",
        "8",
        "--work-dir",
        str(Path(work) if work is not None else tmp_path / "work"),
        *extra,
    ]
    args = parser.parse_args(argv)
    pair._validate_pair_args(parser, args)
    return args


def _role_args(tmp_path, role, pd_dir, **overrides):
    parser = pair._build_parser()
    args = parser.parse_args(
        [
            "--model",
            str(_model(tmp_path)),
            "--real",
            "--tp-size",
            "4",
            "--prompt-ids",
            *[str(t) for t in PROMPT],
            "--max-tokens",
            "2",
            "--kv-cache-mib",
            "256",
            "--max-num-batched-tokens",
            "8",
            "--role",
            role,
            "--pd-dir",
            str(pd_dir),
            "--handoff-timeout",
            "1.0",
        ]
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class _FakeEngine:
    def __init__(self, *, tokens=(7,), cached=0, finish_reason="length", logprobs=None, calls=None):
        self.tokens, self.cached, self.finish_reason = list(tokens), cached, finish_reason
        self.logprob_values = None if logprobs is None else list(logprobs)
        self.calls = [] if calls is None else calls

    def generate(self, prompts, params, use_tqdm=False):
        self.calls.append(("generate", prompts, params))
        rows = None
        if self.logprob_values is not None:
            rows = [
                {token: SimpleNamespace(logprob=value), 999: SimpleNamespace(logprob=value - 5.0)}
                for token, value in zip(self.tokens, self.logprob_values, strict=True)
            ]
        completion = SimpleNamespace(token_ids=self.tokens, finish_reason=self.finish_reason, logprobs=rows)
        return [SimpleNamespace(outputs=[completion], num_cached_tokens=self.cached)]


class _FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _fake_connector(*, wait_error=None, calls=None):
    def make_kv_transfer_config(path, *, producer, **kwargs):
        if calls is not None:
            calls.append(("config", path, producer))
        return {"kv_role": "kv_producer" if producer else "kv_consumer"}

    def wait_for_handoff(path, prefix, tp_size, timeout_s=30.0):
        if calls is not None:
            calls.append(("wait", list(prefix), tp_size, timeout_s))
        if wait_error is not None:
            raise wait_error
        return {"prefix_tokens": list(prefix)}

    return SimpleNamespace(make_kv_transfer_config=make_kv_transfer_config, wait_for_handoff=wait_for_handoff)


def _invoke_role(role_args, engine, connector, stdin, calls=None):
    def factory(args, role, conn):
        if calls is not None:
            calls.append(("factory", role, conn is connector))
        return engine, SimpleNamespace(SamplingParams=_FakeSamplingParams), conn

    out = io.StringIO()
    rc = pair._run_role(role_args, engine_factory=factory, connector=connector, stdin=stdin, stdout=out)
    return rc, out.getvalue()


class _GateStream:
    def __init__(self):
        self.lines = queue.Queue()

    def push(self, line):
        self.lines.put(line)

    def readline(self):
        return self.lines.get(timeout=5)


def _restore_line(rank, prefix_len=4, req="d-0"):
    return f"PdHandoffConnector910A: verified restore request={req} rank={rank} prefix_len={prefix_len} components=2 bytes=32"


def _write_rank(
    pages, rank, prefix, *, prefix_len=None, tp_size=4, tp_rank=None, fmt="qwen4-pd-910a-v1", mode=0o600, **extra
):
    descriptor = {
        "format": fmt,
        "prefix_len": len(prefix) if prefix_len is None else prefix_len,
        "prefix_tokens": list(prefix),
        "config_sig": "a" * 64,
        "tp_size": tp_size,
        "num_blocks": 16,
        "group_block_counts": [2, 1, 1, 1],
        "request_id": "p-0",
        "tp_rank": rank if tp_rank is None else tp_rank,
    }
    descriptor.update(extra)
    path = pages / f"handoff.r{rank}.safetensors"
    save_file(
        {"x": np.zeros(1, dtype=np.float32)}, str(path), metadata={"qwen4_pd_handoff": json.dumps(descriptor)}
    )
    os.chmod(path, mode)
    return path


def _make_private_dir(path):
    path.mkdir(mode=0o700)
    os.chmod(path, 0o700)
    return path


# ---------------------------------------------------------------------------
# CLI validation and directory safety
# ---------------------------------------------------------------------------
def test_cli_validation(monkeypatch, tmp_path, capsys):
    model = _model(tmp_path)

    def base(**overrides):
        values = {
            "--model": str(model),
            "--real": True,
            "--prompt-ids": ["10", "20", "30", "40", "50"],
            "--max-tokens": "2",
            "--kv-cache-mib": "256",
            "--max-num-batched-tokens": "8",
        }
        values.update(overrides)
        argv = []
        for flag, value in values.items():
            if value is None or value is False:
                continue
            if value is True:
                argv.append(flag)
            elif isinstance(value, list):
                argv += [flag, *[str(item) for item in value]]
            else:
                argv += [flag, str(value)]
        return argv

    def work(index):
        return ["--work-dir", str(tmp_path / f"w{index}")]

    def expect(argv, match, env=None):
        if env is None:
            monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", env)
        with pytest.raises(SystemExit) as exc:
            pair.main(argv)
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert match in err, f"{argv}: {err}"
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    expect(base(**{"--real": False}) + work(1), "require --real")
    expect(base(**{"--kv-cache-mib": None}) + work(2), "--kv-cache-mib")
    expect(base(**{"--prompt-ids": ["10"]}) + work(3), "2..max_num_batched_tokens")
    expect(base(**{"--max-num-batched-tokens": "4"}) + work(4), "2..max_num_batched_tokens")
    expect(base(**{"--max-tokens": "0"}) + work(5), "max-tokens >= 1")
    expect(base(**{"--max-tokens": "124"}) + work(6), "max-tokens <= 128")
    expect(base(**{"--tp-size": "8"}) + work(7), "--tp-size 4")
    expect(base(**{"--p-devices": "0,1,2"}) + work(8), "exactly 4")
    expect(base(**{"--p-devices": "0,0,1,2"}) + work(9), "unique")
    expect(base(**{"--d-devices": "3,4,5,6"}) + work(10), "disjoint")
    expect(base() + ["--work-dir", "relative"], "absolute")
    expect(base() + ["--work-dir", str(model)], "new path")
    expect(base() + ["--pd-dir", str(tmp_path / "x")] + work(11), "internal")
    expect(base(**{"--ready-timeout": "inf"}) + work(12), "finite and positive")
    expect(base(**{"--run-timeout": "nan"}) + work(13), "finite and positive")
    expect(base(**{"--stop-timeout": "0"}) + work(14), "finite and positive")
    expect(base() + work(15), "not all visible", env="0,1,2,3")
    expect(base() + work(16), "must be numeric", env="0,1,2,x")
    expect(base() + work(19), "must be numeric", env="")
    expect(base() + work(20), "must be numeric", env="0,1,2,3,,4,5,6,7")
    expect(base(**{"--prompt-ids": ["-1", "2"]}) + work(21), "must be non-negative")
    role_base = [
        "--model",
        str(model),
        "--real",
        "--prompt-ids",
        "10",
        "20",
        "30",
        "40",
        "50",
        "--max-tokens",
        "2",
        "--kv-cache-mib",
        "256",
        "--max-num-batched-tokens",
        "8",
    ]
    expect(role_base + ["--role", "producer"], "--role requires --pd-dir")
    expect(role_base + ["--role", "producer", "--pd-dir", "rel"], "must be absolute")
    expect(role_base + ["--role", "producer", "--pd-dir", str(tmp_path / "p")], "ASCEND_RT_VISIBLE_DEVICES")
    expect(
        role_base + ["--role", "producer", "--pd-dir", str(tmp_path / "p")],
        "ASCEND_RT_VISIBLE_DEVICES",
        env="0,1,2,3,4",
    )
    bad = tmp_path / "badmodel"
    bad.mkdir()
    expect(["--model", str(bad), "--real", "--kv-cache-mib", "256"] + work(17), "config.json")
    (bad / "config.json").write_text(json.dumps({"architectures": ["Other"]}))
    expect(["--model", str(bad), "--real", "--kv-cache-mib", "256"] + work(18), "Qwen4ExpForCausalLM")


def test_work_dir_exclusive_private_and_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(pair, "_TMP_PARENT", tmp_path)
    work1, pages1 = pair._make_work_dir(None)
    work2, _ = pair._make_work_dir(None)
    assert work1 != work2
    for path in (work1, pages1):
        assert path.is_dir() and (path.stat().st_mode & 0o077) == 0
    assert list(pages1.iterdir()) == []
    assert pair._make_work_dir(tmp_path / "custom")[1].name == "pages"

    existing = tmp_path / "existing"
    existing.mkdir(mode=0o700)
    sentinel = existing / "keep.txt"
    sentinel.write_text("old request data")
    with pytest.raises(pair._PairError, match="already exists"):
        pair._make_work_dir(existing)
    assert sentinel.read_text() == "old request data"
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(pair._PairError, match="already exists"):
        pair._make_work_dir(link)
    assert target.exists()
    with pytest.raises(pair._PairError, match="already exists"):
        pair._make_work_dir(sentinel)
    with pytest.raises(pair._PairError, match="absolute"):
        pair._make_work_dir(Path("relative"))
    loose = tmp_path / "loose"
    loose.mkdir()
    os.chmod(loose, 0o755)
    with pytest.raises(pair._PairError, match="owner-only"):
        pair._require_private(loose, "work", directory=True)
    os.chmod(loose, 0o700)
    file_path = loose / "f"
    file_path.write_text("x")
    os.chmod(file_path, 0o644)
    with pytest.raises(pair._PairError, match="owner-only"):
        pair._require_private(file_path, "file")


def test_engine_kwargs_contract(tmp_path):
    args = _role_args(tmp_path, "producer", tmp_path / "pages")
    connector = SimpleNamespace(make_kv_transfer_config=lambda path, producer: {"path": path, "producer": producer})
    kwargs = pair._engine_kwargs(args, "producer", connector)
    assert kwargs == {
        "model": str(args.model),
        "tensor_parallel_size": 4,
        "enforce_eager": True,
        "dtype": "float16",
        "trust_remote_code": True,
        "load_format": "safetensors",
        "max_model_len": 128,
        "max_num_batched_tokens": 8,
        "max_num_seqs": 1,
        "gpu_memory_utilization": 0.8,
        "kv_cache_memory_bytes": 256 << 20,
        "enable_prefix_caching": False,
        "speculative_config": None,
        "disable_log_stats": False,
        "kv_transfer_config": {"path": str(tmp_path / "pages"), "producer": True},
    }
    assert pair._engine_kwargs(args, "consumer", connector)["kv_transfer_config"]["producer"] is False


# ---------------------------------------------------------------------------
# role mode with a fake engine (no devices, no vLLM)
# ---------------------------------------------------------------------------
def test_producer_role_gates_holds_and_checks(tmp_path, capsys):
    args = _role_args(tmp_path, "producer", tmp_path / "pages")
    calls = []
    engine = _FakeEngine(tokens=[7], cached=0, calls=calls)
    connector = _fake_connector(calls=calls)
    rc, out = _invoke_role(args, engine, connector, io.StringIO("GO\nSTOP\n"), calls)
    assert rc == 0
    assert "PD_PAIR_READY role=producer" in out
    assert "PD_OK role=producer cached=0 tp=4 tokens=[7]" in out
    assert [c[0] for c in calls] == ["factory", "generate", "wait"]
    prompt, params = calls[1][1], calls[1][2]
    assert prompt == [{"prompt_token_ids": PREFIX}]
    assert (
        params.max_tokens == 1 and params.temperature == 0 and params.ignore_eos is True and params.logprobs is None
    )
    assert calls[2][1:] == (PREFIX, 4, 1.0)

    # the producer must stay alive after PD_OK until STOP/EOF
    gate = _GateStream()
    out = io.StringIO()
    result = {}
    thread = threading.Thread(
        target=lambda: result.setdefault(
            "rc",
            pair._run_role(
                args,
                engine_factory=lambda a, r, c: (engine, SimpleNamespace(SamplingParams=_FakeSamplingParams), c),
                connector=connector,
                stdin=gate,
                stdout=out,
            ),
        )
    )
    thread.start()
    gate.push("GO\n")
    deadline = time.monotonic() + 2.0
    while "PD_OK role=producer" not in out.getvalue() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "PD_OK role=producer" in out.getvalue()
    assert thread.is_alive()
    gate.push("STOP\n")
    thread.join(timeout=2.0)
    assert not thread.is_alive() and result["rc"] == 0

    # EOF on the gate also ends the hold, while missing GO fails before generate
    assert _invoke_role(args, engine, connector, io.StringIO("GO\n"))[0] == 0
    calls.clear()
    rc, out = _invoke_role(args, engine, connector, io.StringIO(""))
    assert rc == 1 and "PD_PAIR_FAIL role=producer" in out and "PD_OK" not in out
    assert all(c[0] != "generate" for c in calls)

    for engine, connector, match in [
        (
            _FakeEngine(tokens=[7], cached=0),
            _fake_connector(wait_error=TimeoutError("handoff timeout")),
            "PD_PAIR_FAIL",
        ),
        (_FakeEngine(tokens=[7], cached=1), _fake_connector(), "PD_PAIR_FAIL"),
        (_FakeEngine(tokens=[7], cached=0, finish_reason="stop"), _fake_connector(), "PD_PAIR_FAIL"),
    ]:
        rc, out = _invoke_role(args, engine, connector, io.StringIO("GO\n"))
        assert rc == 1 and match in out and "PD_OK" not in out


def test_consumer_role_waits_before_generate_and_checks(tmp_path, capsys):
    args = _role_args(tmp_path, "consumer", tmp_path / "pages")
    calls = []
    engine = _FakeEngine(tokens=[8, 9], cached=4, calls=calls)
    connector = _fake_connector(calls=calls)
    rc, out = _invoke_role(args, engine, connector, io.StringIO("GO\n"), calls)
    assert rc == 0
    assert "PD_PAIR_READY role=consumer" in out
    assert "PD_OK role=consumer cached=4 tp=4 tokens=[8,9]" in out
    assert [c[0] for c in calls] == ["factory", "wait", "generate"]
    assert calls[1][1:] == (PREFIX, 4, 1.0)
    prompt, params = calls[2][1], calls[2][2]
    assert prompt == [{"prompt_token_ids": PROMPT}]
    assert (
        params.max_tokens == 2 and params.temperature == 0 and params.ignore_eos is True and params.logprobs is None
    )

    # logprob evidence path still works through probe.check_output
    log_args = _role_args(tmp_path, "consumer", tmp_path / "pages", logprobs=5)
    log_engine = _FakeEngine(tokens=[8, 9], cached=4, logprobs=[0.0, 0.0])
    calls2 = []
    rc, out = _invoke_role(log_args, log_engine, _fake_connector(calls=calls2), io.StringIO("GO\n"))
    assert rc == 0 and "PD_OK role=consumer" in out
    assert capsys.readouterr().out.count("TOP_LOGPROBS") == 2

    cases = [
        (
            _FakeEngine(tokens=[8, 9], cached=4),
            _fake_connector(wait_error=TimeoutError("handoff timeout")),
            "PD_PAIR_FAIL",
        ),
        (_FakeEngine(tokens=[8, 9], cached=3), _fake_connector(), "PD_PAIR_FAIL"),
        (_FakeEngine(tokens=[8], cached=4), _fake_connector(), "PD_PAIR_FAIL"),
        (_FakeEngine(tokens=[8, 9], cached=4, finish_reason="stop"), _fake_connector(), "PD_PAIR_FAIL"),
    ]
    for engine, connector, match in cases:
        rc, out = _invoke_role(args, engine, connector, io.StringIO("GO\n"))
        assert rc == 1 and match in out and "PD_OK" not in out


# ---------------------------------------------------------------------------
# restore-log and handoff evidence
# ---------------------------------------------------------------------------
def test_restore_lines_handle_concatenated_stdout():
    all_in_one = "noise " + "".join(_restore_line(rank) for rank in (2, 0, 3, 1)) + " trailing"
    assert pair.check_restore_lines([all_in_one], 4, 4) == [0, 1, 2, 3]
    lines = ["plain log", _restore_line(3), _restore_line(1) + _restore_line(0), _restore_line(2)]
    assert pair.check_restore_lines(lines, 4, 4) == [0, 1, 2, 3]
    assert pair.check_restore_lines(["prefix\r" + _restore_line(rank, req="q-9") for rank in range(4)], 4, 4) == [
        0,
        1,
        2,
        3,
    ]
    with pytest.raises(pair._PairError, match="verified restore per rank"):
        pair.check_restore_lines([_restore_line(0), _restore_line(1), _restore_line(2)], 4, 4)
    with pytest.raises(pair._PairError, match="verified restore per rank"):
        pair.check_restore_lines([_restore_line(0), _restore_line(1), _restore_line(2), _restore_line(2)], 4, 4)
    with pytest.raises(pair._PairError, match="prefix_len mismatch"):
        pair.check_restore_lines([_restore_line(rank, prefix_len=3) for rank in range(4)], 4, 4)
    for bad in (_restore_line(3, req="stale"), _restore_line(3).replace("bytes=32", "bytes=0")):
        with pytest.raises(pair._PairError, match="restore records disagree"):
            pair.check_restore_lines([_restore_line(i) for i in range(3)] + [bad], 4, 4)


def _evidence_state(tmp_path):
    state = {
        "work": _make_private_dir(tmp_path / "work"),
        "pages": _make_private_dir(tmp_path / "pages"),
        "tmp": tmp_path,
    }
    for rank in range(4):
        _write_rank(state["pages"], rank, PREFIX)
    state["args"] = _pair_args(tmp_path, work=tmp_path / "unused-work")
    state["p_ok"] = {"role": "producer", "cached": "0", "tp": "4", "tokens": "[7]"}
    state["d_ok"] = {"role": "consumer", "cached": "4", "tp": "4", "tokens": "[8,9]"}
    state["lines"] = [_restore_line(2) + _restore_line(3), _restore_line(0), _restore_line(1)]
    return state


def _evidence(state):
    return pair.check_pair_evidence(
        args=state["args"], pages_dir=state["pages"], p_ok=state["p_ok"], d_ok=state["d_ok"], d_lines=state["lines"]
    )


def test_handoff_evidence_accepts_complete_private_state(tmp_path):
    result = _evidence(_evidence_state(tmp_path))
    assert result == {"ranks": [0, 1, 2, 3], "p_tokens": [7], "d_tokens": [8, 9]}


def test_evidence_constants_match_connector_source():
    source = (Path(__file__).resolve().parents[2] / "tools" / "pd_connector_910a.py").read_text()
    assert '_FORMAT = "qwen4-pd-910a-v1"' in source
    assert '_METADATA_KEY = "qwen4_pd_handoff"' in source
    assert 'f"handoff.r{int(rank)}.safetensors"' in source
    assert "verified restore request=%s rank=%d prefix_len=%d components=%d bytes=%d" in source


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda s: s.update(p_ok=None), "missing producer or consumer"),
        (lambda s: s.update(d_ok=None), "missing producer or consumer"),
        (lambda s: s["p_ok"].update(role="consumer"), "unexpected PD_OK roles"),
        (lambda s: s["p_ok"].update(cached="1"), "expected producer cached=0"),
        (lambda s: s["d_ok"].update(cached="3"), "expected producer cached=0"),
        (lambda s: s["d_ok"].update(cached="x"), "malformed PD_OK marker"),
        (lambda s: s["p_ok"].update(tp="8"), "unexpected TP size"),
        (lambda s: s["p_ok"].update(tokens="[7,8]"), "producer tokens"),
        (lambda s: s["d_ok"].update(tokens="[8]"), "consumer tokens"),
        (lambda s: s["d_ok"].update(tokens='["a",8]'), "consumer tokens"),
        (lambda s: s["lines"].pop(), "verified restore per rank"),
        (lambda s: s["lines"].append(_restore_line(0)), "verified restore per rank"),
        (lambda s: s["lines"].__setitem__(1, _restore_line(0, prefix_len=3)), "prefix_len mismatch"),
        (
            lambda s: [_write_rank(s["pages"], r, PREFIX, prefix_len=3) for r in range(4)],
            "does not match the producer prefix",
        ),
        (lambda s: _write_rank(s["pages"], 1, PREFIX, config_sig="b" * 64), "disagrees with rank 0"),
        (lambda s: _write_rank(s["pages"], 1, PREFIX, request_id="p-old"), "disagrees with rank 0"),
        (lambda s: _write_rank(s["pages"], 1, PREFIX, request_id=""), "missing producer request id"),
        (lambda s: _write_rank(s["pages"], 2, PREFIX, fmt="other"), "unexpected handoff format"),
        (lambda s: _write_rank(s["pages"], 2, PREFIX, tp_rank=3), "wrong tp_rank/tp_size"),
        (
            lambda s: [_write_rank(s["pages"], r, PREFIX, group_block_counts=[]) for r in range(4)],
            "group_block_counts",
        ),
        (lambda s: (s["pages"] / "handoff.r3.safetensors").unlink(), "unexpected handoff directory contents"),
        (lambda s: (s["pages"] / "stale.bin").write_text("x"), "unexpected handoff directory contents"),
        (lambda s: os.chmod(s["pages"] / "handoff.r1.safetensors", 0o644), "owner-only"),
        (lambda s: os.chmod(s["pages"], 0o755), "owner-only"),
        (lambda s: (s["pages"] / "handoff.r3.safetensors").write_bytes(b"junk"), "unreadable handoff rank 3"),
        (
            lambda s: (
                (s["pages"] / "handoff.r3.safetensors").unlink()
                or (s["pages"] / "handoff.r3.safetensors").symlink_to(s["pages"] / "handoff.r0.safetensors")
            ),
            "unreadable handoff rank 3",
        ),
    ],
)
def test_handoff_evidence_rejects_bad_state(tmp_path, mutate, match):
    state = _evidence_state(tmp_path)
    mutate(state)
    with pytest.raises(pair._PairError, match=match):
        _evidence(state)


# ---------------------------------------------------------------------------
# coordinator with fake child processes
# ---------------------------------------------------------------------------
FAKE_ROLE = r"""
import json, os, signal, stat, subprocess, sys, time
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file

role, trace_dir, pages_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
scenario = json.loads(os.environ.get("FAKE_PAIR_SCENARIO", "{}"))
behavior = scenario.get(role, {})
prompt = json.loads(os.environ.get("FAKE_PAIR_PROMPT", "[]"))
prefix = prompt[:-1]
events = trace_dir / f"{role}.jsonl"

def record(event, **data):
    with open(events, "a") as handle:
        handle.write(json.dumps({"event": event, "t": time.time_ns(), "pid": os.getpid(), **data}) + "\n")

def emit(line):
    print(line, flush=True)

record("start", cwd=os.getcwd(), devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), pages_entries=len(list(pages_dir.iterdir())),
       pages_mode=stat.S_IMODE(os.stat(pages_dir).st_mode))
if behavior.get("leave_worker"):
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    record("worker", pid=worker.pid)
    sys.exit(7)
if behavior.get("spawn_orphan"):
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    record("orphan", pid=orphan.pid)
if behavior.get("hang_before_ready"):
    time.sleep(30)
if behavior.get("delay_before_ready"):
    time.sleep(behavior["delay_before_ready"])
if behavior.get("fail_ready"):
    emit(f'PD_PAIR_FAIL role={role} error="simulated ready failure"')
    sys.exit(1)
record("ready")
emit(f"PD_PAIR_READY role={role}")
if "exit_after_ready" in behavior:
    sys.exit(behavior["exit_after_ready"])
if sys.stdin.readline().strip() != "GO":
    record("bad_gate")
    sys.exit(1)
record("go")
if behavior.get("delay"):
    time.sleep(behavior["delay"])
if role == "producer":
    if behavior.get("fail_request"):
        emit('PD_PAIR_FAIL role=producer error="simulated request failure"')
        sys.exit(1)
    if behavior.get("publish", True):
        count = behavior.get("publish_ranks", 4)
        for rank in range(count):
            desc = {"format": "qwen4-pd-910a-v1", "prefix_len": len(prefix), "prefix_tokens": prefix,
                    "config_sig": "a" * 64, "tp_size": 4, "num_blocks": 16, "group_block_counts": [2, 1, 1, 1],
                    "request_id": "p-0", "tp_rank": rank}
            path = pages_dir / f"handoff.r{rank}.safetensors"
            tmp = pages_dir / f".tmp-r{rank}"
            save_file({"x": np.zeros(1, dtype=np.float32)}, str(tmp), metadata={"qwen4_pd_handoff": json.dumps(desc)})
            os.chmod(tmp, behavior.get("rank_mode", 0o600))
            os.replace(tmp, path)
        if behavior.get("extra_file"):
            path = pages_dir / behavior["extra_file"]
            path.write_text("stale")
            os.chmod(path, 0o600)
        record("published", ranks=count)
    cached = behavior.get("cached", 0)
    tokens = behavior.get("tokens", [7])
    emit(f"PD_OK role=producer cached={cached} tp=4 tokens={json.dumps(tokens, separators=(',', ':'))}")
    record("ok")
    if "exit_after_ok" in behavior:
        sys.exit(behavior["exit_after_ok"])
    if behavior.get("ignore_stop"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(30)
        sys.exit(0)
    while True:
        line = sys.stdin.readline()
        if line == "" or line.strip() == "STOP":
            break
    record("stop")
    sys.exit(behavior.get("stop_exit", 0))
else:
    if behavior.get("fail_wait"):
        emit('PD_PAIR_FAIL role=consumer error="simulated handoff wait failure"')
        sys.exit(1)
    expected = behavior.get("expected_ranks", 4)
    deadline = time.time() + behavior.get("wait_timeout", 5.0)
    while True:
        present = sum((pages_dir / f"handoff.r{rank}.safetensors").exists() for rank in range(4))
        if present >= expected or behavior.get("no_wait"):
            break
        if time.time() > deadline:
            emit(f'PD_PAIR_FAIL role=consumer error="timed out waiting for {expected} rank files"')
            sys.exit(1)
        time.sleep(0.02)
    record("files_ready", count=present)
    if behavior.get("fail_run"):
        emit('PD_PAIR_FAIL role=consumer error="simulated request failure"')
        sys.exit(1)
    if behavior.get("hang_run"):
        time.sleep(30)
        sys.exit(0)
    ranks = behavior.get("restore_ranks", [0, 1, 2, 3])
    restore_len = behavior.get("restore_prefix_len", len(prefix))
    restore_lines = [f"PdHandoffConnector910A: verified restore request=d-0 rank={rank} prefix_len={restore_len} components=2 bytes=32" for rank in ranks]
    if behavior.get("concat_restores"):
        emit("".join(restore_lines))
    else:
        for line in restore_lines:
            emit(line)
    record("restored", ranks=ranks)
    cached = behavior.get("cached", len(prefix))
    tokens = behavior.get("tokens", [8, 9])
    emit(f"PD_OK role=consumer cached={cached} tp=4 tokens={json.dumps(tokens, separators=(',', ':'))}")
    record("ok")
    if behavior.get("fast_exit"):
        os._exit(0)
    sys.exit(behavior.get("exit_after_ok", 0))
"""


def _install_fake_role(tmp_path, name="trace"):
    script = tmp_path / "fake_role.py"
    if not script.exists():
        script.write_text(FAKE_ROLE)
    trace = tmp_path / name
    trace.mkdir(exist_ok=True)
    return script, trace


def _run_fake(tmp_path, monkeypatch, scenario, *, prompt=PROMPT, work_name="work", extra=()):
    args = _pair_args(tmp_path, work=tmp_path / work_name, prompt=prompt, extra=extra)
    script, trace = _install_fake_role(tmp_path, name=f"trace-{work_name}")
    monkeypatch.setenv("FAKE_PAIR_SCENARIO", json.dumps(scenario))
    monkeypatch.setenv("FAKE_PAIR_PROMPT", json.dumps(list(prompt)))
    out = io.StringIO()

    def build(_args, role, pages_dir):
        return [sys.executable, str(script), role, str(trace), str(pages_dir)]

    started = time.monotonic()
    rc = pair._run_pair(args, role_command=build, out=out)
    elapsed = time.monotonic() - started
    return SimpleNamespace(rc=rc, out=out.getvalue(), trace=trace, args=args, elapsed=elapsed)


def _events(trace, role):
    path = trace / f"{role}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _one(events, name):
    found = [event for event in events if event["event"] == name]
    assert len(found) == 1, f"expected one {name} event, got {events}"
    return found[0]


def _proc_alive(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def _assert_dead(pid, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _proc_alive(pid):
            return
        time.sleep(0.02)
    raise AssertionError(f"process {pid} is still alive")


def _assert_children_dead(trace):
    for role in ("producer", "consumer"):
        events = _events(trace, role)
        if events:
            _assert_dead(_one(events, "start")["pid"])


def test_coordinator_success_gate_hold_concatenated_restores_and_tokens(tmp_path, monkeypatch):
    result = _run_fake(tmp_path, monkeypatch, {"consumer": {"concat_restores": True}})
    assert result.rc == 0, result.out
    assert "PD_PAIR_OK cached=4 restored_ranks=0,1,2,3 tp=4 p_tokens=[7] d_tokens=[8,9]" in result.out
    assert "PD_PAIR_WORK_DIR" in result.out and "PD_PAIR_PID role=producer" in result.out
    assert "PD_PAIR_PID role=consumer" in result.out
    work, pages = tmp_path / "work", tmp_path / "work" / "pages"
    assert work.is_dir() and pages.is_dir()
    assert (work.stat().st_mode & 0o077) == 0 and (pages.stat().st_mode & 0o077) == 0
    assert sorted(p.name for p in pages.iterdir()) == [f"handoff.r{r}.safetensors" for r in range(4)]
    for path in pages.iterdir():
        assert (path.stat().st_mode & 0o077) == 0

    p_events, d_events = _events(result.trace, "producer"), _events(result.trace, "consumer")
    p_start, d_start = _one(p_events, "start"), _one(d_events, "start")
    assert p_start["devices"] == "0,1,2,3" and d_start["devices"] == "4,5,6,7"
    assert Path(p_start["cwd"]) == work / "producer" and Path(d_start["cwd"]) == work / "consumer"
    assert p_start["pages_entries"] == 0 and d_start["pages_entries"] == 0
    assert p_start["pages_mode"] == 0o700
    p_ready, d_ready = _one(p_events, "ready"), _one(d_events, "ready")
    p_go, d_go = _one(p_events, "go"), _one(d_events, "go")
    assert p_go["t"] >= d_ready["t"] and d_go["t"] >= p_ready["t"]
    d_files = _one(d_events, "files_ready")
    d_restored, d_ok = _one(d_events, "restored"), _one(d_events, "ok")
    p_stop = _one(p_events, "stop")
    assert d_files["count"] == 4 and d_files["t"] <= d_restored["t"] <= d_ok["t"]
    assert p_stop["t"] >= d_ok["t"], "producer must stay alive until consumer success"
    _assert_children_dead(result.trace)


def test_coordinator_handles_consumer_fast_exit_race(tmp_path, monkeypatch):
    result = _run_fake(tmp_path, monkeypatch, {"consumer": {"fast_exit": True}})
    assert result.rc == 0, result.out
    assert "PD_PAIR_OK cached=4 restored_ranks=0,1,2,3" in result.out
    _assert_children_dead(result.trace)


@pytest.mark.parametrize(
    "scenario, extra, match",
    [
        ({"producer": {"fail_ready": True}}, [], "producer failed before ready"),
        ({"consumer": {"fail_ready": True}}, [], "consumer failed before ready"),
        ({"producer": {"fail_request": True}}, ["--run-timeout", "3"], "producer failed: role=producer error="),
        ({"consumer": {"fail_wait": True}}, ["--run-timeout", "3"], "consumer failed"),
        ({"consumer": {"fail_run": True}}, ["--run-timeout", "3"], "consumer failed"),
        ({"consumer": {"cached": 3}}, ["--run-timeout", "3"], "expected producer cached=0 and consumer cached=4"),
        ({"consumer": {"restore_ranks": [0, 1, 2]}}, ["--run-timeout", "3"], "verified restore per rank"),
        ({"consumer": {"restore_ranks": [0, 1, 2, 2]}}, ["--run-timeout", "3"], "verified restore per rank"),
        ({"consumer": {"restore_prefix_len": 3}}, ["--run-timeout", "3"], "prefix_len mismatch"),
        (
            {"producer": {"publish_ranks": 3}, "consumer": {"no_wait": True}},
            ["--run-timeout", "3"],
            "unexpected handoff directory contents",
        ),
        (
            {"producer": {"extra_file": "stale.bin"}},
            ["--run-timeout", "3"],
            "unexpected handoff directory contents",
        ),
        ({"producer": {"rank_mode": 0o644}}, ["--run-timeout", "3"], "owner-only"),
        (
            {"producer": {"exit_after_ok": 0}, "consumer": {"delay": 0.5}},
            ["--run-timeout", "3"],
            "producer exited with code 0 before the consumer completed",
        ),
        ({"producer": {"stop_exit": 3}}, [], "producer exited with code 3 after STOP"),
    ],
)
def test_coordinator_failures_abort_and_keep_files(tmp_path, monkeypatch, scenario, extra, match):
    result = _run_fake(tmp_path, monkeypatch, scenario, extra=extra)
    assert result.rc == 1, result.out
    assert "PD_PAIR_FAIL" in result.out and "PD_PAIR_OK" not in result.out
    assert match in result.out, result.out
    assert result.elapsed < 8.0
    work = tmp_path / "work"
    assert work.is_dir() and (work / "pages").is_dir()
    _assert_children_dead(result.trace)


def test_coordinator_ready_gate_detects_early_exit_fast(tmp_path, monkeypatch):
    scenario = {"producer": {"exit_after_ready": 0}, "consumer": {"delay_before_ready": 5}}
    result = _run_fake(tmp_path, monkeypatch, scenario, extra=["--ready-timeout", "10"])
    assert result.rc == 1 and "producer exited with code 0 before the run gate" in result.out
    assert result.elapsed < 2.0, f"early exit was not recognized immediately: {result.elapsed:.2f}s"
    _assert_children_dead(result.trace)


def test_coordinator_timeouts_are_bounded(tmp_path, monkeypatch):
    result = _run_fake(
        tmp_path,
        monkeypatch,
        {"producer": {"hang_before_ready": True}},
        extra=["--ready-timeout", "0.3", "--stop-timeout", "0.3"],
        work_name="work1",
    )
    assert result.rc == 1 and "timed out waiting for both engines to become ready" in result.out
    assert result.elapsed < 3.0
    _assert_children_dead(result.trace)

    result = _run_fake(
        tmp_path,
        monkeypatch,
        {"consumer": {"hang_run": True}},
        extra=["--run-timeout", "0.3", "--stop-timeout", "0.3"],
        work_name="work2",
    )
    assert result.rc == 1 and "timed out waiting for producer and consumer to complete" in result.out
    assert result.elapsed < 3.0
    _assert_children_dead(result.trace)


def test_coordinator_stop_timeout_forces_kill(tmp_path, monkeypatch):
    scenario = {"producer": {"ignore_stop": True}}
    result = _run_fake(tmp_path, monkeypatch, scenario, extra=["--stop-timeout", "0.3"])
    assert result.rc == 1 and ("did not exit within stop-timeout" in result.out or "forced producer" in result.out)
    assert result.elapsed < 3.0
    _assert_children_dead(result.trace)


def test_abort_reaps_same_group_worker_after_leader_exit(tmp_path, monkeypatch):
    scenario = {"producer": {"leave_worker": True}, "consumer": {"hang_before_ready": True}}
    result = _run_fake(tmp_path, monkeypatch, scenario, extra=["--stop-timeout", "0.3"])
    assert result.rc == 1 and "producer exited with code 7 before the run gate" in result.out
    _assert_children_dead(result.trace)
    _assert_dead(_one(_events(result.trace, "producer"), "worker")["pid"])


def test_coordinator_only_kills_own_children_and_survives_orphan_pipe(tmp_path, monkeypatch):
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    orphan_pid = None
    try:
        scenario = {"producer": {"spawn_orphan": True}, "consumer": {"fail_run": True}}
        result = _run_fake(tmp_path, monkeypatch, scenario, extra=["--run-timeout", "3", "--stop-timeout", "0.3"])
        assert result.rc == 1 and "consumer failed" in result.out
        assert result.elapsed < 3.0, f"coordinator blocked on an orphan-held pipe: {result.elapsed:.2f}s"
        assert bystander.poll() is None, "coordinator killed an unrelated process"
        p_events = _events(result.trace, "producer")
        orphan_pid = _one(p_events, "orphan")["pid"]
        _assert_children_dead(result.trace)
        assert _proc_alive(orphan_pid), "orphan grandchild should have escaped the child session"
        assert (tmp_path / "work" / "pages").is_dir()
    finally:
        if orphan_pid is not None:
            try:
                os.kill(orphan_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                _assert_dead(orphan_pid)
            except AssertionError:
                pass
        bystander.kill()
        bystander.wait(timeout=5)


def test_coordinator_sigterm_cleans_children(tmp_path, monkeypatch):
    script, trace = _install_fake_role(tmp_path)
    model = _model(tmp_path)
    work = tmp_path / "work"
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(Path.cwd())!r})\n"
        "from tools import probe_pd_pair_910a as pair\n"
        "pair._role_command = lambda args, role, pages: [sys.executable, os.environ['FAKE_SCRIPT'], role, os.environ['FAKE_TRACE'], str(pages)]\n"
        "sys.exit(pair.main(['--model', os.environ['MODEL_DIR'], '--real', '--prompt-ids', '10', '20', '30', '40', '50',"
        " '--max-tokens', '2', '--kv-cache-mib', '256', '--max-num-batched-tokens', '8',"
        " '--work-dir', os.environ['WORK_DIR'], '--run-timeout', '10', '--stop-timeout', '0.5']))\n"
    )
    env = dict(os.environ, FAKE_SCRIPT=str(script), FAKE_TRACE=str(trace), MODEL_DIR=str(model), WORK_DIR=str(work))
    env["FAKE_PAIR_SCENARIO"] = json.dumps({"consumer": {"hang_run": True}})
    env["FAKE_PAIR_PROMPT"] = json.dumps(PROMPT)
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    proc = subprocess.Popen(
        [sys.executable, str(wrapper)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (
                _events(trace, "producer")
                and any(e["event"] == "go" for e in _events(trace, "producer"))
                and any(e["event"] == "go" for e in _events(trace, "consumer"))
            ):
                break
            time.sleep(0.02)
        else:
            pytest.fail("fake roles did not reach GO before SIGTERM")
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode != 0, out
    assert "PD_PAIR_FAIL" in out and "received signal" in out, out
    _assert_children_dead(trace)
    assert work.is_dir() and (work / "pages").is_dir()


def test_coordinator_imports_neither_vllm_nor_torch():
    code = (
        "import sys; import tools.probe_pd_pair_910a as pair; "
        "bad = [name for name in ('vllm', 'torch', 'torch_npu') if name in sys.modules]; "
        "assert not bad, bad; print('NO_ACCEL_IMPORT')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=str(Path.cwd()), capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "NO_ACCEL_IMPORT" in result.stdout
