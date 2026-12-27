#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Co-resident single-shot P/D handoff diagnostic for one 8-card 910A host.

The coordinator spawns two independent probe.py-style vLLM engines in separate
process groups on disjoint four-card sets (defaults 0,1,2,3 / 4,5,6,7).  It
never imports vLLM/torch or touches a device.  Both engines must report ready
before the gate opens; P prefills N-1 tokens (max_tokens=1) through
pd_connector_910a, publishes four private rank files and holds; D waits for
the complete exact handoff, restores all four ranks before its first forward,
verifies the N-1 hit and prints its token ids.  P is stopped only after D
succeeds or on abort.

--work-dir must be a new absolute path (default: fresh /dev/shm temp dir); the
probe creates it and pages/ as 0700, never deletes them and prints the path.
All waits are finite; SIGTERM/INT run bounded cleanup of only our child process
groups, and orphan-held pipes cannot block close/wait.  Role processes
(--role, internal) require exactly four inherited visible cards.
"""

import argparse
import json
import math
import os
import queue
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

if __package__:
    from .probe import check_output, check_pd_hit
else:
    from probe import check_output, check_pd_hit

_READY, _OK, _FAIL = "PD_PAIR_READY ", "PD_OK ", "PD_PAIR_FAIL "
_RESTORE_RE = re.compile(
    r"PdHandoffConnector910A: verified restore request=(\S+) rank=(\d+) prefix_len=(\d+) "
    r"components=(\d+) bytes=(\d+)"
)
_HANDOFF_FORMAT, _METADATA_KEY, _RANK_FILE = "qwen4-pd-910a-v1", "qwen4_pd_handoff", "handoff.r{}.safetensors"
_TMP_PARENT = Path("/dev/shm") if Path("/dev/shm").is_dir() else None


class _PairError(RuntimeError):
    pass


class _Terminated(BaseException):
    pass


@contextmanager
def _private_umask():
    old = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(old)


def _visible():
    devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    return [] if devices is None else [p.strip() for p in devices.split(",")]


def _require_private(path, label, *, directory=False):
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise _PairError(f"cannot stat {label} {path}: {exc}") from exc
    is_dir = stat.S_ISDIR(info.st_mode)
    if stat.S_ISLNK(info.st_mode) or not (is_dir or stat.S_ISREG(info.st_mode)) or (directory and not is_dir):
        raise _PairError(f"{label} {path} must be a real {'directory' if directory else 'file/directory'}")
    if stat.S_IMODE(info.st_mode) & 0o077 or (hasattr(os, "geteuid") and info.st_uid != os.geteuid()):
        raise _PairError(f"{label} {path} must be owner-only and owned by the current user")


# ---------------------------------------------------------------------------
# role process: gated engine construction and one request
# ---------------------------------------------------------------------------
def _connector_module():
    if __package__:
        from . import pd_connector_910a as module
    else:
        import pd_connector_910a as module
    return module


def _engine_kwargs(args, role, connector):
    """Mirror the PD construction parameters of tools/probe.py."""
    return {
        "model": str(args.model),
        "tensor_parallel_size": args.tp_size,
        "enforce_eager": True,
        "dtype": "float16",
        "trust_remote_code": True,
        "load_format": "safetensors",
        "max_model_len": 128,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": 1,
        "gpu_memory_utilization": 0.8,
        "kv_cache_memory_bytes": args.kv_cache_mib << 20,
        "enable_prefix_caching": False,
        "speculative_config": None,
        "disable_log_stats": False,
        "kv_transfer_config": connector.make_kv_transfer_config(str(args.pd_dir), producer=role == "producer"),
    }


def _engine_factory(args, role, connector=None):
    visible = _visible()
    if len(visible) != args.tp_size or any(not p.isdigit() for p in visible) or len(set(visible)) != args.tp_size:
        raise RuntimeError(
            f"role requires exactly {args.tp_size} unique numeric ASCEND_RT_VISIBLE_DEVICES, got {visible}"
        )
    from check_environment import check

    check()
    import vllm

    connector = _connector_module() if connector is None else connector
    return vllm.LLM(**_engine_kwargs(args, role, connector)), vllm, connector


def _run_role(args, *, engine_factory=None, connector=None, stdin=None, stdout=None):
    inp, out = sys.stdin if stdin is None else stdin, sys.stdout if stdout is None else stdout
    role, producer = args.role, args.role == "producer"
    prompt = list(args.prompt_ids)
    prefix = prompt[:-1]
    expected_cached = 0 if producer else len(prefix)

    def emit(text):
        print(text, file=out, flush=True)

    try:
        with _private_umask():
            engine, vllm, connector = (_engine_factory if engine_factory is None else engine_factory)(
                args, role, connector
            )
            emit(f"LLM_CREATED weights=safetensors role={role} tp={args.tp_size}")
            emit(f"{_READY}role={role}")
            if inp.readline().strip() != "GO":
                raise _PairError("expected GO gate from the coordinator")
            if not producer:
                connector.wait_for_handoff(str(args.pd_dir), prefix, args.tp_size, timeout_s=args.handoff_timeout)
            params = vllm.SamplingParams(
                max_tokens=1 if producer else args.max_tokens,
                temperature=0,
                ignore_eos=True,
                logprobs=args.logprobs,
            )
            result = engine.generate([{"prompt_token_ids": prefix if producer else prompt}], params, use_tqdm=False)
            tokens = check_output(result[0].outputs[0], 1 if producer else args.max_tokens, args.logprobs)
            check_pd_hit(result[0], expected_cached)
            if producer:
                connector.wait_for_handoff(str(args.pd_dir), prefix, args.tp_size, timeout_s=args.handoff_timeout)
            emit(
                f"{_OK}role={role} cached={expected_cached} tp={args.tp_size} tokens={json.dumps(list(tokens), separators=(',', ':'))}"
            )
            if producer:
                while True:  # hold until coordinator STOP or EOF (abort)
                    line = inp.readline()
                    if line == "" or line.strip() == "STOP":
                        break
            return 0
    except BaseException as exc:
        print(f"{_FAIL}role={role} error={json.dumps(str(exc))}", file=out, flush=True)
        traceback.print_exc(file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# directories and child processes
# ---------------------------------------------------------------------------
def _make_work_dir(requested):
    if requested is not None:
        work = Path(requested)
        if not work.is_absolute():
            raise _PairError("--work-dir must be absolute")
        if os.path.lexists(work):
            raise _PairError(f"work directory already exists: {work}")
        try:
            os.makedirs(work, mode=0o700, exist_ok=False)
        except OSError as exc:
            raise _PairError(f"cannot create exclusive work directory {work}: {exc}") from exc
    else:
        work = Path(tempfile.mkdtemp(prefix="qwen4-pd-pair.", dir=str(_TMP_PARENT) if _TMP_PARENT else None))
    _require_private(work, "work directory", directory=True)
    pages = work / "pages"
    try:
        os.mkdir(pages, 0o700)
    except OSError as exc:
        raise _PairError(f"cannot create handoff directory {pages}: {exc}") from exc
    _require_private(pages, "handoff directory", directory=True)
    if os.listdir(pages):
        raise _PairError(f"handoff directory must be empty: {pages}")
    return work, pages


def _role_command(args, role, pages_dir):
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--role",
        role,
        "--model",
        str(args.model.resolve()),
        "--real",
        "--tp-size",
        str(args.tp_size),
        "--prompt-ids",
        *[str(t) for t in args.prompt_ids],
        "--max-tokens",
        str(args.max_tokens),
        "--kv-cache-mib",
        str(args.kv_cache_mib),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--pd-dir",
        str(pages_dir),
        "--handoff-timeout",
        str(args.handoff_timeout),
    ]
    return argv + (["--logprobs", str(args.logprobs)] if args.logprobs is not None else [])


@dataclass
class _Child:
    role: str
    proc: subprocess.Popen
    lines: list = field(default_factory=list)
    ready: bool = False
    ok: dict | None = None
    fail: str | None = None
    eof: bool = False
    pipe_closed: threading.Event = field(default_factory=threading.Event)

    def status(self):
        # Keep the session leader waitable until cleanup. Its PID cannot be
        # reused while we might need to signal workers that outlive it.
        info = os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if info is None:
            return None
        return info.si_status if info.si_code == os.CLD_EXITED else -info.si_status


def _pump(child, events):
    try:
        for raw in child.proc.stdout:
            events.put((child.role, raw.rstrip("\n")))
    finally:
        events.put((child.role, None))
        child.pipe_closed.set()
        try:
            child.proc.stdout.close()  # pump thread owns stdout; close only after EOF
        except (OSError, AttributeError):
            pass


def _handle_line(child, line, out):
    if "verified restore" in line:
        child.lines.append(line)
    print(f"[{child.role}] {line}", file=out, flush=True)
    if line.startswith(_READY):
        if line != f"{_READY}role={child.role}" or child.ready:
            raise _PairError(f"unexpected readiness marker for {child.role}: {line}")
        child.ready = True
    elif line.startswith(_OK):
        if not child.ready or child.ok is not None:
            raise _PairError(f"unexpected completion marker for {child.role}: {line}")
        child.ok = dict(p.split("=", 1) for p in line[len(_OK) :].split() if "=" in p)
    elif line.startswith(_FAIL):
        child.fail = line[len(_FAIL) :].strip()


def _drain(events, children, out, timeout=0.0):
    """Process queued lines; wait up to timeout for the first one, then drain."""
    changed = False
    while True:
        try:
            role, line = events.get(timeout=timeout if not changed else 0.0)
        except queue.Empty:
            return changed
        changed = True
        if line is None:
            children[role].eof = True
        else:
            _handle_line(children[role], line, out)


def _drain_grace(events, children, out, grace=0.2):
    deadline = time.monotonic() + max(0.0, grace)
    while time.monotonic() < deadline:
        _drain(events, children, out)
        if all(child.eof for child in children.values()):
            return
        time.sleep(0.01)


def _terminate_children(children, timeout, *, abort):
    def send(child, sig):
        try:
            os.killpg(child.proc.pid, sig)
        except ProcessLookupError:
            pass

    stubborn = []
    if abort:
        for child in children.values():
            send(child, signal.SIGTERM)
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            stubborn = [c for c in children.values() if c.status() is None or not c.pipe_closed.is_set()]
            if not stubborn or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        # A worker can survive its leader and also close the log pipe. Only
        # signal the groups we created, *before* reaping either leader.
        for child in children.values():
            send(child, signal.SIGKILL)
    for child in children.values():
        try:
            child.proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            raise _PairError(f"could not reap {child.role} process") from None
    return "forced " + ",".join(child.role for child in stubborn) if stubborn else ""


def _await_ready(args, children, events, out):
    deadline = time.monotonic() + args.ready_timeout
    while True:
        _drain(events, children, out)
        for child in children.values():
            if child.fail:
                return f"{child.role} failed before ready: {child.fail}"
            if (code := child.status()) is not None:  # even after a ready marker
                _drain_grace(events, children, out)
                detail = f": {child.fail}" if child.fail else ""
                return f"{child.role} exited with code {code} before the run gate{detail}"
        if all(child.ready for child in children.values()):
            return ""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timed out waiting for both engines to become ready"
        _drain(events, children, out, min(0.05, remaining))


def _send_go(children):
    for role in ("producer", "consumer"):
        child = children[role]
        if (code := child.status()) is not None:
            return f"{role} exited with code {code} before GO"
        try:
            child.proc.stdin.write("GO\n")
            child.proc.stdin.flush()
        except OSError as exc:
            return f"cannot release the {role} gate: {exc}"
    return ""


def _await_run(args, children, events, out):
    producer, consumer = children["producer"], children["consumer"]
    deadline = time.monotonic() + args.run_timeout
    while True:
        _drain(events, children, out)
        if producer.fail:
            return f"producer failed: {producer.fail}"
        if consumer.fail:
            return f"consumer failed: {consumer.fail}"
        p_rc, d_rc = producer.status(), consumer.status()
        if p_rc is not None:
            _drain_grace(events, children, out)
            return f"producer exited with code {p_rc} before the consumer completed"
        if d_rc is not None and d_rc != 0:
            _drain_grace(events, children, out)
            return f"consumer exited with code {d_rc} before completing the handoff"
        # D may exit before its already-written PD_OK line is dequeued: wait
        # until EOF (all preceding lines processed) before reporting it missing.
        if d_rc == 0 and consumer.eof and consumer.ok is None:
            return "consumer exited with code 0 without a PD_OK marker"
        if producer.ok is not None and consumer.ok is not None and consumer.eof and d_rc == 0:
            return ""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timed out waiting for producer and consumer to complete"
        _drain(events, children, out, min(0.05, remaining))


def _stop_producer(args, producer, children, events, out):
    if (code := producer.status()) is not None:
        return f"producer exited with code {code} before stop"
    try:
        producer.proc.stdin.write("STOP\n")
        producer.proc.stdin.flush()
    except OSError as exc:
        return f"cannot send STOP to the producer: {exc}"
    deadline = time.monotonic() + args.stop_timeout
    while (code := producer.status()) is None or not producer.eof:
        _drain(events, children, out)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _drain_grace(events, children, out)
            return "producer did not exit within stop-timeout after STOP"
        _drain(events, children, out, min(0.05, remaining))
    _drain_grace(events, children, out)
    return "" if code == 0 and not producer.fail else f"producer exited with code {code} after STOP"


# ---------------------------------------------------------------------------
# evidence: parent reads safetensors headers directly (no vLLM/torch)
# ---------------------------------------------------------------------------
def check_restore_lines(lines, tp_size, prefix_len):
    """Collect every verified-restore message, including several on one line."""
    matches = []
    identities = set()
    for line in lines:
        for match in _RESTORE_RE.finditer(line):
            request, rank, length, components, size = match.groups()
            matches.append((int(rank), int(length)))
            identities.add((request, int(components), int(size)))
    ranks = sorted(rank for rank, _ in matches)
    if ranks != list(range(tp_size)):
        raise _PairError(f"expected one verified restore per rank 0..{tp_size - 1}, got {matches}")
    if any(length != prefix_len for _, length in matches):
        raise _PairError(f"restored prefix_len mismatch: {matches}, expected {prefix_len}")
    if len(identities) != 1 or any(count <= 0 or size <= 0 for _, count, size in identities):
        raise _PairError("restore records disagree on request or nonempty TP4 payload layout")
    return ranks


def _handoff_descriptor(pages_dir, tp_size, prefix):
    expected = sorted(_RANK_FILE.format(rank) for rank in range(tp_size))
    names = sorted(os.listdir(pages_dir))
    if names != expected:
        raise _PairError(f"unexpected handoff directory contents: {names}, expected {expected}")
    common = None
    for rank in range(tp_size):
        path = pages_dir / _RANK_FILE.format(rank)
        try:
            if os.path.islink(path) or not path.is_file():
                raise OSError("not a regular file")
            with open(path, "rb") as handle:
                size = int.from_bytes(handle.read(8), "little")
                if not 0 < size <= 1 << 20:
                    raise ValueError(f"bad header length {size}")
                header = json.loads(handle.read(size))
            descriptor = json.loads(header["__metadata__"][_METADATA_KEY])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise _PairError(f"unreadable handoff rank {rank} ({path.name}): {exc}") from exc
        if not isinstance(descriptor, dict) or descriptor.get("format") != _HANDOFF_FORMAT:
            raise _PairError(f"rank {rank} has unexpected handoff format")
        if descriptor.get("tp_rank") != rank or descriptor.get("tp_size") != tp_size:
            raise _PairError(f"rank {rank} descriptor has wrong tp_rank/tp_size")
        identity = {
            k: descriptor.get(k)
            for k in (
                "format",
                "prefix_len",
                "prefix_tokens",
                "config_sig",
                "tp_size",
                "num_blocks",
                "group_block_counts",
                "request_id",
            )
        }
        if not isinstance(identity["request_id"], str) or not identity["request_id"]:
            raise _PairError(f"missing producer request id on rank {rank}")
        if common is None:
            common = identity
        elif identity != common:
            raise _PairError(f"rank {rank} descriptor disagrees with rank 0")
    assert common is not None
    if common["prefix_len"] != len(prefix) or common["prefix_tokens"] != prefix:
        raise _PairError("handoff descriptor does not match the producer prefix")
    counts = common["group_block_counts"]
    if not isinstance(counts, list) or not counts or any(type(c) is not int or c < 1 for c in counts):
        raise _PairError(f"invalid handoff group_block_counts: {counts!r}")
    return common


def check_pair_evidence(*, args, pages_dir, p_ok, d_ok, d_lines):
    if p_ok is None or d_ok is None:
        raise _PairError("missing producer or consumer PD_OK marker")
    prefix_len = len(args.prompt_ids) - 1
    try:
        p_cached, p_tp, p_tokens = int(p_ok["cached"]), int(p_ok["tp"]), json.loads(p_ok["tokens"])
        d_cached, d_tp, d_tokens = int(d_ok["cached"]), int(d_ok["tp"]), json.loads(d_ok["tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _PairError(f"malformed PD_OK marker: {exc}") from exc
    if p_ok.get("role") != "producer" or d_ok.get("role") != "consumer":
        raise _PairError(f"unexpected PD_OK roles: producer={p_ok}, consumer={d_ok}")
    if p_cached != 0 or d_cached != prefix_len:
        raise _PairError(f"expected producer cached=0 and consumer cached={prefix_len}, got {p_ok} / {d_ok}")
    if p_tp != args.tp_size or d_tp != args.tp_size:
        raise _PairError(f"unexpected TP size in PD_OK markers: {p_ok} / {d_ok}")
    if not (isinstance(p_tokens, list) and len(p_tokens) == 1 and all(type(t) is int for t in p_tokens)):
        raise _PairError(f"producer tokens must be one integer token id, got {p_tokens!r}")
    if not (
        isinstance(d_tokens, list) and len(d_tokens) == args.max_tokens and all(type(t) is int for t in d_tokens)
    ):
        raise _PairError(f"consumer tokens must be {args.max_tokens} integer token ids, got {d_tokens!r}")
    ranks = check_restore_lines(d_lines, args.tp_size, prefix_len)
    _require_private(pages_dir, "handoff directory", directory=True)
    _handoff_descriptor(pages_dir, args.tp_size, list(args.prompt_ids[:-1]))
    for rank in range(args.tp_size):
        _require_private(pages_dir / _RANK_FILE.format(rank), _RANK_FILE.format(rank))
    return {"ranks": ranks, "p_tokens": p_tokens, "d_tokens": d_tokens}


# ---------------------------------------------------------------------------
# coordinator
# ---------------------------------------------------------------------------
def _run_pair(args, *, role_command=None, out=None):
    out = sys.stdout if out is None else out
    role_command = _role_command if role_command is None else role_command
    work_dir, children, events = None, {}, queue.Queue()
    failure, success_line = "", ""
    main_thread = threading.current_thread() is threading.main_thread()
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)} if main_thread else {}
    spawning, pending = False, None

    def emit(text):
        print(text, file=out, flush=True)

    def on_stop(signum, _frame):
        nonlocal pending
        if spawning:
            pending = signum
            return
        raise _Terminated(f"received signal {signum}")

    for sig in handlers:
        signal.signal(sig, on_stop)
    try:
        with _private_umask():
            work_dir, pages_dir = _make_work_dir(args.work_dir)
            emit(f"PD_PAIR_WORK_DIR {work_dir}")
            emit(
                f"PD_PAIR_PLAN tp={args.tp_size} prompt_len={len(args.prompt_ids)} prefix_len={len(args.prompt_ids) - 1} max_tokens={args.max_tokens} p_devices={','.join(map(str, args.p_devices_tuple))} d_devices={','.join(map(str, args.d_devices_tuple))}"
            )
            for role, devices in (("producer", args.p_devices_tuple), ("consumer", args.d_devices_tuple)):
                argv = role_command(args, role, pages_dir)
                env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, devices)))
                role_dir = work_dir / role
                role_dir.mkdir(mode=0o700)
                # Defer cancellation until Popen is registered. Do not run
                # Python in a forked preexec_fn or mask signals in workers.
                spawning = True
                try:
                    try:
                        proc = subprocess.Popen(
                            argv,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            bufsize=1,
                            env=env,
                            cwd=role_dir,
                            start_new_session=True,
                        )
                    except OSError as exc:
                        raise _PairError(f"cannot start {role} process: {exc}") from exc
                    children[role] = _Child(role=role, proc=proc)
                finally:
                    spawning = False
                if pending is not None:
                    raise _Terminated(f"received signal {pending}")
                emit(f"PD_PAIR_PID role={role} pid={proc.pid} devices={','.join(map(str, devices))}")
            for child in children.values():
                threading.Thread(target=_pump, args=(child, events), daemon=True).start()
            producer, consumer = children["producer"], children["consumer"]
            failure = (
                _await_ready(args, children, events, out)
                or _send_go(children)
                or _await_run(args, children, events, out)
            )
            if not failure:
                try:
                    evidence = check_pair_evidence(
                        args=args, pages_dir=pages_dir, p_ok=producer.ok, d_ok=consumer.ok, d_lines=consumer.lines
                    )
                except _PairError as exc:
                    failure = str(exc)
                else:
                    if producer.status() is not None:
                        failure = "producer exited before the coordinator stop"
                    else:
                        failure = _stop_producer(args, producer, children, events, out)
                    if not failure:
                        _require_private(work_dir, "work directory", directory=True)
                        p_json = json.dumps(evidence["p_tokens"], separators=(",", ":"))
                        d_json = json.dumps(evidence["d_tokens"], separators=(",", ":"))
                        success_line = (
                            f"PD_PAIR_OK cached={len(args.prompt_ids) - 1} restored_ranks={','.join(map(str, evidence['ranks']))} "
                            f"tp={args.tp_size} p_tokens={p_json} d_tokens={d_json} work_dir={work_dir}"
                        )
    except BaseException as exc:
        failure = failure or f"internal error: {type(exc).__name__}: {exc}"
        if not isinstance(exc, (KeyboardInterrupt, SystemExit, _Terminated)):
            traceback.print_exc(file=sys.stderr)
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            # An output pipe can break on abort. Signal owned children before
            # attempting any more writes to that pipe.
            cleanup = _terminate_children(children, getattr(args, "stop_timeout", 0.0), abort=bool(failure))
            if failure and children:
                _drain_grace(events, children, out, 0.1)
            for child in children.values():  # only close stdin; the pump thread owns stdout
                try:
                    if child.proc.stdin is not None:
                        child.proc.stdin.close()
                except OSError:
                    pass
            if failure and cleanup:
                failure = f"{failure}; cleanup {cleanup}"
        except BaseException as exc:
            extra = f"cleanup error: {type(exc).__name__}: {exc}"
            failure = f"{failure}; {extra}" if failure else extra
        finally:
            for sig, previous in handlers.items():
                signal.signal(sig, previous)
    if failure:
        emit(f"PD_PAIR_FAIL error={json.dumps(failure)} work_dir={work_dir}")
        return 1
    emit(success_line)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_devices(parser, flag, text, tp_size):
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != tp_size or any(not p.isdigit() for p in parts):
        parser.error(f"{flag} must list exactly {tp_size} comma-separated non-negative device ids")
    devices = tuple(int(p) for p in parts)
    if len(set(devices)) != tp_size:
        parser.error(f"{flag} device ids must be unique")
    return devices


def _validate_common(parser, args):
    if not (args.model / "config.json").is_file():
        parser.error("--model must be a local directory containing config.json")
    try:
        config = json.loads((args.model / "config.json").read_text())
    except (OSError, ValueError) as exc:
        parser.error(f"cannot read --model/config.json: {exc}")
    if config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        parser.error("expected Qwen4ExpForCausalLM; use prepare_qwen4_text_config.py")
    if not args.real:
        parser.error("pair diagnostics require --real (safetensors weights)")
    if args.tp_size != 4:
        parser.error("pair diagnostics require --tp-size 4")
    if args.kv_cache_mib is None or args.kv_cache_mib <= 0:
        parser.error("--kv-cache-mib must be positive and identical on both engines")
    prompt_len = len(args.prompt_ids)
    if any(t < 0 for t in args.prompt_ids):
        parser.error("--prompt-ids must be non-negative")
    if not 2 <= prompt_len <= args.max_num_batched_tokens:
        parser.error("--prompt-ids must have 2..max_num_batched_tokens tokens (one unchunked prompt)")
    if args.max_tokens < 1 or prompt_len + args.max_tokens > 128:
        parser.error("require --max-tokens >= 1 and prompt length + max-tokens <= 128")


def _validate_pair_args(parser, args):
    _validate_common(parser, args)
    if args.pd_dir is not None:
        parser.error("--pd-dir is internal and only valid with --role")
    args.p_devices_tuple = _parse_devices(parser, "--p-devices", args.p_devices, args.tp_size)
    args.d_devices_tuple = _parse_devices(parser, "--d-devices", args.d_devices, args.tp_size)
    assigned = set(args.p_devices_tuple) | set(args.d_devices_tuple)
    if len(assigned) != 2 * args.tp_size:
        parser.error("--p-devices and --d-devices must be disjoint")
    visible = _visible()
    if visible:
        if any(not p.isdigit() for p in visible):
            parser.error("ASCEND_RT_VISIBLE_DEVICES must be numeric for the pair probe")
        allowed = {int(p) for p in visible}
        if not assigned <= allowed:
            parser.error(
                f"assigned devices {sorted(assigned)} are not all visible in ASCEND_RT_VISIBLE_DEVICES={sorted(allowed)}"
            )
    if args.work_dir is not None:
        if not args.work_dir.is_absolute():
            parser.error("--work-dir must be an absolute path")
        if os.path.lexists(args.work_dir):
            parser.error("--work-dir must be a new path that does not exist")
    for name in ("ready_timeout", "handoff_timeout", "run_timeout", "stop_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")


def _validate_role_args(parser, args):
    _validate_common(parser, args)
    if args.pd_dir is None:
        parser.error("--role requires --pd-dir")
    if not args.pd_dir.is_absolute():
        parser.error("--pd-dir must be absolute")
    if not math.isfinite(args.handoff_timeout) or args.handoff_timeout <= 0:
        parser.error("--handoff-timeout must be finite and positive")
    visible = _visible()
    if len(visible) != args.tp_size or any(not p.isdigit() for p in visible) or len(set(visible)) != args.tp_size:
        parser.error(f"--role requires exactly {args.tp_size} unique numeric ASCEND_RT_VISIBLE_DEVICES")


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted Qwen4Exp text checkpoint directory")
    parser.add_argument("--real", action="store_true", help="Load checkpoint weights (required)")
    parser.add_argument("--tp-size", type=int, choices=(4, 8), default=4)
    parser.add_argument("--prompt-ids", nargs="+", type=int, default=[100, 200, 300])
    parser.add_argument("--max-tokens", type=int, default=2)
    parser.add_argument("--logprobs", type=int, choices=range(1, 21))
    parser.add_argument("--kv-cache-mib", type=int, help="Identical explicit KV budget for both engines")
    parser.add_argument("--max-num-batched-tokens", type=int, default=16)
    parser.add_argument("--p-devices", default="0,1,2,3", help="Four cards for the producer process")
    parser.add_argument("--d-devices", default="4,5,6,7", help="Four cards for the consumer process")
    parser.add_argument("--work-dir", type=Path, help="New absolute directory for this pair; must not exist")
    parser.add_argument("--ready-timeout", type=float, default=600.0)
    parser.add_argument("--handoff-timeout", type=float, default=480.0)
    parser.add_argument("--run-timeout", type=float, default=600.0)
    parser.add_argument("--stop-timeout", type=float, default=20.0)
    parser.add_argument("--role", choices=("producer", "consumer"), help=argparse.SUPPRESS)
    parser.add_argument("--pd-dir", type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.role is not None:
        _validate_role_args(parser, args)
        return _run_role(args)
    _validate_pair_args(parser, args)
    return _run_pair(args)


if __name__ == "__main__":
    sys.exit(main())
