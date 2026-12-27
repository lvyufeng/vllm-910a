# SPDX-License-Identifier: Apache-2.0
"""One bounded, loopback-only trial of the upstream TP8 OpenAI server on an allocated 910A host."""

import argparse
import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

if __package__:
    from . import bench_completions_910a as bench
else:
    import bench_completions_910a as bench

HOST = "127.0.0.1"
PROMPT = [760, 6511, 314, 9338, 369]
DEVICES = "0,1,2,3,4,5,6,7"
DRAIN_SECONDS = 40


class LabRoutes:
    """The upstream API key covers /v1, but not every other inference route."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if kind == "http" and (scope["method"], scope["path"]) not in (
            ("GET", "/v1/models"),
            ("POST", "/v1/completions"),
        ):
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await self.app(scope, receive, send)


def _server_options(model, port, mtp):
    options = [
        "--model",
        str(model),
        "--served-model-name",
        bench.MODEL,
        "--host",
        HOST,
        "--port",
        str(port),
        "--tensor-parallel-size",
        "8",
        "--dtype",
        "float16",
        "--enforce-eager",
        "--trust-remote-code",
        "--load-format",
        "safetensors",
        "--max-model-len",
        "128",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "8",
        "--gpu-memory-utilization",
        "0.5",
        "--kv-cache-memory-bytes",
        str(256 << 20),
        "--no-enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--generation-config",
        "vllm",
        "--shutdown-timeout",
        str(DRAIN_SECONDS),
        "--disable-fastapi-docs",
        "--middleware",
        "probe_service_910a.LabRoutes",
    ]
    if mtp:
        spec = dict(method="mtp", num_speculative_tokens=1, enforce_eager=True)
        options += ["--speculative-config", json.dumps(spec), "--per-request-spec-decode-metrics", "summary"]
    return options


def _worker(args):
    # Inherit the parent's bound endpoint rather than releasing and rebinding
    # a guessed port. Never let a model worker inherit this listener or key.
    secret = os.environ.pop("QWEN4_LAB_API_KEY")
    with socket.socket(fileno=args.worker_fd) as sock:
        sock.set_inheritable(False)
        host, port = sock.getsockname()
        if (
            sock.family != socket.AF_INET
            or sock.type != socket.SOCK_STREAM
            or host != HOST
            or port < 20000
            or sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            or len(secret) < 32
        ):
            raise ValueError("Not a private, reserved loopback socket")

        def parent_gone():
            # Also request shutdown if the coordinator disappears without cleanup.
            if os.read(0, 1) == b"":
                os.kill(os.getpid(), signal.SIGTERM)

        threading.Thread(target=parent_gone, daemon=True).start()
        from check_environment import check

        check()
        import uvloop
        from vllm.entrypoints.common.cli_args import (
            make_arg_parser,
            validate_parsed_serve_args,
            validate_api_server_args,
        )
        from vllm.entrypoints.common.startup import cli_env_setup
        from vllm.entrypoints.launchers.api_server.entry import run_server_worker
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        cli_env_setup()
        parser = make_arg_parser(FlexibleArgumentParser())
        opts = parser.parse_args(_server_options(args.model, port, args.mtp))
        validate_parsed_serve_args(opts)
        validate_api_server_args(opts)
        if (
            opts.host != HOST
            or opts.port != port
            or opts.uds
            or opts.model != str(args.model)
            or opts.served_model_name != [bench.MODEL]
            or opts.enable_prefix_caching is not False
            or opts.middleware != ["probe_service_910a.LabRoutes"]
            or opts.tensor_parallel_size != 8
            or not opts.enforce_eager
            or opts.kv_cache_memory_bytes != 256 << 20
            or opts.shutdown_timeout != DRAIN_SECONDS
        ):
            raise ValueError("Unexpected upstream server configuration")
        opts.api_key = [secret]
        uvloop.run(run_server_worker(f"http://{HOST}:{port}", sock, opts))


def _identity(port, model, key):
    conn = http.client.HTTPConnection(HOST, port, timeout=15)
    try:
        conn.request("GET", "/v1/models", headers={"Authorization": f"Bearer {key}"})
        with conn.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                raise ValueError(f"Unexpected model listing status {response.status}")
            raw = response.read(65537)
            if len(raw) > 65536 or response.length not in (0, None):
                raise ValueError("Invalid model listing length")
            listing = json.loads(raw)
    finally:
        conn.close()
    data = listing.get("data") if isinstance(listing, dict) else None
    if (
        not isinstance(data, list)
        or len(data) != 1
        or not isinstance(data[0], dict)
        or listing.get("object") != "list"
        or data[0].get("id") != bench.MODEL
        or data[0].get("root") != str(model)
        or data[0].get("max_model_len") != 128
    ):
        raise ValueError("Wrong model, checkpoint or context limit on reserved socket")


def _verify_sample(row, mtp):
    if row["usage"].get("prompt_tokens_details") != {"cached_tokens": 0}:
        raise ValueError("Missing uncached prompt evidence")
    spec = row.get("speculative_decoding")
    if not mtp:
        if spec is not None:
            raise ValueError("Unexpected speculation in AR control")
        return
    if not isinstance(spec, dict):
        raise ValueError("Missing k=1 metrics")
    fields = (
        "num_spec_tokens",
        "num_spec_steps",
        "num_draft_tokens",
        "num_verified_draft_tokens",
        "num_accepted_draft_tokens",
    )
    k, steps, drafts, verified, accepted = (spec.get(field) for field in fields)
    hist = spec.get("acceptance_histogram")
    if (
        any(type(spec.get(field)) is not int for field in fields)
        or k != 1
        or not 0 < verified == drafts == steps <= len(row["tokens"]) - 1
        or not 0 <= accepted <= verified
        or not isinstance(hist, list)
        or any(type(n) is not int for n in hist)
        or hist != [verified - accepted, accepted]
    ):
        raise ValueError("Inconsistent k=1 acceptance metrics")


def _status(child):
    # Keep the leader waitable until all signals have been sent. This prevents
    # accidentally targeting a reused process group after initialization fails.
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)


def _stop(child, grace):
    # Request normal engine shutdown from the API process, not its workers.
    if _status(child) is None:
        os.kill(child.pid, signal.SIGTERM)
    end = time.monotonic() + grace
    pause = threading.Event()
    while _status(child) is None and time.monotonic() < end:
        pause.wait(0.05)
    forced = _status(child) is None
    try:
        # Kill any remaining members of this session's original group before
        # reaping the leader, including workers that closed their log handles.
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.stdin.close()
    code = child.wait(timeout=5)
    if forced or code:
        raise RuntimeError(f"Lab server exit code {code}, forced={forced}")


def _check_shutdown(path):
    # With v0.35's default timeout=0 a successful HTTP process exit can
    # conceal an immediate force-kill of EngineCore and every TP worker.
    markers = (
        f"API server: stopping engine client mode=drain timeout={DRAIN_SECONDS}s",
        "Executor: all workers exited gracefully",
        "API server: engine client stopped",
    )
    seen = [0] * len(markers)
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if any(
                term in line
                for term in ("force killing", "sending SIGKILL", "leaked semaphore", "leaked shared_memory")
            ):
                raise RuntimeError("Lab shutdown forced process cleanup or leaked resources")
            for i, marker in enumerate(markers):
                if marker in line:
                    seen[i] += 1
    if seen != [1, 1, 1]:
        raise RuntimeError(f"Missing or ambiguous TP8 shutdown evidence: {seen}")


def _command(model, fd, mtp):
    return [
        sys.executable,
        "-sP",
        "-m",
        "probe_service_910a",
        "--model",
        str(model),
        "--worker-fd",
        str(fd),
        "--real",
        *(["--mtp"] if mtp else []),
    ]


def _trial(model, work, mtp, *, deadline=1150, grace=60, command=_command):
    """Only the coordinator owns the socket for the entire trial, including cleanup."""
    if not work.is_absolute() or not work.parent.is_dir():
        raise ValueError("Specify a new absolute work directory under an existing parent")
    work.mkdir(mode=0o700)
    key = secrets.token_urlsafe(32)
    env = dict(
        os.environ,
        QWEN4_LAB_API_KEY=key,
        VLLM_SERVER_DEV_MODE="0",
        VLLM_NO_USAGE_STATS="1",
        VLLM_HOST_IP=HOST,
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="25",
        VLLM_LOGGING_LEVEL="INFO",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_DEBUG_LOG_API_SERVER_RESPONSE="0",
    )
    for name in ("VLLM_API_KEY", "VLLM_PORT", "VLLM_USE_RUST_FRONTEND"):
        env.pop(name, None)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock, (work / "server.log").open("xb") as log:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        if port < 20000:
            raise ValueError("OS did not select a dedicated high port")
        child = None
        pending = None
        spawning = True
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}

        def interrupt(signum, _frame):
            nonlocal pending
            if spawning:
                pending = signum
                return
            raise TimeoutError(f"Lab interrupted by signal {signum}")

        start = time.monotonic()
        try:
            for sig in handlers:
                signal.signal(sig, interrupt)
            signal.setitimer(signal.ITIMER_REAL, deadline)
            child = subprocess.Popen(
                command(model, sock.fileno(), mtp),
                pass_fds=(sock.fileno(),),
                start_new_session=True,
                env=env,
                cwd=work,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            spawning = False
            if pending is not None:
                interrupt(pending, None)
            print(f"LAB_PID pid={child.pid} port={port}", flush=True)
            pause = threading.Event()
            while not sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN):
                if _status(child) is not None:
                    raise RuntimeError("Lab server exited before listening")
                pause.wait(0.1)
            _identity(port, model, key)
            ready = time.monotonic() - start
            print(f"LAB_READY seconds={ready:.3f}", flush=True)
            measurements = {}
            for stream in (False, True):
                if _status(child) is not None:
                    raise RuntimeError("Lab server exited before measurement")
                body = bench.request_body(PROMPT, 32, stream)
                report = bench.benchmark(port, body, 2, 3, 600, api_key=key)
                for sample in report["warmup"] + report["runs"]:
                    _verify_sample(sample, mtp)
                label = "stream" if stream else "nonstream"
                measurements[label] = report
                print("LAB_SAMPLE", label, json.dumps(report["summary"], allow_nan=False), flush=True)
            if _status(child) is not None:
                raise RuntimeError("Unexpected early lab shutdown")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig in handlers:
                signal.signal(sig, signal.SIG_IGN)
            try:
                if child is not None:
                    _stop(child, grace)
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
    _check_shutdown(work / "server.log")
    sequences = [tuple(row["tokens"]) for r in measurements.values() for row in r["runs"]]
    result = dict(mtp=mtp, port=port, ready_s=ready, variants=len(set(sequences)), measurements=measurements)
    text = json.dumps(result, indent=2, allow_nan=False)
    with (work / "report.json").open("x") as out:
        out.write(text + "\n")
    print(f"LAB_STOPPED variants={result['variants']}", flush=True)
    return 1 if result["variants"] > 1 else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--real", action="store_true", required=True, help="Load a trusted local text checkpoint")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--mtp", action="store_true", help="Enable greedy k=1 verification and require acceptance metrics"
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--work-dir", type=Path, help="New absolute private results directory")
    target.add_argument("--worker-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != DEVICES or os.environ.get("VLLM_ASCEND_910A") != "1":
        parser.error("Use the private runtime on eight allocated cards 0..7")
    args.model = args.model.resolve(strict=True)
    config = json.loads((args.model / "config.json").read_text())
    if (
        config.get("architectures") != ["Qwen4ExpForCausalLM"]
        or not (args.model / "model.safetensors.index.json").is_file()
    ):
        parser.error("Expected a local Qwen4Exp text checkpoint and safetensors index")
    if args.worker_fd is not None:
        if args.worker_fd < 3 or "QWEN4_LAB_API_KEY" not in os.environ:
            parser.error("Missing inherited worker endpoint")
        _worker(args)
        return 0
    os.umask(0o077)
    try:
        return _trial(args.model, args.work_dir, args.mtp)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
