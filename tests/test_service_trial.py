"""Use a process on an inherited socket, never an installed inference service."""

import asyncio
import json
import os
import signal
import sys
from pathlib import Path

import pytest

from tools import probe_service_910a as lab


SERVER = r"""
import json, os, signal, socket, sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
fd, model, mtp, fault = sys.argv[1:]
key = os.environ.pop('QWEN4_LAB_API_KEY')
assert 'VLLM_API_KEY' not in os.environ and 'VLLM_PORT' not in os.environ
assert os.environ['VLLM_HOST_IP']=='127.0.0.1' and os.environ['HF_HUB_OFFLINE']=='1'
sock = socket.socket(fileno=int(fd))
address = sock.getsockname()
assert address[0] == '127.0.0.1' and address[1] >= 20000 and not sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
assert os.getpgrp() == os.getpid()
Path('pid').write_text(str(os.getpid()))
if fault == 'early': sys.exit(7)
assert os.environ['VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS']=='25'
def stop(*_):
    print('API server: stopping engine client mode=drain timeout=40s')
    if fault!='no-workers': print('Executor: all workers exited gracefully')
    if fault=='force': print('Process manager: force killing remaining processes count=1')
    if fault=='leak': print('resource_tracker: There appear to be 12 leaked semaphore objects to clean up')
    print('API server: engine client stopped')
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
if fault == 'stuck':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.pause()
if fault == 'before': signal.pause()
class Handler(BaseHTTPRequestHandler):
    def reply(self, payload, mime='application/json'):
        assert self.headers.get('Authorization') == 'Bearer '+key
        if not isinstance(payload,bytes): payload=json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
    def do_GET(self):
        assert self.path == '/v1/models'
        self.reply(dict(object='list',data=[dict(id='qwen4-910a-lab',root='wrong' if fault=='identity' else model,max_model_len=128)]))
    def do_POST(self):
        assert self.path == '/v1/completions'
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['max_tokens']==32 and body['prompt']==[760,6511,314,9338,369]
        with Path('sent').open('a') as out: print(int(body['stream']),file=out)
        if fault == 'during': signal.pause()
        base=dict(object='text_completion', model=body['model'], id='cmpl-local')
        ids=list(range(32))
        if fault=='split' and body['stream']: ids[-1]=42
        usage=dict(prompt_tokens=5,completion_tokens=32,total_tokens=37,prompt_tokens_details=dict(cached_tokens=0))
        if fault=='cache': del usage['prompt_tokens_details']
        metrics=None
        if mtp=='1':
            metrics=dict(speculative_decoding=dict(num_spec_tokens=1,num_spec_steps=19,num_draft_tokens=19,
                num_verified_draft_tokens=19,num_accepted_draft_tokens=12,acceptance_histogram=[7,12]))
        first=dict(index=0,prompt_token_ids=body['prompt'],token_ids=ids,text='',finish_reason='length')
        if not body['stream']:
            self.reply(dict(base,choices=[first],usage=usage,metrics=metrics))
        else:
            parts=[dict(base,choices=[dict(first,token_ids=ids[:1],finish_reason=None)]),
                   dict(base,choices=[dict(first,prompt_token_ids=None,token_ids=ids[1:])]),
                   dict(base,choices=[],usage=usage,metrics=metrics)]
            self.reply((''.join('data: '+json.dumps(p)+'\n\n' for p in parts)+'data: [DONE]\n\n').encode(),'text/event-stream')
with HTTPServer(address,Handler,bind_and_activate=False) as server:
    server.socket.close()
    server.socket=sock
    server.server_activate()
    server.serve_forever()
"""


def command(fault):
    def server(model, fd, mtp):
        return [sys.executable, "-I", "-c", SERVER, str(fd), str(model), str(int(mtp)), fault]

    return server


def reaped(work):
    pid = int((work / "pid").read_text())
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


@pytest.mark.parametrize("mtp, fault, rc", [(False, "none", 0), (True, "none", 0), (True, "split", 1)])
def test_inherited_listener_auth_both_modes_and_cleanup(tmp_path, monkeypatch, mtp, fault, rc):
    monkeypatch.setenv("VLLM_PORT", "8888")
    monkeypatch.setenv("VLLM_API_KEY", "not-the-lab-key")
    monkeypatch.setattr(lab.secrets, "token_urlsafe", lambda size: "testing-secret" * 3)
    work = tmp_path / "lab"
    assert lab._trial(tmp_path, work, mtp, command=command(fault), deadline=6, grace=1) == rc
    reaped(work)
    assert not work.stat().st_mode & 0o077
    raw = (work / "report.json").read_text()
    assert "testing-secret" not in raw and "testing-secret" not in (work / "server.log").read_text()
    data = json.loads(raw)
    assert data["mtp"] == mtp and data["variants"] == 1 + rc
    assert data["ready_s"] > 0 and 20000 <= data["port"] <= 65535
    assert (work / "sent").read_text().splitlines() == ["0"] * 5 + ["1"] * 5
    for mode in ("nonstream", "stream"):
        report = data["measurements"][mode]
        assert report["summary"]["variants"] == 1
        assert len(report["warmup"]) == 2 and len(report["runs"]) == 3
        if mtp:
            assert report["runs"][0]["speculative_decoding"]["acceptance_histogram"] == [7, 12]
    assert os.environ["VLLM_API_KEY"] == "not-the-lab-key"


@pytest.mark.parametrize(
    "fault, error",
    [
        ("early", "exit code 7"),
        ("identity", "Wrong model"),
        ("cache", "uncached"),
        ("before", "interrupted"),
        ("during", "interrupted"),
        ("stuck", "forced=True"),
        ("no-workers", "shutdown evidence"),
        ("force", "forced process"),
        ("leak", "leaked resources"),
    ],
)
def test_startup_and_request_failure_leave_no_listener_or_report(tmp_path, fault, error):
    work = tmp_path / "trial"
    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}
    with pytest.raises((TimeoutError, ValueError, RuntimeError), match=error):
        lab._trial(tmp_path, work, False, command=command(fault), deadline=1.0, grace=0.3)
    reaped(work)
    assert not (work / "report.json").exists()
    if fault in ("before", "identity", "early", "stuck"):
        assert not (work / "sent").exists()
    assert all(signal.getsignal(sig) == handler for sig, handler in original.items())
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_old_directories_and_wrong_hardware_are_refused(tmp_path, monkeypatch):
    def never(*args):
        pytest.fail("must not spawn")

    with pytest.raises(FileExistsError):
        lab._trial(tmp_path, tmp_path, False, command=never)
    with pytest.raises(ValueError, match="absolute"):
        lab._trial(tmp_path, Path("relative"), False, command=never)
    monkeypatch.setattr(lab, "_trial", never)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(
        sys, "argv", ["test", "--real", "--model", str(tmp_path), "--work-dir", str(tmp_path / "lab")]
    )
    with pytest.raises(SystemExit) as error:
        lab.main()
    assert error.value.code == 2 and not (tmp_path / "lab").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"num_spec_tokens": 2},
        {"num_draft_tokens": False},
        {"num_verified_draft_tokens": 0},
        {"num_accepted_draft_tokens": 4},
        {"acceptance_histogram": [2, 1]},
        {"acceptance_histogram": [True, 2]},
        {"num_spec_steps": 5},
    ],
)
def test_requires_verified_single_drafts(change):
    row = dict(usage=dict(prompt_tokens_details=dict(cached_tokens=0)), tokens=list(range(8)))
    lab._verify_sample(row, False)
    with pytest.raises(ValueError, match="Missing k=1"):
        lab._verify_sample(row, True)
    row["speculative_decoding"] = dict(
        num_spec_tokens=1,
        num_spec_steps=3,
        num_draft_tokens=3,
        num_verified_draft_tokens=3,
        num_accepted_draft_tokens=2,
        acceptance_histogram=[1, 2],
    )
    lab._verify_sample(row, True)
    with pytest.raises(ValueError, match="Unexpected"):
        lab._verify_sample(row, False)
    row["speculative_decoding"].update(change)
    with pytest.raises(ValueError, match="Inconsistent"):
        lab._verify_sample(row, True)


def test_allow_only_the_two_authenticated_lab_routes():
    async def check(scope):
        events = []

        async def app(*_):
            events.append("visited")

        async def send(event):
            events.append(event)

        await lab.LabRoutes(app)(scope, None, send)
        return events[0]

    def route(method, path):
        return asyncio.run(check(dict(type="http", method=method, path=path)))

    assert route("GET", "/v1/models") == "visited"
    assert route("POST", "/v1/completions") == "visited"
    assert route("POST", "/invocations")["status"] == 404
    assert route("POST", "/v1/models")["status"] == 404
    assert route("GET", "/metrics")["status"] == 404
    assert asyncio.run(check(dict(type="websocket")))["code"] == 1008
    assert asyncio.run(check(dict(type="lifespan"))) == "visited"


def test_upstream_options_are_fixed_and_do_not_include_credentials():
    for mtp in (True, False):
        opts = lab._server_options(Path("/trusted/model"), 43210, mtp)
        assert opts[opts.index("--host") + 1] == "127.0.0.1"
        assert opts[opts.index("--port") + 1] == "43210"
        assert opts[opts.index("--shutdown-timeout") + 1] == "40"
        assert opts[opts.index("--kv-cache-memory-bytes") + 1] == str(256 << 20)
        assert opts[opts.index("--served-model-name") + 1] == lab.bench.MODEL
        assert "--api-key" not in opts and "--no-enable-prefix-caching" in opts and "--enforce-eager" in opts
        assert ("--speculative-config" in opts) == ("--per-request-spec-decode-metrics" in opts) == mtp
        if mtp:
            assert json.loads(opts[opts.index("--speculative-config") + 1])["num_speculative_tokens"] == 1
