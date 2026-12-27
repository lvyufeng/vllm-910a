"""Exercise the completions client with synthetic vLLM events and a local HTTP server."""

import io
import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from tools import bench_completions_910a as bench


PROMPT = [7, 11]
TOKENS = [23, 24, 25, 26]


def messages(stream, tokens=TOKENS):
    base = dict(id="cmpl-lab", object="text_completion", model=bench.MODEL)
    usage = dict(prompt_tokens=2, completion_tokens=4, total_tokens=6)
    first = dict(index=0, prompt_token_ids=PROMPT, token_ids=tokens, text="")
    if not stream:
        return [dict(base, choices=[dict(first, finish_reason="length")], usage=usage)]
    return [
        dict(base, choices=[dict(first, token_ids=tokens[:2])]),
        dict(base, choices=[dict(index=0, text="", token_ids=tokens[2:], finish_reason="length")]),
        dict(base, choices=[], usage=usage),
    ]


def encode(events, stream=True):
    if stream:
        data = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        return b": keepalive\n\n" + data + b"data: [DONE]\n\n"
    return json.dumps(events[0]).encode()


@contextmanager
def server(status=200, change=False, short=False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            stream = body["stream"]
            tokens = TOKENS.copy()
            if change and len(requests) == 3:
                tokens[2] += 1
            data = encode(messages(stream, tokens), stream)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8" if stream else "application/json")
            self.send_header("Content-Length", str(len(data) + int(short)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        try:
            yield httpd.server_port, requests
        finally:
            httpd.shutdown()
            worker.join(timeout=2)
            assert not worker.is_alive()


@pytest.mark.parametrize("stream", [False, True])
def test_real_loopback_requests_and_report(tmp_path, monkeypatch, stream):
    path = tmp_path / "report.json"
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    with server() as (port, requests):
        argv = ["bench", "--port", str(port), "--prompt-ids", "7", "11", "--max-tokens", "4", "--output", str(path)]
        monkeypatch.setattr(sys, "argv", argv + (["--stream"] if stream else []))
        bench.main()
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code == 2  # no traffic or overwrite on a repeat
    body = bench.request_body(PROMPT, 4, stream)
    assert requests == [("/v1/completions", body)] * 5
    assert body["add_special_tokens"] is False and body["return_token_ids"] and body["ignore_eos"]
    assert body["temperature"] == 0 and body["top_p"] == 1 and body["top_k"] == -1
    report = json.loads(path.read_text())
    assert not path.stat().st_mode & 0o077
    assert report["request"] == body and report["concurrency"] == 1
    assert len(report["warmup"]) == 2 and len(report["runs"]) == 3
    assert report["summary"]["variants"] == 1 and report["summary"]["first_different_token_index"] is None
    for run in report["runs"]:
        assert run["tokens"] == TOKENS and run["usage"]["completion_tokens"] == 4
        if stream:
            assert [chunk[1] for chunk in run["token_chunks"]] == [2, 2]
            assert run["first_chunk_tokens"] == 2 and run["ttft_s"] <= run["elapsed_s"]
        else:
            assert "ttft_s" not in run and "decode_tps" not in run


def test_divergence_writes_report_before_failure(tmp_path, monkeypatch):
    path = tmp_path / "diverged.json"
    with server(change=True) as (port, requests):
        monkeypatch.setattr(
            sys,
            "argv",
            ["bench", "--port", str(port), "--prompt-ids", "7", "11", "--max-tokens", "4", "--output", str(path)],
        )
        with pytest.raises(SystemExit) as exc:
            bench.main()
    assert exc.value.code == 1 and len(requests) == 5
    summary = json.loads(path.read_text())["summary"]
    assert summary["variants"] == 2 and summary["first_different_token_index"] == 2


def test_warmup_is_not_a_sample(monkeypatch):
    def row(dt, tokens):
        return dict(tokens=tokens, elapsed_s=dt, end_to_end_tps=4 / dt, usage={"completion_tokens": 4})

    responses = iter([row(100, [1, 1, 1, 1]), row(1, TOKENS), row(3, TOKENS)])
    monkeypatch.setattr(bench, "one", lambda *args: next(responses))
    report = bench.benchmark(40000, bench.request_body(PROMPT, 4, False), 1, 2, 10)
    assert report["summary"]["pooled_tps"] == 2
    assert report["summary"]["median_end_to_end_tps"] == pytest.approx((4 + 4 / 3) / 2)
    assert report["summary"]["variants"] == 1


def test_stream_counts_delta_ids_not_chunks_or_text(monkeypatch):
    clock = iter([10.5, 11, 12, 12.5])
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    response = io.BytesIO(encode(messages(True)))
    result = bench.receive(response, bench.request_body(PROMPT, 4, True), 10)
    assert result["ttft_s"] == 0.5
    assert result["decode_tps"] == 2 / 0.5
    assert result["end_to_end_tps"] == 4 / 2.5


def test_stream_one_token_bearing_chunk_is_not_a_decode_rate():
    events = messages(True)
    events[0]["choices"][0]["token_ids"] = TOKENS
    events[1]["choices"][0]["token_ids"] = []
    result = bench.receive(io.BytesIO(encode(events)), bench.request_body(PROMPT, 4, True), 0)
    assert result["decode_tps"] is None and result["first_chunk_tokens"] == 4


@pytest.mark.parametrize("stream", [False, True])
def test_reported_cached_prompt_is_not_an_uncached_control(stream):
    events = messages(stream)
    body = bench.request_body(PROMPT, 4, stream)
    for cached in (False, 1, -1, "0", None):
        events[-1]["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
        with pytest.raises(ValueError, match="uncached"):
            bench.receive(io.BytesIO(encode(events, stream)), body, 0)
    events[-1]["usage"]["prompt_tokens_details"] = {"cached_tokens": 0}
    row = bench.receive(io.BytesIO(encode(events, stream)), body, 0)
    assert row["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}


@pytest.mark.parametrize(
    "bad",
    [
        "id",
        "model",
        "prompt",
        "usage",
        "count",
        "missing",
        "done",
        "after",
        "reason",
        "repeated",
        "null",
        "overflow",
        "index",
        "error",
        "empty",
        "unexpected_usage",
    ],
)
def test_reject_inconsistent_streams(bad):
    events = messages(True)
    first, second, last = events
    a, b = first["choices"][0], second["choices"][0]
    if bad == "id":
        last["id"] = "other"
    elif bad == "model":
        first["model"] = "other"
    elif bad == "prompt":
        a["prompt_token_ids"] = [7, 12]
    elif bad == "usage":
        last["usage"]["total_tokens"] = 5
    elif bad == "count":
        b["token_ids"] = [25]
    elif bad == "missing":
        events.pop()
    elif bad == "reason":
        b["finish_reason"] = "stop"
    elif bad == "repeated":
        b["prompt_token_ids"] = PROMPT
    elif bad == "null":
        a["token_ids"] = None
    elif bad == "overflow":
        a["token_ids"] = [bench.VOCAB, 2]
    elif bad == "index":
        a["index"] = False
    elif bad == "error":
        second["error"] = "failed"
    elif bad == "empty":
        first["choices"] = []
    elif bad == "unexpected_usage":
        second["usage"] = last["usage"]
    data = encode(events)
    if bad == "done":
        data = data.split(b"data: [DONE]")[0]
    if bad == "after":
        data += b"data: {}\n\n"
    with pytest.raises(ValueError):
        bench.receive(io.BytesIO(data), bench.request_body(PROMPT, 4, True), 0)


@pytest.mark.parametrize("stream", [False, True])
def test_enforce_byte_limit_and_http_status(monkeypatch, stream):
    body = bench.request_body(PROMPT, 4, stream)
    monkeypatch.setattr(bench, "LIMIT", 16)
    with pytest.raises(ValueError, match="too large"):
        bench.receive(io.BytesIO(encode(messages(stream), stream)), body, 0)
    with server(status=307) as (port, requests), pytest.raises(ValueError, match="307"):
        bench.one(port, body, 3)
    assert len(requests) == 1


@pytest.mark.parametrize("port", [18000, -1, 65536, 0])
def test_old_or_invalid_port_rejected_before_network(monkeypatch, port):
    monkeypatch.setattr(bench.http.client, "HTTPConnection", lambda *a, **k: pytest.fail("no connections"))
    with pytest.raises(ValueError, match="dedicated"):
        bench.one(port, bench.request_body(PROMPT, 4, False), 1)


@pytest.mark.parametrize("stream", [False, True])
def test_truncated_http_rejected_even_if_json_and_done_are_present(stream):
    with server(short=True) as (port, requests), pytest.raises(ValueError, match="Truncated"):
        bench.one(port, bench.request_body(PROMPT, 4, stream), 3)
    assert len(requests) == 1
