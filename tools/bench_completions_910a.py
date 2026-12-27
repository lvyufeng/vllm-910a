#!/usr/bin/env python3
"""Sequential, loopback-only OpenAI completions control for isolated Qwen4 engines."""

import argparse
import http.client
import json
import math
import os
import statistics
import time
from pathlib import Path


MODEL = "qwen4-910a-lab"
VOCAB = 248320
LIMIT = 1 << 20


def token_ids(ids):
    if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < VOCAB for t in ids):
        raise ValueError("Missing or invalid Qwen4 token IDs")
    return ids


def request_body(prompt, count, stream):
    if not 1 <= len(token_ids(prompt)) <= 16 or type(count) is not int or not 2 <= count <= 64:
        raise ValueError("Use 1..16 prompt IDs and 2..64 output tokens")
    body = dict(
        model=MODEL,
        prompt=prompt,
        max_tokens=count,
        temperature=0,
        top_p=1,
        top_k=-1,
        ignore_eos=True,
        add_special_tokens=False,
        return_token_ids=True,
        n=1,
        stream=stream,
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body


def _messages(response, stream):
    """Accept vLLM's single-line SSE data format, never treat a chunk as one token."""
    if not stream:
        data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("Response too large")
        received = time.perf_counter()
        yield json.loads(data), received
        return
    remaining, done = LIMIT, False
    while line := response.readline(remaining + 1):
        remaining -= len(line)
        if remaining < 0:
            raise ValueError("Response too large")
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if done or not line.startswith(b"data:"):
            raise ValueError("Unexpected event in completion stream")
        raw = line[5:].strip()
        if raw == b"[DONE]":
            done = True
        else:
            received = time.perf_counter()
            yield json.loads(raw), received
    if not done:
        raise ValueError("Missing [DONE]")


def receive(response, body, start):
    stream, prompt, count = body["stream"], body["prompt"], body["max_tokens"]
    request_id = usage = metrics = None
    finished = False
    tokens, chunks = [], []
    for obj, when in _messages(response, stream):
        if (
            not isinstance(obj, dict)
            or "error" in obj
            or obj.get("model") != MODEL
            or obj.get("object") != "text_completion"
            or not isinstance(obj.get("id"), str)
            or not obj["id"]
            or (request_id is not None and obj["id"] != request_id)
            or usage is not None
        ):
            raise ValueError("Unexpected model, request ID or completion event")
        first = request_id is None
        request_id = obj["id"]
        choices = obj.get("choices")
        if stream and choices == [] and finished:
            usage = obj.get("usage")
            metrics = obj.get("metrics")
            if not isinstance(usage, dict):
                raise ValueError("Missing terminal usage")
            continue
        if finished or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Expected one unfinished completion choice")
        choice = choices[0]
        if not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0:
            raise ValueError("Wrong choice index")
        echoed = choice.get("prompt_token_ids")
        if (first and token_ids(echoed) != prompt) or (not first and echoed is not None):
            raise ValueError("Unexpected prompt token history")
        delta = token_ids(choice.get("token_ids"))
        reason = choice.get("finish_reason")
        if reason not in (None, "length") or (not delta and reason is None) or len(tokens) + len(delta) > count:
            raise ValueError("Invalid finish reason or token count")
        finished = reason == "length"
        if delta:
            tokens.extend(delta)
            chunks.append([when - start, len(delta)])
        if not stream:
            usage = obj.get("usage")
            metrics = obj.get("metrics")
        elif obj.get("usage") is not None:
            raise ValueError("Expected a separate final usage event")
    elapsed = time.perf_counter() - start
    if not finished or len(tokens) != count or not isinstance(usage, dict):
        raise ValueError("Incomplete completion or missing usage")
    expected = dict(prompt_tokens=len(prompt), completion_tokens=count, total_tokens=len(prompt) + count)
    if any(type(usage.get(k)) is not int or usage[k] != v for k, v in expected.items()):
        raise ValueError("Usage disagrees with returned token IDs")
    details = usage.get("prompt_tokens_details")
    if details is not None:
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if type(cached) is not int or cached != 0:
            raise ValueError("Expected an uncached prompt")
        expected["prompt_tokens_details"] = {"cached_tokens": cached}
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid wall time")
    result = dict(tokens=tokens, usage=expected, elapsed_s=elapsed, end_to_end_tps=count / elapsed)
    if metrics is not None:
        if not isinstance(metrics, dict):
            raise ValueError("Invalid completion metrics")
        if metrics.get("speculative_decoding") is not None:
            result["speculative_decoding"] = metrics["speculative_decoding"]
    if stream:
        first_s, first_count = chunks[0]
        span = chunks[-1][0] - first_s
        result.update(
            ttft_s=first_s,
            token_chunks=chunks,
            first_chunk_tokens=first_count,
            decode_tps=(count - first_count) / span if span > 0 else None,
        )
    return result


def one(port, body, timeout, api_key=None):
    if type(port) is not int or not 20000 <= port <= 65535 or not 1 <= timeout <= 1200:
        raise ValueError("Specify a dedicated loopback port 20000..65535 and timeout of 1..1200 seconds")
    data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", body=data, headers=headers)
        with conn.getresponse() as response:
            expected = "text/event-stream" if body["stream"] else "application/json"
            if response.status != 200 or response.headers.get_content_type() != expected:
                raise ValueError(f"Unexpected HTTP status or content type ({response.status}, expected {expected})")
            sizes = response.headers.get_all("Content-Length", [])
            if sizes and (len(sizes) != 1 or not sizes[0].isdecimal() or "Transfer-Encoding" in response.headers):
                raise ValueError("Ambiguous HTTP response length")
            result = receive(response, body, start)
            # HTTPResponse.read(amt) may return an otherwise valid JSON prefix
            # at EOF without raising IncompleteRead on a short fixed-length body.
            if sizes and response.length != 0:
                raise ValueError("Truncated HTTP response")
            return result
    finally:
        conn.close()


def benchmark(port, body, warmups, repeats, timeout, *, api_key=None):
    if not 1 <= warmups <= 4 or not 2 <= repeats <= 20:
        raise ValueError("Use 1..4 full-length warmups and 2..20 measured requests")
    warmup = [one(port, body, timeout, api_key) for _ in range(warmups)]
    runs = [one(port, body, timeout, api_key) for _ in range(repeats)]
    sequences = [r["tokens"] for r in runs]
    flip = next((i for i, ids in enumerate(zip(*sequences, strict=True)) if len(set(ids)) > 1), None)
    summary = dict(
        variants=len(set(map(tuple, sequences))),
        first_different_token_index=flip,
        pooled_tps=sum(r["usage"]["completion_tokens"] for r in runs) / sum(r["elapsed_s"] for r in runs),
        median_end_to_end_tps=statistics.median(r["end_to_end_tps"] for r in runs),
    )
    if body["stream"]:
        rates = [r["decode_tps"] for r in runs]
        summary["median_ttft_s"] = statistics.median(r["ttft_s"] for r in runs)
        summary["median_decode_tps"] = statistics.median(rates) if None not in rates else None
    return dict(request=body, concurrency=1, warmup=warmup, runs=runs, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--port", type=int, required=True, help="Isolated local server only; never point at production"
    )
    parser.add_argument("--prompt-ids", type=int, nargs="+", default=[760, 6511, 314, 9338, 369])
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600, help="Per-socket timeout, seconds")
    parser.add_argument("--output", type=Path, required=True, help="New private JSON report including token IDs")
    args = parser.parse_args()
    if not args.output.parent.is_dir() or args.output.exists() or args.output.is_symlink():
        parser.error("Use a new report path in an existing directory")
    try:
        body = request_body(args.prompt_ids, args.max_tokens, args.stream)
        report = benchmark(args.port, body, args.warmups, args.repeat, args.timeout)
        text = json.dumps(report, indent=2, allow_nan=False)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text + "\n")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        parser.error(str(exc))
    print("COMPLETIONS", json.dumps(report["summary"], allow_nan=False))
    if report["summary"]["variants"] > 1:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
