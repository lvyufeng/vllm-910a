#!/usr/bin/env python3
"""Short, trusted local Qwen4Exp probe for the assembled 910A runtime."""

import argparse
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path


def check_output(completion, count, check_logprobs):
    tokens = list(completion.token_ids)
    if len(tokens) != count or completion.finish_reason != "length":
        raise RuntimeError(f"Unexpected result: {tokens}, finish_reason={completion.finish_reason}")
    if check_logprobs:
        if not completion.logprobs or len(completion.logprobs) != len(tokens):
            raise RuntimeError("Missing token log probabilities")
        for token, row in zip(tokens, completion.logprobs, strict=True):
            scores = {idx: entry.logprob for idx, entry in row.items()}
            if (
                not all(map(math.isfinite, scores.values()))
                or token not in scores
                or scores[token] != max(scores.values())
            ):
                raise RuntimeError(f"Non-finite or inconsistent greedy scores: {scores}")
            print("TOP_LOGPROBS", json.dumps(scores), flush=True)
    return tokens


def request_sequence(prompt, repeats, interleave):
    """Insert a control request before the last repeat (A, A, B, A for 3)."""
    if repeats < 1 or (interleave is not None and (repeats < 2 or prompt == interleave)):
        raise ValueError("interleaving requires at least two repeats and a distinct prompt")
    for run in range(repeats):
        if interleave is not None and run == repeats - 1:
            yield interleave
        yield prompt


def mtp_counters(metrics):
    """Read scalar scheduler counters, not the number of generated tokens."""
    values = {}
    for metric in metrics:
        key = metric.name.removeprefix("vllm:spec_decode_num_")
        if key in ("draft_tokens", "verified_tokens", "accepted_tokens") and key != metric.name:
            values[key] = values.get(key, 0) + metric.value
    if len(values) != 3:
        raise RuntimeError(f"Missing MTP scheduler counters: {values}")
    return values


def mtp_delta(before, after):
    delta = {key: after[key] - value for key, value in before.items()}
    verified, accepted = delta["verified_tokens"], delta["accepted_tokens"]
    if not 0 <= accepted <= verified <= delta["draft_tokens"] or not verified:
        raise RuntimeError(f"Expected actual k=1 verification, got {delta}")
    return {**delta, "rejected_tokens": verified - accepted}


def pd_request(args):
    """Accept the same complete prompt for P, D and monolithic control."""
    if not args.pd_role or not args.pd_dir:
        raise ValueError("--pd-role and --pd-dir must be used together")
    if not args.real or args.init_only or args.mtp or args.trace or args.repeat != 1 or args.interleave_ids:
        raise ValueError("PD needs one real AR request without interleaving or layer tracing")
    if not 2 <= len(args.prompt_ids) <= args.max_num_batched_tokens or not args.kv_cache_mib:
        raise ValueError("PD needs a complete prompt of 2..batch_budget tokens and --kv-cache-mib")
    if args.pd_role == "producer":
        # D consumes the original Nth token, not this diagnostic prediction.
        return args.prompt_ids[:-1], 1
    return args.prompt_ids, args.max_tokens


def check_pd_hit(result, expected):
    if result.num_cached_tokens != expected:
        raise RuntimeError(f"Expected {expected} external tokens, got {result.num_cached_tokens}")


_RI_STATS_KEYS = frozenset(("rows", "replays", "graphs", "route_changes", "by_rows"))
_RI_FORBIDDEN = (
    "int8_head",
    "pair_head",
    "pair_moe",
    "pd_role",
    "pd_dir",
    "mtp",
    "trace",
    "trace_steps",
    "trace_prefill",
    "pad_qkvz",
)


def verify_ri_moe_error(args):
    """Reject combinations that the eager one-layer expert replay cannot cover."""
    if not getattr(args, "verify_ri_moe", False):
        return None
    if not args.int8_moe:
        return "--verify-ri-moe requires --int8-moe"
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        return "--verify-ri-moe requires TASK_QUEUE_ENABLE=0"
    if not 1 <= args.max_num_batched_tokens <= 16:
        return "--verify-ri-moe requires --max-num-batched-tokens in 1..16"
    prompts = [args.prompt_ids] + ([args.interleave_ids] if args.interleave_ids else [])
    if any(not 1 <= len(prompt) <= args.max_num_batched_tokens for prompt in prompts):
        return "--verify-ri-moe requires every prompt to fit the 1..16 row batch budget"
    if args.repeat < 2:
        return "--verify-ri-moe requires --repeat >= 2"
    if any(getattr(args, name, None) for name in _RI_FORBIDDEN):
        return "--verify-ri-moe requires no INT8 head, pair flags, PD, MTP or tracing"
    return None


def check_ri_stats(stats, ranks, previous=None):
    """Validate per-request replay counters on every rank and return the common stats."""
    if set(stats) != set(range(ranks)):
        raise RuntimeError(f"RI expert stats missing ranks: {sorted(stats)}")
    common = None
    for rank in range(ranks):
        entry = stats[rank]
        ri = entry.get("ri") if isinstance(entry, dict) else None
        if not isinstance(ri, dict) or set(ri) != _RI_STATS_KEYS:
            raise RuntimeError(f"Missing RI expert stats on rank {rank}: {ri}")
        rows, replays, graphs, changes = (ri[name] for name in ("rows", "replays", "graphs", "route_changes"))
        if any(type(value) is not int for value in (rows, replays, graphs, changes)):
            raise RuntimeError(f"Non-integer RI expert counters on rank {rank}: {ri}")
        if rows < 1 or replays < 1 or graphs < 1 or not 0 <= changes <= replays:
            raise RuntimeError(f"Implausible RI expert counters on rank {rank}: {ri}")
        by_rows = ri["by_rows"]
        if not isinstance(by_rows, dict) or not by_rows:
            raise RuntimeError(f"Missing RI expert row shapes on rank {rank}: {by_rows}")
        counts = {}
        for key, count in by_rows.items():
            if (
                not isinstance(key, str)
                or not key.isdigit()
                or str(int(key)) != key
                or not 1 <= int(key) <= 16
                or type(count) is not int
                or count < 1
            ):
                raise RuntimeError(f"Invalid RI expert row shape on rank {rank}: {key}={count}")
            counts[int(key)] = count
        if sum(counts.values()) != replays or sum(n * count for n, count in counts.items()) != rows:
            raise RuntimeError(f"Inconsistent RI expert row counts on rank {rank}: {ri}")
        if graphs != len(counts):
            raise RuntimeError(f"RI expert graph count does not match row shapes on rank {rank}: {ri}")
        layer_rows = entry.get("rows")
        if not isinstance(layer_rows, list) or len(layer_rows) != 40 or layer_rows[0] != rows:
            raise RuntimeError(f"RI expert rows disagree with layer 0 eager rows on rank {rank}: {ri}")
        if common is None:
            common = ri
        elif ri != common:
            raise RuntimeError("RI expert stats differ across TP ranks")
    if previous is not None:
        if any(common[name] < previous[name] for name in ("rows", "replays", "graphs", "route_changes")):
            raise RuntimeError(f"RI expert counters went backwards: {previous} -> {common}")
        before = {int(key): count for key, count in previous["by_rows"].items()}
        current = {int(key): count for key, count in common["by_rows"].items()}
        if any(current.get(n, 0) < count for n, count in before.items()):
            raise RuntimeError(f"RI expert row shape counts went backwards: {before} -> {current}")
        if common["rows"] <= previous["rows"] or common["replays"] <= previous["replays"]:
            raise RuntimeError("RI expert replay did not advance during the request")
    return common


def check_ri_route_change(ri):
    if ri is None or ri["route_changes"] < 1:
        raise RuntimeError(f"RI expert replay observed no routing change: {ri}")


def check_ri_release(replies, ranks):
    expected = {
        rank: dict(rank=rank, layer=0, source="rpc", restored=True, closed=True, already=False)
        for rank in range(ranks)
    }
    if len(replies) != ranks or dict(replies) != expected:
        raise RuntimeError(f"Incomplete RI expert cleanup: {replies}")
    return dict(replies)


def check_gdn_replays(replies, plans, ranks):
    """Check the actual per-rank slot evidence against rank zero's sampler spans."""
    by_rank = dict(replies)
    if len(replies) != ranks or set(by_rank) != set(range(ranks)) or not plans:
        raise RuntimeError("Incomplete GDN replay ranks or requests")
    report = by_rank[0]
    if any(item != report for item in by_rank.values()):
        raise RuntimeError("Different GDN replay layouts across ranks")
    rows = writes = 0
    if len(report["layout"]) != len(plans) or report["empty"] != len(plans):
        raise RuntimeError("Missing GDN request or empty replay")
    for layout, plan in zip(report["layout"], plans, strict=True):
        if not layout or len(layout) != len(plan["steps"]):
            raise RuntimeError("Missing GDN worker spans")
        for (n, slots, offset, count), (length, resume, drafts) in zip(layout, plan["steps"], strict=True):
            if (
                any(type(v) is not int for v in (n, offset, count))
                or n != length
                or n < 1
                or len(slots) not in (1, 2)
                or any(type(s) is not int or s < 1 for s in slots)
                or len(set(slots)) != len(slots)
                or (len(slots) == 1 and (drafts or offset != 0 or count != 1))
                or (len(slots) == 2 and (offset != resume - 1 or n != drafts + 1 or count != n))
            ):
                raise RuntimeError("Invalid GDN replay span or slot")
            rows += n
            writes += count
    if (
        any(type(report[key]) is not int for key in ("rows", "state_writes", "reloads", "empty"))
        or rows != report["rows"]
        or writes != report["state_writes"]
        or not len(plans) <= report["reloads"] <= writes
    ):
        raise RuntimeError("Inconsistent GDN replay counters")
    return report


def main():
    with ExitStack() as cleanup:
        result = _main(cleanup)
    # Do not publish timing if any worker failed to release its recordings.
    if result is not None:
        print("RI_JOINED_TIMING", json.dumps(result, allow_nan=False), flush=True)


def _main(cleanup):
    if __package__:
        from . import fast_worker_910a as fast
    else:
        import fast_worker_910a as fast

    parser = argparse.ArgumentParser(description=__doc__)
    fast.add_options(parser)
    parser.add_argument("--model", type=Path, required=True, help="Trusted Qwen4Exp text checkpoint directory")
    parser.add_argument("--tp-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--real", action="store_true", help="Load checkpoint weights instead of dummy weights")
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--mtp", action="store_true", help="Enable vLLM's greedy k=1 MTP and check draft counters")
    traces = parser.add_mutually_exclusive_group()
    traces.add_argument("--trace", type=Path, help="Save first request logits, layer samples and CPU profile")
    traces.add_argument("--trace-steps", type=Path, help="New directory for per-request AR or k=1 target decisions")
    parser.add_argument(
        "--matrix-member", action="store_true", help="Check the fixed TP8 C,C,A,C workload and hash all step traces"
    )
    parser.add_argument(
        "--cube-steps",
        type=Path,
        help="Diagnostic only: use a trusted lib910a_short.so in 190 target projections for a TP8 C,C,A,C step trace",
    )
    traces.add_argument("--trace-prefill", type=Path, help="Compare repeated FP16 prefill boundaries on all ranks")
    parser.add_argument(
        "--pad-qkvz", action="store_true", help="Only with --trace-prefill: pad local TP8 GDN QKVZ GEMMs to 64 rows"
    )
    parser.add_argument(
        "--check-projections",
        action="store_true",
        help="After TP8 prefill: repeat shared and HC GEMMs on fixed inputs",
    )
    parser.add_argument(
        "--check-fixed-k", action="store_true", help="Also compare an explicit FP32 tree with --check-projections"
    )
    parser.add_argument(
        "--check-short-cube", type=Path, help="After unmodified TP8 prefill: test a trusted local lib910a_short.so"
    )
    parser.add_argument(
        "--cube-prefill",
        type=Path,
        help="Diagnostic only: use a trusted lib910a_short.so in local TP8 projections (default: layers 0..3)",
    )
    parser.add_argument(
        "--cube-layers", type=int, choices=(4, 40), help="With --cube-prefill: first 4 or all 40 target layers"
    )
    parser.add_argument(
        "--cube-ba", action="store_true", help="With --cube-prefill: include the eight-output GDN B/A shards"
    )
    parser.add_argument(
        "--first-decode",
        action="store_true",
        help="With full-depth Cube prefill: also trace one actual greedy AR decode and its GDN state",
    )
    parser.add_argument("--check-ple", action="store_true", help="Replay frozen PLE after --first-decode")
    parser.add_argument(
        "--check-qsa",
        action="store_true",
        help="With --cube-prefill: trace layer 3 and replay frozen operands after generation",
    )
    parser.add_argument(
        "--scale-short-hc", action="store_true", help="Test exact row scaling at the frozen HC site only"
    )
    parser.add_argument(
        "--band-short-hc", action="store_true", help="Also check the frozen layer 3 MLP HC split product"
    )
    parser.add_argument(
        "--tree-prefill",
        choices=("shared", "shared-hc"),
        help="Diagnostic only: replace selected GEMMs in layers 0..2 during padded TP8 prefill",
    )
    parser.add_argument("--prompt-ids", nargs="+", type=int, default=[100, 200, 300])
    parser.add_argument("--max-tokens", type=int, default=2)
    parser.add_argument(
        "--logprobs", type=int, choices=range(1, 21), help="Check and print top-k log probabilities"
    )
    parser.add_argument("--repeat", type=int, default=1, help="Repeat on one engine, without prefix caching")
    parser.add_argument("--interleave-ids", nargs="+", type=int, help="Run another prompt before the last repeat")
    parser.add_argument("--kv-cache-mib", type=int, help="Override the per-rank KV budget for cache scaling checks")
    parser.add_argument("--max-num-batched-tokens", type=int, default=16)
    parser.add_argument("--pd-role", choices=("producer", "consumer"), help="Test a local V1 N-1 handoff")
    parser.add_argument("--pd-dir", type=Path, help="Trusted private transfer directory, fresh for each pair")
    parser.add_argument("--int8-head", type=Path, help="Trusted local 910A head library; eager AR only")
    parser.add_argument("--pair-head", action="store_true", help="Replay FP16 on the exact INT8 hidden rows")
    parser.add_argument("--int8-moe", type=Path, help="Trusted local 910A expert library; TP8 eager AR only")
    parser.add_argument("--pair-moe", action="store_true", help="Compare local expert outputs before TP reduction")
    parser.add_argument(
        "--verify-ri-moe", action="store_true", help="Verify layer 0 experts through explicit model-RI replay"
    )
    parser.add_argument(
        "--verify-ri-gdn", action="store_true", help="With --trace-steps: replay copies of layer 0 GDN state"
    )
    args = parser.parse_args()
    if not (args.model / "config.json").is_file():
        parser.error("--model must be a local directory containing config.json")
    config = json.loads((args.model / "config.json").read_text())
    if config.get("architectures") != ["Qwen4ExpForCausalLM"]:
        parser.error("expected Qwen4ExpForCausalLM; use prepare_qwen4_text_config.py")
    if os.environ.get("VLLM_ASCEND_910A") != "1":
        parser.error("set VLLM_ASCEND_910A=1 before importing vLLM")
    max_prompt = max(len(args.prompt_ids), len(args.interleave_ids or []))
    if args.repeat < 1 or args.max_tokens < 1 or max_prompt + args.max_tokens > 128:
        parser.error("use positive repeat/token counts and at most 128 tokens total")
    if args.interleave_ids and (args.init_only or args.repeat < 2 or args.interleave_ids == args.prompt_ids):
        parser.error("--interleave-ids requires generation, at least two repeats and a distinct prompt")
    if args.kv_cache_mib is not None and args.kv_cache_mib <= 0:
        parser.error("--kv-cache-mib must be positive")
    if args.mtp and (args.trace or args.max_tokens < 2 or args.max_num_batched_tokens < 2):
        parser.error("--mtp requires at least two tokens, two batch slots and no --trace")
    if args.matrix_member:
        if __package__:
            from . import verify_step_matrix
        else:
            import verify_step_matrix

        try:
            verify_step_matrix.member_name(args)
        except ValueError as exc:
            parser.error(str(exc))
    if args.cube_steps is not None:
        if __package__:
            from . import verify_cube_steps
        else:
            import verify_cube_steps

        try:
            cube_sources = verify_cube_steps.prepare(args)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
        cube_reports = []
    ri_error = verify_ri_moe_error(args)
    if ri_error:
        parser.error(ri_error)
    if args.verify_ri_gdn and (
        os.environ.get("TASK_QUEUE_ENABLE") != "0"
        or not args.trace_steps
        or not args.real
        or args.init_only
        or args.tp_size != 8
        or args.kv_cache_mib != 256
        or not 2 <= args.repeat <= 3
        or not args.interleave_ids
        or not 2 <= args.max_tokens <= 16
        or max_prompt > 16
        or not 2 <= args.max_num_batched_tokens <= 16
        or min(len(args.prompt_ids), len(args.interleave_ids)) < 2
        or args.pd_role
        or args.pd_dir
        or args.int8_head
        or args.int8_moe
        or args.pair_head
        or args.pair_moe
    ):
        parser.error(
            "--verify-ri-gdn needs TASK_QUEUE_ENABLE=0, real FP16 TP8 --trace-steps, "
            "--kv-cache-mib 256, --repeat 2..3, --interleave-ids, 2..16 inputs, outputs and batch slots, no PD"
        )
    cached = 0
    if args.pd_role or args.pd_dir:
        try:
            args.prompt_ids, args.max_tokens = pd_request(args)
        except ValueError as exc:
            parser.error(str(exc))
        if args.pd_role == "consumer":
            cached = len(args.prompt_ids) - 1
        args.pd_dir = args.pd_dir.absolute()
    extension = None
    if args.tree_prefill is not None and (
        not args.trace_prefill
        or not args.pad_qkvz
        or args.check_projections
        or args.interleave_ids
        or args.kv_cache_mib != 256
        or not 2 <= args.repeat <= 4
        or not 1 <= args.max_num_batched_tokens <= 16
    ):
        parser.error(
            "--tree-prefill requires --trace-prefill --pad-qkvz, KV 256 MiB, 2..4 repeats, "
            "1..16 batch slots, no interleaving or frozen projections"
        )
    if args.check_fixed_k and not args.check_projections:
        parser.error("--check-fixed-k requires --check-projections")
    if args.scale_short_hc and not args.check_short_cube:
        parser.error("--scale-short-hc requires --check-short-cube")
    if args.band_short_hc and not args.scale_short_hc:
        parser.error("--band-short-hc requires --scale-short-hc")
    if args.check_qsa and not args.cube_prefill:
        parser.error("--check-qsa requires --cube-prefill")
    if args.check_ple and not args.first_decode:
        parser.error("--check-ple requires --first-decode")
    if args.first_decode and (
        not args.cube_prefill
        or args.cube_layers != 40
        or not args.cube_ba
        or args.check_qsa
        or args.max_tokens != 2
        or args.max_num_batched_tokens != 8
        or args.logprobs
        or args.prompt_ids != [760, 6511, 314, 9338, 369]
    ):
        parser.error("--first-decode requires --cube-prefill, all 190 sites, prompt C, two outputs and budget 8")
    if (args.cube_layers is not None or args.cube_ba) and not args.cube_prefill:
        parser.error("--cube-layers and --cube-ba require --cube-prefill")
    if args.check_short_cube is not None or args.cube_prefill is not None:
        library = args.check_short_cube or args.cube_prefill
        if (
            not args.trace_prefill
            or args.tp_size != 8
            or args.kv_cache_mib != 256
            or args.pad_qkvz
            or args.check_projections
            or args.tree_prefill
            or args.interleave_ids
            or not 2 <= args.repeat <= 4
            or not 1 <= args.max_num_batched_tokens <= 16
            or not library.is_file()
            or (args.cube_prefill and args.check_short_cube)
        ):
            flag = "--cube-prefill" if args.cube_prefill else "--check-short-cube"
            parser.error(
                f"{flag} needs a trusted library, isolated TP8 --trace-prefill, "
                "KV 256 MiB, 2..4 repeats, 1..16 batch slots, no interleaving or other controls"
            )
        if args.cube_prefill:
            args.cube_prefill = str(library.resolve(strict=True))
        else:
            args.check_short_cube = library.resolve(strict=True)
    if args.check_projections and (not args.trace_prefill or args.tp_size != 8):
        parser.error("--check-projections requires --trace-prefill and TP8")
    if args.pad_qkvz and (not args.trace_prefill or args.tp_size != 8):
        parser.error("--pad-qkvz requires --trace-prefill and TP8")
    if args.trace_prefill:
        if (
            not args.real
            or args.init_only
            or args.mtp
            or args.pd_role
            or args.int8_moe
            or args.int8_head
            or args.repeat < 2
            or args.max_tokens != 1 + int(args.first_decode)
            or max_prompt > 16
            or args.max_num_batched_tokens < 1
        ):
            parser.error("--trace-prefill requires repeated real FP16 AR, one output, <=16 inputs, no PD or INT8")
        args.trace_prefill = args.trace_prefill.absolute()
        if args.trace_prefill.exists() or args.trace_prefill.is_symlink():
            parser.error("--trace-prefill requires a new directory")
        extension = "qwen4_drift.PrefillWorker"
    if args.pair_moe and not args.int8_moe:
        parser.error("--pair-moe requires --int8-moe")
    if args.int8_moe:
        if not args.real or args.init_only or args.mtp or args.pd_role or args.trace or args.tp_size != 8:
            parser.error("--int8-moe requires real TP8 AR generation without PD or --trace")
        if not args.int8_moe.is_file() or args.kv_cache_mib != 256:
            parser.error("--int8-moe requires a trusted shared library and --kv-cache-mib 256")
        extension = "qwen4_steps.StepWorker"
    if args.pair_head and not (args.int8_head and args.trace_steps):
        parser.error("--pair-head requires --int8-head and --trace-steps")
    if args.int8_head:
        if not args.real or args.init_only or args.mtp or args.pd_role or args.trace:
            parser.error("--int8-head requires real AR generation without PD or --trace")
        if not args.int8_head.is_file():
            parser.error("--int8-head requires a locally built shared library")
        extension = "qwen4_steps.StepWorker"
    if args.trace_steps:
        if args.init_only or not args.real:
            parser.error("--trace-steps requires --real generation")
        args.trace_steps = args.trace_steps.absolute()
        if args.trace_steps.exists() or args.trace_steps.is_symlink():
            parser.error("--trace-steps requires a new directory")
        extension = "qwen4_steps.StepWorker"
    if args.trace:
        extension = "qwen4_trace.ProbeWorker"
        if args.init_only or not args.real or len(args.prompt_ids) > args.max_num_batched_tokens:
            parser.error("--trace requires --real and one unchunked prompt")
        args.trace = args.trace.absolute()
        if (
            args.trace.suffix != ".safetensors"
            or args.trace.exists()
            or args.trace.is_symlink()
            or args.trace.with_suffix(".profile.txt").exists()
        ):
            parser.error("provide a new .safetensors filename for the trace")
    try:
        fast_options = fast.configuration(args)
    except ValueError as exc:
        parser.error(str(exc))
    if fast_options:
        extension = "fast_worker_910a.FastWorker"
    from check_environment import check

    check()
    import vllm

    transfer = {}
    if args.pd_role:
        from pd_connector_910a import make_kv_transfer_config, wait_for_handoff

        transfer["kv_transfer_config"] = make_kv_transfer_config(
            str(args.pd_dir), producer=args.pd_role == "producer"
        )
        if cached:
            wait_for_handoff(str(args.pd_dir), args.prompt_ids[:-1], args.tp_size)
    if args.trace_steps:
        args.trace_steps.mkdir(mode=0o700, parents=True)
    if args.trace_prefill:
        from qwen4_drift import summarize_ranks

        args.trace_prefill.mkdir(mode=0o700, parents=True)
    load_format = "safetensors" if args.real else "dummy"
    spec_config = {"method": "mtp", "num_speculative_tokens": 1, "enforce_eager": True} if args.mtp else None
    engine = vllm.LLM(
        model=str(args.model),
        tensor_parallel_size=args.tp_size,
        enforce_eager=True,
        dtype="float16",
        trust_remote_code=True,
        load_format=load_format,
        max_model_len=128,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=1,
        gpu_memory_utilization=0.5 if args.tp_size == 8 else 0.8,
        **({"kv_cache_memory_bytes": args.kv_cache_mib << 20} if args.kv_cache_mib else {}),
        enable_prefix_caching=False,
        speculative_config=spec_config,
        disable_log_stats=not (args.mtp or args.pd_role),
        **transfer,
        **({"worker_extension_cls": extension} if extension else {}),
    )
    print(f"LLM_CREATED weights={load_format}", flush=True)
    if args.init_only:
        return
    if args.int8_moe:
        start = time.perf_counter()
        expert_args = (str(args.int8_moe.resolve()), args.pair_moe)
        if args.verify_ri_moe:
            expert_args += (True,)
        layers = dict(engine.collective_rpc("enable_int8_experts", args=expert_args))
        if layers != dict.fromkeys(range(8), 40):
            raise RuntimeError(f"Incomplete INT8 expert installation: {layers}")
        print(f"INT8_MOE_READY {layers} pack_s={time.perf_counter() - start:.3f}", flush=True)
        previous_moe = 0
        previous_ri = None
    if args.int8_head:
        widths = dict(
            engine.collective_rpc("enable_int8_projection", args=(str(args.int8_head.resolve()), args.tp_size))
        )
        if widths != {i: 248320 // args.tp_size for i in range(args.tp_size)}:
            raise RuntimeError(f"Incomplete INT8 head installation: {widths}")
        print("INT8_HEAD_READY", widths, flush=True)
        previous = dict.fromkeys(widths, 0)
    if fast_options:
        cleanup.enter_context(fast.session(engine, fast_options, args.tp_size, args.check_fast))
        previous_fast = None
    timing = None
    if args.time_ri_joined:
        if __package__:
            from .ri_warm_910a import Timing
        else:
            from ri_warm_910a import Timing
        timing = Timing(args.prompt_ids, args.max_tokens, args.repeat, args.mtp)
    params = vllm.SamplingParams(max_tokens=args.max_tokens, temperature=0, ignore_eos=True, logprobs=args.logprobs)
    gdn_plans = []
    for iteration, prompt in enumerate(request_sequence(args.prompt_ids, args.repeat, args.interleave_ids)):
        print(f"REQUEST run={iteration + 1} prompt_ids={prompt}", flush=True)
        if args.mtp:
            before = mtp_counters(engine.get_metrics())
        if args.trace and iteration == 0:
            engine.collective_rpc("start_qwen4_trace")
        if args.trace_steps and args.cube_steps is None:
            engine.collective_rpc("start_qwen4_steps", args=(args.pair_head, args.verify_ri_gdn))
        observe_prefill = args.trace_prefill and prompt == args.prompt_ids
        finish_args = ()
        try:
            if observe_prefill:
                engine.collective_rpc(
                    "start_qwen4_prefill",
                    args=(
                        prompt,
                        args.pad_qkvz,
                        args.tree_prefill,
                        args.cube_prefill,
                        args.check_qsa,
                        args.cube_layers or 4,
                        args.cube_ba,
                        args.first_decode,
                    ),
                )
            if args.cube_steps is not None:
                engine.collective_rpc("start_qwen4_steps", args=(False, False, str(args.cube_steps)))
            start = time.perf_counter()
            result = engine.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
            elapsed = time.perf_counter() - start
            tokens = check_output(result[0].outputs[0], args.max_tokens, args.logprobs)
            if args.pd_role:
                check_pd_hit(result[0], cached)
                if not cached:
                    wait_for_handoff(str(args.pd_dir), prompt, args.tp_size)
                print(f"PD_OK role={args.pd_role} cached={cached} tp={args.tp_size}", flush=True)
            metrics = None
            if args.mtp:
                metrics = mtp_delta(before, mtp_counters(engine.get_metrics()))
                print("MTP_STATS", json.dumps(metrics), flush=True)
            if args.trace_steps:
                path = args.trace_steps / f"run-{iteration + 1:03d}.safetensors"
                finish_args = (str(path), prompt, tokens, metrics, cached)
            if observe_prefill:
                path = args.trace_prefill / f"run-{iteration + 1:03d}"
                path.mkdir(mode=0o700)
                finish_args = (str(path), tokens) if args.first_decode else (str(path),)
        finally:
            if args.trace_steps:
                replies = engine.collective_rpc("finish_qwen4_steps", args=finish_args)
                if args.cube_steps is not None and finish_args:
                    cube_reports.append(verify_cube_steps.check_replies(replies, path.with_suffix(".json")))
                if args.verify_ri_gdn and finish_args:
                    if len(replies) != args.tp_size or not replies[0] or any(r is not None for r in replies[1:]):
                        raise RuntimeError("Expected exactly one sampler schedule from rank zero")
                    gdn_plans.append(replies[0])
            if observe_prefill:
                engine.collective_rpc("finish_qwen4_prefill", args=finish_args)
        if observe_prefill:
            summary = summarize_ranks(
                path,
                args.tp_size,
                baseline=iteration == 0,
                pad_qkvz=args.pad_qkvz,
                tree=args.tree_prefill,
                cube=bool(args.cube_prefill),
                cube_layers=args.cube_layers or 4,
                cube_ba=args.cube_ba,
                first_decode=args.first_decode,
            )
            print("PREFILL_DIFF", json.dumps(summary, allow_nan=False), flush=True)
        if args.trace_steps:
            print(f"STEPS_WRITTEN {path}", flush=True)
        if args.int8_moe:
            stats = dict(engine.collective_rpc("int8_expert_counts"))
            if stats.keys() != layers.keys() or any(len(s["rows"]) != 40 for s in stats.values()):
                raise RuntimeError("Missing INT8 expert counters")
            totals = {n for s in stats.values() for n in s["rows"]}
            if len(totals) != 1 or min(totals) - previous_moe < len(prompt) + len(tokens) - 1:
                raise RuntimeError(f"Inconsistent INT8 expert coverage: {previous_moe} -> {totals}")
            previous_moe = min(totals)
            print("INT8_MOE_STATS", json.dumps(stats, allow_nan=False), flush=True)
            if args.verify_ri_moe:
                previous_ri = check_ri_stats(stats, args.tp_size, previous_ri)
                print("RI_MOE_STATS", json.dumps(previous_ri, allow_nan=False), flush=True)
        if args.int8_head:
            counts = dict(engine.collective_rpc("int8_projection_counts"))
            if counts.keys() != previous.keys() or any(counts[r] - previous[r] < len(tokens) for r in counts):
                raise RuntimeError(f"INT8 projection not observed on all ranks: {previous} -> {counts}")
            print("INT8_HEAD_ROWS", counts, flush=True)
            previous = counts
        if fast_options:
            if "mtp_handoff" in fast_options:
                replies = engine.collective_rpc("fast_stats_910a", args=(prompt, tokens, metrics))
            else:
                replies = engine.collective_rpc("fast_stats_910a")
            previous_fast = fast.validate_reports(
                replies,
                args.tp_size,
                fast_options,
                args.check_fast,
                previous_fast,
                prompt_rows=len(prompt),
                output_rows=len(tokens),
                metrics=metrics,
            )
            if timing is not None:
                timing.accept(engine, previous_fast, prompt, tokens, metrics, elapsed)
            print("FAST_STATS", json.dumps(previous_fast, allow_nan=False), flush=True)
        if args.trace and iteration == 0:
            engine.collective_rpc("finish_qwen4_trace", args=(str(args.trace), prompt, tokens))
            print(f"TRACE_WRITTEN {args.trace}", flush=True)
        label = "DECODE_OK" if args.max_tokens > 1 else "PREFILL_OK"
        print(f"{label} weights={load_format} tokens={tokens} run={iteration + 1} wall_s={elapsed:.3f}", flush=True)
    if timing is not None:
        return timing.summary()
    if args.matrix_member:
        verify_step_matrix.seal(args)
    if args.cube_steps is not None:
        verify_cube_steps.seal(args, cube_sources, cube_reports)
    if args.check_ple:
        replies = engine.collective_rpc("check_frozen_ple")
        by_rank = dict(replies)
        if len(replies) != 8 or set(by_rank) != set(range(8)):
            raise RuntimeError("Incomplete PLE replay")
        for rank in range(8):
            print("FROZEN_PLE", json.dumps(dict(rank=rank, **by_rank[rank]), allow_nan=False), flush=True)
    if args.check_qsa:
        replies = engine.collective_rpc("check_frozen_qsa")
        by_rank = dict(replies)
        if len(replies) != 8 or set(by_rank) != set(range(8)):
            raise RuntimeError("Incomplete QSA replay")
        for rank in range(8):
            print("FROZEN_QSA", json.dumps(dict(rank=rank, **by_rank[rank]), allow_nan=False), flush=True)
    if args.check_projections:
        replies = engine.collective_rpc("check_frozen_projections", args=(args.check_fixed_k,))
        sites = dict(replies)
        if len(replies) != 8 or set(sites) != set(range(8)):
            raise RuntimeError("Incomplete fixed projection reports")
        for rank in range(8):
            print("FROZEN_PROJECTIONS", json.dumps(dict(rank=rank, sites=sites[rank]), allow_nan=False), flush=True)
    if args.check_short_cube:
        replies = engine.collective_rpc(
            "check_short_cube", args=(str(args.check_short_cube), args.scale_short_hc, args.band_short_hc)
        )
        sites = dict(replies)
        if len(replies) != 8 or set(sites) != set(range(8)):
            raise RuntimeError("Incomplete short Cube projection reports")
        for rank in range(8):
            print("FROZEN_CUBE", json.dumps(dict(rank=rank, sites=sites[rank]), allow_nan=False), flush=True)
    if args.verify_ri_gdn:
        replies = engine.collective_rpc("verify_gdn_replays", args=(gdn_plans,))
        stats = check_gdn_replays(replies, gdn_plans, args.tp_size)
        print("RI_GDN_OK", json.dumps(dict(ranks=args.tp_size, **stats), allow_nan=False), flush=True)
    if args.verify_ri_moe:
        released = check_ri_release(engine.collective_rpc("release_ri_moe"), args.tp_size)
        print("RI_MOE_RELEASED", json.dumps(released, sort_keys=True, allow_nan=False), flush=True)
        check_ri_route_change(previous_ri)
        print("RI_MOE_OK", json.dumps(previous_ri, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
