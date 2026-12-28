"""CPU audit of four unmodified TP8 AR/k=1 step traces, not a timing benchmark."""

import argparse
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path


C = [760, 6511, 314, 9338, 369]
A = [96328, 102357, 96878]
PROMPTS = (C, C, A, C)
VOCAB = 248320
FIELDS = ("prompt_length", "input_ids", "tokens", "logits")
MEMBERS = {f"{kind}{budget}": (kind == "mtp", budget) for budget in (8, 4) for kind in ("ar", "mtp")}
FILES = {f"run-{i:03d}.{ext}" for i in range(1, 5) for ext in ("json", "safetensors")}
SOURCES = ("runtime", "config", "weight_index", "probe", "steps", "audit")


def workload_name(args):
    """Limit the optional recording mode to a single known, comparable workload."""
    name = ("mtp" if args.mtp else "ar") + str(args.max_num_batched_tokens)
    if (
        not args.trace_steps
        or not args.real
        or args.init_only
        or args.tp_size != 8
        or args.kv_cache_mib != 256
        or args.max_tokens != 8
        or args.repeat != 3
        or args.prompt_ids != C
        or args.interleave_ids != A
        or name not in MEMBERS
        or any(
            (
                args.pd_dir,
                args.pd_role,
                args.int8_moe,
                args.int8_head,
                args.verify_ri_gdn,
                args.verify_ri_moe,
                args.logprobs,
                args.pair_head,
                args.pair_moe,
                args.pad_qkvz,
                args.check_projections,
                args.check_fixed_k,
                args.check_short_cube,
                args.cube_prefill,
                args.cube_layers,
                args.cube_ba,
                args.first_decode,
                args.check_ple,
                args.check_qsa,
                args.scale_short_hc,
                args.band_short_hc,
                args.tree_prefill,
            )
        )
    ):
        raise ValueError(
            "--matrix-member requires clean real TP8 --trace-steps, C,C,A,C, 8 outputs, KV 256 MiB, batch 8 or 4"
        )
    return name


def member_name(args):
    if args.cube_steps is not None:
        raise ValueError("--matrix-member requires unmodified projections, not --cube-steps")
    return workload_name(args)


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _files(path, *, sealed):
    names = FILES | ({"matrix.json"} if sealed else set())
    if (
        path.is_symlink()
        or {p.name for p in path.iterdir()} != names
        or any((path / name).is_symlink() or not (path / name).is_file() for name in names)
    ):
        raise ValueError(f"Expected exactly four trace pairs in {path}")
    return {key: _sha(path / key) for key in sorted(FILES)}


def _sources(args):
    tools = Path(__file__).parent
    paths = [
        Path(os.environ["VLLM_910A_RUNTIME"]) / "runtime-910a.json",
        args.model / "config.json",
        args.model / "model.safetensors.index.json",
        tools / "probe.py",
        tools / "qwen4_steps.py",
        Path(__file__),
    ]
    return {key: _sha(file) for key, file in zip(SOURCES, paths, strict=True)}


def seal(args):
    """Called by the driver only after the worker checked all histories and wrote all rows."""
    name = member_name(args)
    info = dict(version=1, member=name, sources=_sources(args), files=_files(args.trace_steps, sealed=False))
    with (args.trace_steps / "matrix.json").open("x") as f:
        json.dump(info, f, indent=2)
    print("MATRIX_MEMBER", name, flush=True)


def _load(path, prompt):
    import torch
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        if not set(FIELDS).issubset(f.keys()):
            raise ValueError(f"Missing score fields in {path}")
        run = {k: f.get_tensor(k) for k in FIELDS}
    n, ids, tokens, logits = (run[k] for k in FIELDS)
    if (
        n.ndim != 0
        or int(n) != len(prompt)
        or tokens.shape != (8,)
        or any(t.dtype != torch.long for t in (n, ids, tokens))
        or ids.tolist() != prompt + tokens[:-1].tolist()
        or logits.shape != (8, VOCAB)
        or logits.dtype != torch.float32
        or not torch.isfinite(logits).all()
        or not torch.equal(tokens, logits.argmax(-1))
    ):
        raise ValueError(f"Invalid prompt, free-running history or greedy scores in {path}")
    return run


def _check_steps(report, run, mtp, budget):
    """Only visible score rows are persisted; never score rejected or truncated rows."""
    n = int(run["prompt_length"])
    chunks = [min(budget, n - pos) for pos in range(0, n, budget)]
    steps, metrics = report["steps"], report["metrics"]
    if report["cached"] != 0 or [len(e["ids"]) for e in steps[: len(chunks)]] != chunks:
        raise ValueError("Cached request or unexpected prefill split")
    cursor = verified = rejected = 0
    resume = 1
    for i, e in enumerate(steps):
        size, draft, reject, visible = len(e["ids"]), e["drafts"], e["rejected"], e["visible"]
        partial = i < len(chunks) - 1
        start = sum(chunks[:i]) if i < len(chunks) else n + cursor - 1
        if (
            any(type(k) is not int for k in (draft, reject, visible))
            or not 0 <= reject <= draft <= int(mtp)
            or (i < len(chunks) and draft)
            or (i >= len(chunks) and size != 1 + draft)
            or e["positions"] != list(range(start, start + size))
            or e["before"] != dict(computed=start, total=n + cursor, resume=resume)
            or e["ids"][: size - draft] != run["input_ids"][start : start + size - draft].tolist()
            or cursor >= 8
            or visible != (0 if partial else min(8 - cursor, 1 + draft - reject))
            or len(e["sampled"]) != (0 if partial else 1 + draft - reject)
            or e["sampled"][:visible] != run["tokens"][cursor : cursor + visible].tolist()
        ):
            raise ValueError(f"Inconsistent visible history at step {i}")
        decision = ("reject" if reject else "accept") if draft else ("chunk" if partial else "target")
        resume = max(1, len(e["sampled"]))
        after = dict(computed=start + size - reject, total=n + cursor + len(e["sampled"]), resume=resume)
        if (
            e["decision"] != decision
            or e["after"] != after
            or (draft and reject != int(e["ids"][1] != e["sampled"][0]))
        ):
            raise ValueError(f"Inconsistent verification or resume at step {i}")
        for j in range(visible):
            # Accept any ordering of ties, but check all reported scores.
            row = run["logits"][cursor + j]
            ids = e["top_ids"][j]
            if (
                len(ids) != 5
                or len(set(ids)) != 5
                or any(type(k) is not int or not 0 <= k < VOCAB for k in ids)
                or e["top_logits"][j] != row[ids].tolist()
                or row[ids].tolist() != row.topk(5).values.tolist()
            ):
                raise ValueError(f"Mismatched score sidecar at step {i}")
        cursor += visible
        verified += draft
        rejected += reject
    if (
        cursor != 8
        or (not mtp and metrics is not None)
        or (
            mtp
            and (
                not verified
                or not isinstance(metrics, dict)
                or any(
                    type(metrics[k]) is not int
                    for k in ("draft_tokens", "verified_tokens", "accepted_tokens", "rejected_tokens")
                )
                or metrics["verified_tokens"] != verified
                or metrics["accepted_tokens"] != verified - rejected
                or metrics["rejected_tokens"] != rejected
                or metrics["draft_tokens"] < verified
            )
        )
    ):
        raise ValueError("Missing visible rows or inconsistent MTP scheduler totals")
    return dict(
        chunks=chunks,
        tokens=run["tokens"].tolist(),
        metrics=metrics,
        extra_worker_steps=report["extra_worker_steps"],
    )


def _member(root, name):
    path = root / name
    files = _files(path, sealed=True)
    info = json.loads((path / "matrix.json").read_text())
    if (
        info["version"] != 1
        or info["member"] != name
        or files != info["files"]
        or set(info["sources"]) != set(SOURCES)
    ):
        raise ValueError(f"Mismatched member or changed traces in {path}")
    runs, details = {}, {}
    for i, prompt in enumerate(PROMPTS, 1):
        f = path / f"run-{i:03d}.safetensors"
        run = _load(f, prompt)
        key = f"{name}/{i}"
        trace = json.loads(f.with_suffix(".json").read_text())
        if "cube_steps" in trace:
            raise ValueError("Diagnostic projections cannot be used for a clean matrix")
        details[key] = _check_steps(trace, run, *MEMBERS[name])
        runs[key] = run
    return info["sources"], runs, details


def _pairs():
    for name in MEMBERS:
        for i, j in combinations((1, 2, 4), 2):
            yield "repeat", f"{name}/{i}", f"{name}/{j}"
        for i in range(1, 5):
            yield "cpu", "cpu/A" if i == 3 else "cpu/C", f"{name}/{i}"
    for i in range(1, 5):
        for budget in (8, 4):
            yield "mode", f"ar{budget}/{i}", f"mtp{budget}/{i}"
        for mode in ("ar", "mtp"):
            yield "budget", f"{mode}8/{i}", f"{mode}4/{i}"


def _compare(runs, comparisons):
    if __package__:
        from .compare_qwen4_logits import compare_shared_prefix
    else:
        from compare_qwen4_logits import compare_shared_prefix

    pairs, summary = [], {}
    for group, left, right in comparisons:
        result = compare_shared_prefix(runs[left], runs[right])
        shared = result["shared_prefix"]
        maximum = max(row["logit_max_abs"] for row in result["steps"])
        pairs.append(dict(group=group, left=left, right=right, max_abs=maximum, **shared, steps=result["steps"]))
        count = summary.setdefault(group, dict(pairs=0, flips=0, rows=0, changed_pairs=0, max_abs=0))
        count["pairs"] += 1
        count["flips"] += int(shared["first_different_token_index"] is not None)
        count["rows"] += shared["compared_steps"]
        count["changed_pairs"] += int(maximum > 0)
        count["max_abs"] = max(count["max_abs"], maximum)
    return pairs, summary


def audit(root, cpu_c, cpu_a):
    runs = {"cpu/C": _load(cpu_c, C), "cpu/A": _load(cpu_a, A)}
    details, sources = {}, None
    for name in MEMBERS:
        current, samples, rows = _member(root, name)
        if sources is not None and sources != current:
            raise ValueError(f"Different runtime, model metadata or scripts for {name}")
        sources = current
        runs.update(samples)
        details.update(rows)
    pairs, summary = _compare(runs, _pairs())
    return dict(
        sources=sources, cpu_c=_sha(cpu_c), cpu_a=_sha(cpu_a), requests=details, summary=summary, pairs=pairs
    )


def main():
    from safetensors import SafetensorError

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Trusted directory with ar8, mtp8, ar4 and mtp4 subdirectories")
    parser.add_argument("--cpu-c", type=Path, required=True)
    parser.add_argument("--cpu-a", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    args = parser.parse_args()
    try:
        report = audit(args.root, args.cpu_c, args.cpu_a)
        text = json.dumps(report, indent=2, allow_nan=False)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    except (ValueError, KeyError, TypeError, IndexError, OSError, SafetensorError) as exc:
        parser.error(str(exc))
    summary = report["summary"]
    print("STEP_MATRIX", json.dumps(summary))
    if summary["repeat"]["changed_pairs"] or any(row["flips"] for row in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
