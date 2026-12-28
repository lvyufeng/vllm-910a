# SPDX-License-Identifier: Apache-2.0
"""Isolated TP8 target-projection experiment. Never a clean step-matrix member."""

import argparse
import json
import os
import re
from pathlib import Path

if __package__:
    from . import verify_step_matrix as matrix
else:
    import verify_step_matrix as matrix


MANIFEST = "cube-steps.json"
EXTRA = ("qwen4_drift", "short_projection_910a", "verify_cube_steps", "compare_qwen4_logits")


def prepare(args):
    """Run before startup and again before sealing. The driver never loads the library."""
    if args.matrix_member or not args.cube_steps or not args.cube_steps.is_file():
        raise ValueError("--cube-steps requires a trusted local library and no --matrix-member")
    try:
        matrix.workload_name(args)
    except ValueError as exc:
        raise ValueError("--cube-steps requires the isolated TP8 C,C,A,C step workload") from exc
    args.cube_steps = args.cube_steps.resolve(strict=True)
    tools = Path(__file__).parent
    return {
        **matrix._sources(args),
        **{name: matrix._sha(tools / (name + ".py")) for name in EXTRA},
        "library": matrix._sha(args.cube_steps),
    }


def _sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _coverage(ranks, trace):
    spans = [len(e["ids"]) for e in trace["steps"]]
    extra = trace["extra_worker_steps"]
    if len(ranks) != 8 or trace["cube_steps"] != ranks[0] or type(extra) is not int or extra < 0:
        raise ValueError("Missing rank or inconsistent driver evidence")
    for item in ranks:
        sizes = item["spans"]
        if (
            item["sites"] != 190
            or sizes != ranks[0]["spans"]
            or sizes[: len(spans)] != spans
            or len(sizes) != len(spans) + extra
            or any(type(n) is not int or not 1 <= n <= 8 for n in sizes)
            or any(n > (2 if trace["metrics"] is not None else 1) for n in sizes[len(spans) :])
            or item["hc"] != ranks[0]["hc"]
            or not _sha256(item["weights"])
            or not _sha256(item["hc"])
        ):
            raise ValueError("Inconsistent Cube sites, target spans or replicated HC digests")
    return dict(spans=ranks[0]["spans"], hc=ranks[0]["hc"], weights=[item["weights"] for item in ranks])


def check_replies(replies, path):
    by_rank = dict(replies)
    if len(replies) != 8 or set(by_rank) != set(range(8)):
        raise ValueError("Expected exactly eight Cube step reports")
    ranks = [by_rank[i] for i in range(8)]
    _coverage(ranks, json.loads(path.read_text()))
    return ranks


def _check_runs(path, reports):
    if len(reports) != len(matrix.PROMPTS):
        raise ValueError("Expected four Cube step requests")
    coverage = [
        _coverage(ranks, json.loads((path / f"run-{i:03d}.json").read_text())) for i, ranks in enumerate(reports, 1)
    ]
    if any(c["weights"] != coverage[0]["weights"] or c["hc"] != coverage[0]["hc"] for c in coverage):
        raise ValueError("Cube source weights changed across requests")
    return coverage


def seal(args, sources, reports):
    if prepare(args) != sources:
        raise ValueError("Changed Cube diagnostic sources")
    path = args.trace_steps
    name = matrix.workload_name(args)
    coverage = _check_runs(path, reports)
    info = dict(
        version=1,
        diagnostic="cube-190",
        member=name,
        sources=sources,
        files=matrix._files(path, sealed=False),
        reports=reports,
    )
    with (path / MANIFEST).open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)
    print("CUBE_STEPS", name, json.dumps([c["spans"] for c in coverage]), flush=True)


def _member(path):
    files = matrix.FILES | {MANIFEST}
    if (
        path.is_symlink()
        or {p.name for p in path.iterdir()} != files
        or any((path / f).is_symlink() or not (path / f).is_file() for f in files)
    ):
        raise ValueError("Expected a diagnostic manifest and exactly four trace pairs")
    info = json.loads((path / MANIFEST).read_text())
    name, sources = info["member"], info["sources"]
    if (
        info["version"] != 1
        or info["diagnostic"] != "cube-190"
        or name not in matrix.MEMBERS
        or set(sources) != set(matrix.SOURCES) | set(EXTRA) | {"library"}
        or not all(map(_sha256, sources.values()))
        or info["files"] != {f: matrix._sha(path / f) for f in matrix.FILES}
    ):
        raise ValueError("Wrong Cube scope, sources or modified traces")
    coverage = _check_runs(path, info["reports"])
    runs, details = {}, {}
    for i, prompt in enumerate(matrix.PROMPTS, 1):
        f = path / f"run-{i:03d}.safetensors"
        run = matrix._load(f, prompt)
        key = f"{name}/{i}"
        meta = matrix._check_steps(json.loads(f.with_suffix(".json").read_text()), run, *matrix.MEMBERS[name])
        details[key] = dict(**meta, spans=coverage[i - 1]["spans"])
        runs[key] = run
    return name, sources, coverage[0]["weights"], runs, details


def audit(paths, cpu_c, cpu_a):
    if not 1 <= len(paths) <= 4:
        raise ValueError("Expected one to four diagnostic engine directories")
    runs = {"cpu/C": matrix._load(cpu_c, matrix.C), "cpu/A": matrix._load(cpu_a, matrix.A)}
    details, members = {}, []
    sources = weights = None
    for path in paths:
        name, current, shards, samples, rows = _member(path)
        if name in members or (members and (sources != current or weights != shards)):
            raise ValueError("Repeated member or inconsistent Cube sources or weight shards")
        sources, weights = current, shards
        members.append(name)
        runs.update(samples)
        details.update(rows)
    comparisons = ((group, left, right) for group, left, right in matrix._pairs() if left in runs and right in runs)
    pairs, summary = matrix._compare(runs, comparisons)
    return dict(
        diagnostic="cube-190",
        members=members,
        sources=sources,
        weights=weights,
        cpu_c=matrix._sha(cpu_c),
        cpu_a=matrix._sha(cpu_a),
        requests=details,
        projection_calls=190 * 8 * sum(len(r["spans"]) for r in details.values()),
        summary=summary,
        pairs=pairs,
    )


def main():
    from safetensors import SafetensorError

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="One or more trusted --cube-steps trace directories")
    parser.add_argument("--cpu-c", type=Path, required=True)
    parser.add_argument("--cpu-a", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report outside the input directories")
    args = parser.parse_args()
    try:
        if any(args.output.resolve().is_relative_to(p.resolve()) for p in args.paths):
            raise ValueError("Write the audit outside its inputs")
        report = audit(args.paths, args.cpu_c, args.cpu_a)
        text = json.dumps(report, indent=2, allow_nan=False)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    except (ValueError, KeyError, TypeError, IndexError, OSError, SafetensorError) as exc:
        parser.error(str(exc))
    summary = report["summary"]
    print("CUBE_STEP_AUDIT", json.dumps(summary))
    if summary["repeat"]["changed_pairs"] or any(row["flips"] for row in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
