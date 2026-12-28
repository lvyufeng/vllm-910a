# SPDX-License-Identifier: Apache-2.0
"""Cross-check repeated TP8 Cube prefill reports on CPU, without model weights."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

if __package__:
    from .qwen4_drift import summarize_ranks
else:
    from qwen4_drift import summarize_ranks


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("Expected a 16-byte hexadecimal digest")
    return value


def _rows(items, reference):
    rows = {item["name"]: item for item in items}
    if len(rows) != len(items) or (reference is not None and list(rows) != list(reference)):
        raise ValueError("Missing, duplicated or reordered boundaries")
    for name, item in rows.items():
        digest = _digest(item["digest"])
        shape = item["shape"]
        if not shape or any(type(x) is not int or x < 1 for x in shape):
            raise ValueError(f"Invalid shape at {name}")
        if reference is None:
            if "changed" in item:
                raise ValueError("Unexpected difference in the first request")
            continue
        ref = reference[name]
        if (
            item["baseline_digest"] != ref["digest"]
            or shape != ref["shape"]
            or item["dtype"] != ref["dtype"]
            or (digest != ref["digest"]) != ("changed" in item)
        ):
            raise ValueError(f"Invalid first-request reference at {name}")
        # A changed digest can denote signed zero alone. Count these separately.
        changed = item.get("changed", 0)
        if type(changed) is not int or not 0 <= changed <= math.prod(shape):
            raise ValueError(f"Invalid changed element count at {name}")
        if changed and not 0 < item["max_abs"] < math.inf:
            raise ValueError(f"Invalid difference at {name}")
    return rows


def _operands(rows, key, chunk, n):
    idx, branch = key.split(".")
    tag = f"{chunk}.layer.{idx}."

    def tensor(name, width):
        item = rows[tag + name]
        if item["shape"] != [n, width] or item["dtype"] != "torch.float16":
            raise ValueError(f"Invalid projection operand at {tag}{name}")
        return item["digest"]

    if branch in ("attn", "mlp"):
        hc = f"hc.{branch}."
        return tensor(hc + "norm", 8192), (tensor(hc + "down", 256), tensor(hc + "inject", 4))
    if branch == "shared":
        return tensor("shared.input", 2048), (tensor("shared.gate_up", 128),)
    if branch == "ba":
        return tensor("attn.input", 2048), (tensor("in_proj_ba", 8),)
    output = "qkv_proj" if int(idx) % 4 == 3 else "in_proj_qkvz"
    return tensor("attn.input", 2048), (tensor(output, 1536),)


def _check_history(rows, first, chunks, rank):
    for i, n in enumerate(chunks):
        for name, shape in (("input_ids", [n]), ("positions", [3, n])):
            key = f"{i}.{name}"
            if rows[key]["shape"] != shape or rows[key]["digest"] != first[key]["digest"]:
                raise ValueError(f"Different prompt or positions at {key}")
        for layer in range(40):
            for name, width in (("attn.core", 512), ("experts.ids", 8), ("residual", 8192), ("injection", 4)):
                key = f"{i}.layer.{layer}.{name}"
                if rows[key]["shape"] != [n, width]:
                    raise ValueError(f"Incomplete target boundary at {key}")
    last = len(chunks) - 1
    if rows[f"{last}.head.input"]["shape"] != [1, 2048] or (
        not rank and rows[f"{last}.head.logits"]["shape"] != [1, 248320]
    ):
        raise ValueError("Expected last-row hidden state and driver scores")


def audit(root, layers=4, ba=False):
    """One directory is one engine, one prompt, one chunk schedule and one control scope."""
    runs = sorted(root.iterdir())
    if not 2 <= len(runs) <= 4 or any(
        d.is_symlink() or not d.is_dir() or d.name != f"run-{i:03d}" for i, d in enumerate(runs, 1)
    ):
        raise ValueError("Expected 2..4 consecutive prefill directories starting at run-001")
    baseline, weights, outputs = {}, {}, {}
    counts, maximum = Counter(), {}
    summaries = []
    seen = Counter()
    for trial, folder in enumerate(runs):
        paths = [folder / f"rank-{rank}.json" for rank in range(8)]
        if set(folder.iterdir()) != set(paths) or any(p.is_symlink() or not p.is_file() for p in paths):
            raise ValueError(f"Expected exactly eight rank reports in {folder}")
        summary = summarize_ranks(folder, 8, baseline=trial == 0, cube=True, cube_layers=layers, cube_ba=ba)
        chunks = summary["chunks"]
        if any(type(n) is not int for n in chunks) or (trial and chunks != summaries[0]["chunks"]):
            raise ValueError("Inconsistent prefill schedule")
        byte_changes = set()
        for rank, path in enumerate(paths):
            report = json.loads(path.read_text())
            rows = _rows(report["rows"], baseline.get(rank))
            baseline.setdefault(rank, rows)
            byte_changes.update(k for k, v in rows.items() if "changed" in v)
            _check_history(rows, baseline[0], chunks, rank)
            for key, stats in report["cube"].items():
                source = _digest(stats["source"])
                if weights.setdefault((rank, key), source) != source:
                    raise ValueError(f"Different weights on rank {rank} at {key}")
                family = key.split(".")[1]
                maximum[family] = max(maximum.get(family, 0), *stats["max_abs_to_fp64"])
                for i, n in enumerate(chunks):
                    x, y = _operands(rows, key, i, n)
                    identity = (key, source, n, x)
                    if outputs.setdefault(identity, y) != y:
                        raise ValueError(f"Same input and weights produced different output at {key}, rank {rank}")
                    seen[identity] += 1
                    counts[family] += 1
        summaries.append(dict(**summary, byte_changed_sites=len(byte_changes)))
    return dict(
        calls=sum(counts.values()),
        calls_by_family=dict(counts),
        max_abs_to_fp64=maximum,
        distinct_inputs=len(seen),
        repeated_inputs=sum(v > 1 for v in seen.values()),
        runs=summaries,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One trusted --trace-prefill directory")
    parser.add_argument("--cube-layers", type=int, choices=(4, 40), default=4)
    parser.add_argument("--cube-ba", action="store_true")
    args = parser.parse_args()
    try:
        report = audit(args.root, args.cube_layers, args.cube_ba)
        print(json.dumps(report, allow_nan=False))
    except (TypeError, ValueError, KeyError, IndexError, OSError) as exc:
        parser.error(str(exc))
    if any(run["byte_changed_sites"] or run["first_rank_disagreement"] for run in report["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
