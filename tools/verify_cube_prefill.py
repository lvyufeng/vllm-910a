# SPDX-License-Identifier: Apache-2.0
"""Cross-check repeated TP8 Cube prefill reports on CPU, without model weights."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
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


def _check_decode(report, rows, gates, variants):
    import hashlib
    import struct

    def check(name, shape, dtype):
        row = rows[name]
        if row["shape"] != shape or row["dtype"] != "torch." + dtype:
            raise ValueError(f"Unexpected first decode layout at {name}")
        return row["digest"]

    def handoff(layer, field, shape, dtype):
        # Each report is for one rank. GDN is sharded; compare only that
        # rank's writes and reads, never the values from different ranks.
        name = f"layer.{layer}.{field}"
        if f"0.{name}_in" in rows:
            raise ValueError(f"Unexpected initial history at {name}")
        saved = check(f"0.{name}_out", shape, dtype)
        current = check(f"1.{name}_in", shape, dtype)
        check(f"1.{name}_out", shape, dtype)
        if current != saved:
            raise ValueError(f"Discontinuous state at {name}")

    handoff(1, "ple.state", [9, 8192], "float16")
    for layer in range(40):
        if layer % 4 != 3:
            handoff(layer, "gdn.conv", [3, 1024], "float16")
            handoff(layer, "gdn.state", [4, 128, 128], "float32")

    first = report["decode"]["tokens"][0]
    for i, ids in enumerate(([760, 6511, 314, 9338, 369], [first])):
        n = len(ids)
        positions = list(range(5 * i, 5 * i + n)) * 3
        check(f"{i}.input_ids", [n], "int32")
        check(f"{i}.positions", [3, n], "int64")
        for name, fmt, values in (("input_ids", "i", ids), ("positions", "q", positions)):
            raw = struct.pack("<" + fmt * len(values), *values)
            if rows[f"{i}.{name}"]["digest"] != hashlib.blake2b(raw, digest_size=16).hexdigest():
                raise ValueError(f"Unexpected first decode {name}")
        for name, width in (
            ("input", 8192),
            ("embedding", 2048),
            ("kv_input", 2048),
            ("kv", 10240),
            ("gate", 8192),
            ("conv_input", 8192),
            ("output", 8192),
        ):
            check(f"{i}.layer.1.ple.{name}", [n, width], "float16")
        check(f"{i}.head.input", [1, 2048], "float16")
        if not report["rank"]:
            check(f"{i}.head.logits", [1, 248320], "float16")
        for layer in range(40):
            tag = f"{i}.layer.{layer}."
            source = _digest(report["decode"]["gate_sources"][str(layer)])
            if gates.setdefault(layer, source) != source:
                raise ValueError(f"Different gate weights at layer {layer}")
            x = check(tag + "gate.input", [n, 2048], "float16")
            raw = check(tag + "gate.raw", [n, 256], "float16")
            check(tag + "router.logits", [n, 256], "float32")
            check(tag + "experts.ids", [n, 8], "int32")
            check(tag + "experts.weights", [n, 8], "float32")
            check(tag + "experts.cast", [n, 8], "float16")
            variants[(tag, source, x)].add(raw)


def audit(root, layers=4, ba=False, first_decode=False):
    """One directory is one engine, one prompt, one chunk schedule and one control scope."""
    runs = sorted(root.iterdir())
    if not 2 <= len(runs) <= 4 or any(
        d.is_symlink() or not d.is_dir() or d.name != f"run-{i:03d}" for i, d in enumerate(runs, 1)
    ):
        raise ValueError("Expected 2..4 consecutive prefill directories starting at run-001")
    baseline, weights, outputs = {}, {}, {}
    counts, maximum = Counter(), {}
    gates, variants = {}, defaultdict(set)
    summaries = []
    seen = Counter()
    for trial, folder in enumerate(runs):
        paths = [folder / f"rank-{rank}.json" for rank in range(8)]
        if set(folder.iterdir()) != set(paths) or any(p.is_symlink() or not p.is_file() for p in paths):
            raise ValueError(f"Expected exactly eight rank reports in {folder}")
        summary = summarize_ranks(
            folder, 8, baseline=trial == 0, cube=True, cube_layers=layers, cube_ba=ba, first_decode=first_decode
        )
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
            if first_decode:
                _check_decode(report, rows, gates, variants)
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
    extra = {}
    if first_decode:
        extra = dict(
            gate_conditions=len(variants),
            gate_variations=[
                dict(site=tag, input_digest=x, outputs=len(v)) for (tag, _, x), v in variants.items() if len(v) > 1
            ],
        )
    return dict(
        **extra,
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
    parser.add_argument("--first-decode", action="store_true", help="Require both predictions and GDN/PLE handoffs")
    args = parser.parse_args()
    try:
        report = audit(args.root, args.cube_layers, args.cube_ba, args.first_decode)
        print(json.dumps(report, allow_nan=False))
    except (TypeError, ValueError, KeyError, IndexError, OSError) as exc:
        parser.error(str(exc))
    if any(run["byte_changed_sites"] or run["first_rank_disagreement"] for run in report["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
