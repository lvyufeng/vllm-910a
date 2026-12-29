# SPDX-License-Identifier: Apache-2.0
"""Concise 910A device check for the optional fused HyperConnection kernels.

Run on an allocated single 910A after building ``native/fused_hc``:

    ./run.sh tools/probe_fused_hc_910a.py --library "$PWD/build/fused_hc/lib910a_hc.so"

The probe installs the DSO with ``verify=True``, calls the four hooked HC
operations on the same inputs for several row counts and repeats, and reports
the actual fused launch counts, same-input verification errors and per-output
digests.  It does not start an engine or claim a speedup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from types import SimpleNamespace

import torch


def _modules():
    from vllm_ascend.models.qwen4_exp import fused_hc_910a, hc_910a

    return fused_hc_910a, hc_910a


def make_case(rows, hc_count=4, hidden=2048, lowrank=256, seed=910):
    """Build CPU FP16 HC operands with the 0.36 merged-down and padded layout."""
    if not 1 <= int(rows) <= 128:
        raise ValueError("rows must be in [1, 128]")
    if hc_count != 4 or hidden not in (256, 512, 1024, 2048):
        raise ValueError("expected four HC groups with width 256, 512, 1024 or 2048")
    if int(lowrank) < 1:
        raise ValueError("lowrank must be positive")
    rows, hc_count, hidden, lowrank = map(int, (rows, hc_count, hidden, lowrank))
    pad = (-(lowrank + hc_count)) % 16
    generator = torch.Generator().manual_seed(seed)
    merged = (torch.randn(rows, lowrank + hc_count + pad, generator=generator) * 0.5).half()
    return {
        "hidden": (torch.randn(rows, hc_count * hidden, generator=generator) * 0.5).half(),
        "block": (torch.randn(rows, hidden, generator=generator) * 0.5).half(),
        "merged": merged,
        "lowrank": lowrank,
        "hc_count": hc_count,
        "weight": (torch.randn(hc_count * hidden, generator=generator) * 0.1).half(),
        "gate": (torch.randn(rows, hc_count * hidden, generator=generator) * 0.5).half(),
        "pad": pad,
    }


def _digest(tensor):
    return hashlib.blake2b(tensor.detach().cpu().contiguous().view(torch.uint8).numpy(), digest_size=16).hexdigest()


def _to_device(case, device):
    merged = case["merged"].to(device)
    lowrank, hc_count = case["lowrank"], case["hc_count"]
    injection = merged[:, lowrank : lowrank + hc_count]
    return {
        "hidden": case["hidden"].to(device),
        "block": case["block"].to(device),
        "injection": injection,
        "weight": case["weight"].to(device),
        "gate": case["gate"].to(device),
        "hc_count": hc_count,
    }


def run_rows(fused, hc, rows, device, repeats, eps=1e-6):
    case = _to_device(make_case(rows, seed=900 + rows), device)
    hidden, block, injection = case["hidden"], case["block"], case["injection"]
    weight, gate, hc_count = case["weight"], case["gate"], case["hc_count"]
    before = fused.stats()
    results = []
    with torch.inference_mode():
        for _ in range(repeats):
            combined, normalized = hc.hc_combine_norm(hidden, block, injection, weight, eps, hc_count)
            norm_only = hc.grouped_gemma_rmsnorm(hidden, weight, eps, hc_count)
            combined_only = hc.hc_combine(hidden, block, injection, hc_count)
            mixed = hc.hc_gate_mix(normalized, gate, hc_count)
            results.append((combined, normalized, norm_only, combined_only, mixed))
        torch.npu.synchronize()
    after = fused.stats()
    names = ("combined", "normalized", "norm_only", "combined_only", "mixed")
    variants = {name: len({_digest(run[i]) for run in results}) for i, name in enumerate(names)}
    report = {
        "rows": rows,
        "repeats": repeats,
        "calls": after["calls"] - before["calls"],
        "expected_calls": 4 * repeats,
        "verify_calls": after["verify_calls"] - before["verify_calls"],
        "verify_mismatches": after["verify_mismatches"] - before["verify_mismatches"],
        "max_abs_error": after["max_abs_error"],
        "max_rel_error": after["max_rel_error"],
        "variants": variants,
        "digests": {name: _digest(run) for name, run in zip(names, results[0])},
    }
    if report["calls"] != report["expected_calls"]:
        raise AssertionError(f"unexpected fused launch count at {rows} rows: {report}")
    if report["verify_calls"] != report["expected_calls"] or report["verify_mismatches"]:
        raise AssertionError(f"verification failed at {rows} rows: {report}")
    if any(count != 1 for count in variants.values()):
        raise AssertionError(f"non-repeatable fused HC outputs at {rows} rows: {variants}")
    return report


def check_stream(fused, hc, library, device, rows, repeats):
    """Queue changing inputs and dependent outputs, then compare after one fence."""
    # Stage sources up front so no host-side reads, digest computation or
    # per-call verification can hide ordering bugs in the hot sequence.
    cases = [_to_device(make_case(n, seed=700 + i), device) for i, n in enumerate(rows * repeats)]

    def run(case):
        hidden, block, injection = case["hidden"], case["block"], case["injection"]
        weight, gate = case["weight"], case["gate"]
        combined, normalized = hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
        mixed = hc.hc_gate_mix(normalized, gate, 4)
        joined = hc.hc_combine(combined, mixed, injection, 4)
        final = hc.grouped_gemma_rmsnorm(joined, weight, 1e-6, 4)
        return combined, normalized, mixed, joined, final

    with torch.inference_mode():
        fused.install(library, verify=False)
        try:
            expected = [run(case) for case in cases]
            torch.npu.synchronize()
            baseline = fused.stats()
        finally:
            fused.uninstall()
        fused.install(library, verify=False, sync=False, single_stream=True)
        try:
            for case in cases[: len(rows)]:
                run(case)  # first-use validation of each operation and shape
            before = fused.stats()
            actual = [run(case) for case in cases]
        finally:
            after = fused.uninstall()  # fence even if a launch failed
    calls = len(cases) * 4
    if (
        baseline["calls"] != calls
        or not baseline["sync"]
        or baseline["fallbacks"]
        or after["calls"] - before["calls"] != calls
        or after["fallbacks"]
        or after["sync"]
        or after["stream_checks"] != before["stream_checks"]
        or not after["single_stream"]
        or after["stream_checks"] != 4 * len(set(rows))
    ):
        raise RuntimeError("Incomplete HC stream comparison")
    for i, (want, got) in enumerate(zip(expected, actual, strict=True)):
        for index, (a, b) in enumerate(zip(want, got, strict=True)):
            a, b = a.cpu(), b.cpu()
            if not torch.isfinite(a).all() or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise AssertionError(f"Single-stream HC differs at case {i} output {index}")
    return dict(calls=calls, shapes=after["stream_shapes"], outputs=len(cases) * 5)


@torch.inference_mode()
def check_bridge(fused, hc, library, device):
    """Exercise both descriptor lifetimes and changing inputs without a TP group."""
    if __package__:
        from .ri_fused_bridge_910a import FusedRegion, runtimes
        from .ri_decode_910a import _record
    else:
        from ri_fused_bridge_910a import FusedRegion, runtimes
        from ri_decode_910a import _record

    _, oracle = runtimes(fused, library, True)
    graphs = {}
    schedule = (1, 2, 2, 1, 2, 1)
    with ExitStack() as stack:
        for step, n in enumerate(schedule):
            case = _to_device(make_case(n, seed=600 + step), device)
            shard, hidden, injection = case["block"], case["hidden"], case["injection"]
            if n not in graphs:
                receiver = SimpleNamespace(
                    hc_norm=SimpleNamespace(weight=case["weight"]),
                    config=SimpleNamespace(rms_norm_eps=1e-6),
                    hc_count=4,
                )
                # Substitute a local multiply for HCCL only in this single-card probe.
                region = FusedRegion(hc, lambda x: x * 2, receiver, shard, oracle=oracle)
                region.stage(receiver, shard, hidden, injection)
                replay = stack.enter_context(_record(region))
                graphs[n] = region, receiver, replay
            else:
                region, receiver, replay = graphs[n]
                region.stage(receiver, shard, hidden, injection)
            region.checked(
                replay, lambda x, *_: x.mul_(2), lambda errors: errors, shard, None, False, hidden, injection
            )
    stats = oracle.stats()
    if stats["calls"] != len(schedule) or stats["verify_calls"] != len(schedule) or stats["fallbacks"]:
        raise RuntimeError("Incomplete native HC bridge checks")
    return dict(graphs=len(graphs), checks=len(schedule), rows=sum(schedule), max_abs=stats["max_abs_error"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, help="Locally built, trusted lib910a_hc.so")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 2, 5, 8, 16, 64, 128])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check-stream", action="store_true", help="Also compare chained single-stream launches")
    parser.add_argument("--check-bridge", action="store_true", help="Check one- and two-row recorded HC kernels")
    args = parser.parse_args(argv)
    if any(not 1 <= n <= 128 for n in args.rows) or not 1 <= args.repeats <= 32:
        parser.error("require rows in [1, 128] and repeats in [1, 32]")

    from check_environment import check

    check(device=True)
    import torch_npu

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("select one allocated Ascend 910A")
    torch.npu.set_device(0)
    fused, hc = _modules()
    stats = fused.install(args.library, verify=True)
    if not stats["installed"]:
        raise RuntimeError(f"fused HC installation did not activate: {stats}")
    device = torch.device("npu:0")
    try:
        for rows in args.rows:
            report = run_rows(fused, hc, rows, device, args.repeats)
            print("FUSED_HC_CASE", json.dumps(report, allow_nan=False), flush=True)
        final = fused.stats()
        print("FUSED_HC_OK", json.dumps(final, allow_nan=False), flush=True)
    finally:
        fused.uninstall()
    if args.check_stream:
        report = check_stream(fused, hc, args.library, device, args.rows, args.repeats)
        print("HC_STREAM_OK", json.dumps(report, allow_nan=False), flush=True)
    if args.check_bridge:
        report = check_bridge(fused, hc, args.library, device)
        print("HC_BRIDGE_OK", json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
