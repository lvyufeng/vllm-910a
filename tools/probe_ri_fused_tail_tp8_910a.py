# SPDX-License-Identifier: Apache-2.0
"""Synthetic TP8 physical GDN page and native recurrence check, not model timing.

Use one standalone launcher with eight exclusively allocated 910As. No model,
expert library, HC library or vLLM worker is required.
"""

import argparse
import json
import math
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
    from . import probe_ri_joined_tp8_910a as tp8, probe_ri_pages_910a as pages, ri_fused_tail_910a as fused
    from .fast_worker_910a import _tail_paths
else:
    import probe_ri_joined_tp8_910a as tp8
    import probe_ri_pages_910a as pages
    import ri_fused_tail_910a as fused
    from fast_worker_910a import _tail_paths


_CASES = {
    f"{mode}_{layout}_{bits}": (mode == "mtp", layout == "ds", dtype)
    for mode in ("ar", "mtp")
    for layout in ("sd", "ds")
    for bits, dtype in ((16, torch.float16), (32, torch.float32))
}
_ERRORS = ("max_abs_raw", "max_abs_prefix")


def _expected(spec):
    rows = 12 if spec else 7
    return dict(
        calls=7,
        projections=7,
        verify_calls=7,
        rows=rows,
        sites=1,
        graphs=2 if spec else 1,
        remaps=5 if spec else 4,
        second_column=3 if spec else 0,
        prefills=1,
        prefill_rows=3,
        descriptors=3 if spec else 1,
        eager_segments=7,
        eager_rows=rows,
        replays=14,
        raw_checks=2 * rows,
        pool_checks=8,
        reference_sums=8,
    )


class _Projection:
    def __init__(self, rank, device, eager):
        generator = torch.Generator(device="cpu").manual_seed(910 + rank)
        self.weight = torch.randn(2048, 512, device="cpu", generator=generator).mul_(0.02).half().to(device)
        self.eager = eager
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        self.expected = self.eager(F.linear(x, self.weight))
        return self.expected, None


def _reference(gdn, driver, owner, operands, slots, resume, fresh):
    # Only this standalone synthetic oracle uses the module slot. The real
    # worker never sets it. Exercise the ordinary slot/window update code on
    # a disjoint page pool; keep prompt recurrence entirely unmodified.
    if gdn._fused_ssm is not None:
        raise RuntimeError("Unexpected GDN hook in synthetic reference")
    if not fresh:
        gdn._fused_ssm = driver.live._fuse
    try:
        return pages.forward(gdn, owner, operands, slots, resume, fresh=fresh)
    finally:
        gdn._fused_ssm = None


def _case(gdn, lib, driver, rank, device, reduce, eager, agree, spec, ds, dtype, **kwargs):
    raw, layer, expected, reference, inputs = pages._case(8, spec, ds, dtype, device, seed=6100 + rank)
    proj = layer.out_proj = _Projection(rank, device, eager)
    op = fused.FusedGdnTail(gdn, lib, True, reduce, agree, driver=driver, **kwargs)
    checked = 0
    with ExitStack() as stack:
        op.install(stack, [layer])
        for slots, resume, n in pages._schedule(spec):
            operands = inputs(n)
            errors = []
            try:
                target = _reference(gdn, driver, reference, operands, slots, resume, n == 3)
            except (RuntimeError, ValueError, driver.fused._Unsupported) as exc:
                errors.append(str(exc))
            fused._vote(agree, errors, "independent page reference")
            got = pages.forward(gdn, layer, operands, slots, resume, fresh=n == 3)
            out, bias = proj.forward(got.flatten(1))
            if bias is not None or not pages._bitwise_equal(out, proj.expected):
                errors.append("wrong projection handoff")
            if not pages._bitwise_equal(target, got) or not torch.isfinite(target.cpu()).all():
                errors.append("gated output")
            if not pages._bitwise_equal(expected, raw):
                errors.append("cache page or padding")
            fused._vote(agree, errors, "whole pool")
            checked += 1
        stats = dict(op.stats(), pool_checks=checked, reference_sums=proj.calls)
        _validate(stats, spec)
        if driver.live.stats()["fused_tokens"] != stats["rows"]:
            raise RuntimeError("Incomplete independent recurrence")
    if not op.closed or op.graphs or hasattr(layer, "_ri_gdn_tail_910a") or "forward" in vars(proj):
        raise RuntimeError("GDN probe cleanup incomplete")
    return stats


def _validate(stats, spec):
    expected = _expected(spec)
    if (
        not isinstance(stats, dict)
        or set(stats) != expected.keys() | set(_ERRORS)
        or any(type(stats[k]) is not int or stats[k] != v for k, v in expected.items())
        or any(
            type(stats[k]) not in (int, float)
            or not math.isfinite(stats[k])
            or not 0 <= stats[k] <= fused.native.MAX_ABS
            for k in _ERRORS
        )
    ):
        raise RuntimeError(f"Incomplete synthetic GDN tail: {stats}")


def _worker(rank, directory, args):
    results = {}
    with tp8.domains(rank, directory, args.home) as (device, reduce, agree):
        from vllm_ascend.attention import gdn_910a as gdn

        lib = pages.library(args.pages)
        driver = fused.load(gdn, args.gdn)
        for name, case in _CASES.items():
            # Each case has fresh controllers/counters but reuses the same
            # registered DSO. No RI command or page storage survives the case.
            current = fused.native.Driver(gdn, driver.fused, driver.eager.backend, driver.lib)
            results[name] = _case(gdn, lib, current, rank, device, reduce, tp8._eager, agree, *case)
        # Six votes per decode and two per whole-pool step, including prompt.
        # Only warm-up and recording submit private TP sums through Python.
        if agree.votes != len(_CASES) * (7 * 6 + 8 * 2) or reduce.calls != 5 + 2 * (4 + 8):
            raise RuntimeError("Unexpected fused tail votes or Python HCCL submissions")
    with (directory / f"rank-{rank}.json").open("x") as file:
        json.dump(dict(rank=rank, cases=results), file, allow_nan=False)


def _collect(directory):
    maxima = dict.fromkeys(_ERRORS, 0.0)
    for rank in range(8):
        data = json.loads((directory / f"rank-{rank}.json").read_bytes())
        if (
            set(data) != {"rank", "cases"}
            or type(data["rank"]) is not int
            or data["rank"] != rank
            or data["cases"].keys() != _CASES.keys()
        ):
            raise RuntimeError(f"Incomplete GDN tail report from rank {rank}")
        for name, stats in data["cases"].items():
            _validate(stats, _CASES[name][0])
            for k in maxima:
                maxima[k] = max(maxima[k], stats[k])
    totals = {key: sum(_expected(spec)[key] for spec, _, _ in _CASES.values()) for key in _expected(False)}
    return dict(world=8, cases=list(_CASES), sum_checks_per_rank=8, synthetic_per_rank=totals, **maxima)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", required=True, help="Trusted local page DMA library")
    parser.add_argument("--gdn", required=True, help="Trusted GDN library with TP8 recording ABI")
    args = parser.parse_args(argv)
    if any(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        parser.error("Use a single standalone launcher")
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != "0,1,2,3,4,5,6,7" or os.getenv("TASK_QUEUE_ENABLE") != "0":
        parser.error("Select 0,1,2,3,4,5,6,7 and set TASK_QUEUE_ENABLE=0")
    if not os.getenv("ASCEND_HOME_PATH") or not os.getenv("VLLM_910A_RUNTIME"):
        parser.error("Use run.sh and the selected CANN environment")
    try:
        args.home = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
        args.pages, args.gdn = _tail_paths((args.pages, args.gdn))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with tempfile.TemporaryDirectory(prefix="fused-tail-tp8-") as tmp:
        directory = Path(tmp)
        torch.multiprocessing.spawn(_worker, args=(directory, args), nprocs=8, join=True)
        result = _collect(directory)
    print("RI_FUSED_TAIL_TP8_OK", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
