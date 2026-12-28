#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build one Qwen4 TBE masked flash-attention object for Ascend 910A.

The reference source is NOT vendored here.  Pass the directory containing
``flash_attention/`` (``flash_attention.ops.flash_attention.flash_attention_fwd``)
on the command line; ``tbe.common.platform`` comes from the installed CANN
package.  Nothing is downloaded from the network.

Example::

    python native/masked_fa/build_kernel.py --heads 2 \\
        --ref-pkg /path/to/trusted_tbe_ref --out-dir build/masked_fa

The build runs in a private temporary directory and atomically publishes
``<out-dir>/<key>.o`` and ``<out-dir>/<key>.json`` -- the same flat directory
layout ``MaskedFA(<out-dir>, heads, device)`` reads.  Existing files are never
deleted; without ``--force`` a valid existing pair is reused.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

FA_NQ = 16
FA_N = 512
FA_D = 256
FA_BR = 16
FA_BC = 512
SUPPORTED_HEADS = (2, 4)


class BuildSourceError(RuntimeError):
    """The trusted local TBE reference source is missing or unusable."""


def kernel_key(heads: int, masked: bool = True) -> str:
    if not masked:
        raise ValueError("only the masked kernel is supported by this tool")
    return f"qwen4_fa_b1_h{int(heads)}_nq{FA_NQ}_n{FA_N}_d{FA_D}_br{FA_BR}_bc{FA_BC}_mask"


def _validate_ref(ref_pkg: Path) -> Path:
    if not str(ref_pkg).strip():
        raise BuildSourceError(
            "no TBE reference directory given; pass --ref-pkg /path/to/trusted_tbe (or set FA910A_REF_PKG)"
        )
    ref = Path(ref_pkg).expanduser()
    if not ref.exists():
        raise BuildSourceError(
            f"TBE reference directory not found: {ref}. Pass the local trusted "
            "TBE source directory with --ref-pkg (or environment FA910A_REF_PKG)."
        )
    if not ref.is_dir():
        raise BuildSourceError(f"TBE reference path is not a directory: {ref}")
    expected = {
        "flash_attention/ops/flash_attention/flash_attention_fwd.py": "flash_attention package",
        "flash_attention/ops/flash_attention/tiling_strategy/strategy.py": "flash_attention package",
    }
    missing = [rel for rel in expected if not (ref / rel).is_file()]
    if missing:
        raise BuildSourceError(
            f"TBE reference directory {ref} is missing required sources: "
            + ", ".join(missing)
            + ". Point --ref-pkg at the directory that contains flash_attention/ "
            "(tbe.common.platform comes from the installed CANN package)."
        )
    return ref.resolve()


def build_kernel(
    heads: int,
    out_dir: Path | str,
    ref_pkg: Path | str,
    *,
    br: int = FA_BR,
    bc: int = FA_BC,
    nq: int = FA_NQ,
    n: int = FA_N,
    d: int = FA_D,
    masked: bool = True,
    force: bool = False,
) -> tuple[Path, Path]:
    """Compile one masked TBE kernel and return ``(object_path, meta_path)``.

    ``ref_pkg`` must already be extracted on this host; this function never
    fetches code.  ``tbe`` is imported from the front of ``sys.path``; the
    caller is expected to run this as a separate process (the CLI entry).
    """
    heads = int(heads)
    if heads not in SUPPORTED_HEADS:
        raise ValueError(f"heads must be one of {SUPPORTED_HEADS}, got {heads}")
    if not masked:
        raise ValueError("only masked kernels are supported")
    if (nq, n, d, br, bc) != (FA_NQ, FA_N, FA_D, FA_BR, FA_BC):
        raise ValueError(
            f"unsupported kernel layout: nq={nq} n={n} d={d} br={br} bc={bc}; "
            f"expected {FA_NQ}/{FA_N}/{FA_D}/{FA_BR}/{FA_BC}"
        )
    ref = _validate_ref(ref_pkg)
    out = Path(out_dir).expanduser().resolve()
    key = kernel_key(heads, masked=True)
    obj = out / (key + ".o")
    meta_path = out / (key + ".json")
    if not force and obj.is_file() and obj.stat().st_size and meta_path.is_file():
        load_meta(meta_path, expected_name=key)
        print(f"cached {obj}")
        return obj, meta_path
    try:
        import tbe.common.platform as plat
    except ImportError as exc:
        raise BuildSourceError(
            "tbe.common.platform is not importable; source the CANN set_env.sh so "
            "the CANN Python package providing tbe is on PYTHONPATH"
        ) from exc
    out.mkdir(parents=True, exist_ok=True)
    # Only the flash_attention sources come from the explicit reference
    # directory; tbe.common.platform comes from the CANN installation.
    sys.path.insert(0, str(ref))
    plat.set_current_compile_soc_info("Ascend910A")
    try:
        from flash_attention.ops.flash_attention.flash_attention_fwd import (
            FlashAttentionFwd,
        )
        from flash_attention.ops.flash_attention.tiling_strategy.strategy import (
            TilingStrategy,
        )
    except ImportError as exc:
        raise BuildSourceError(
            f"cannot import flash_attention from {ref}: {exc}. "
            "Point --ref-pkg at the directory containing flash_attention/."
        ) from exc

    os.environ["FA_BR"] = str(br)
    os.environ["FA_BC"] = str(bc)
    q_nz = [1, heads, d // 16, nq // 16, 16, 16]
    kv_nz = [1, heads, d // 16, n // 16, 16, 16]

    def desc(nz, ori):
        return {"shape": list(nz), "ori_shape": list(ori), "dtype": "float16", "format": "NZ"}

    # [N/16, Nq, 16] query-major mask blocks; values 0 = keep, 1 = mask.
    attn_mask = {
        "shape": [1, n // 16, nq, 16],
        "ori_shape": [1, nq, n],
        "dtype": "float16",
        "format": "ND",
    }
    prev = os.getcwd()
    try:
        with tempfile.TemporaryDirectory(prefix="qwen4_fa_build_", dir=out) as work_str:
            work = Path(work_str)
            os.chdir(work)
            try:
                inst = FlashAttentionFwd(
                    q=desc(q_nz, [1, heads, nq, d]),
                    k=desc(kv_nz, [1, heads, n, d]),
                    v=desc(kv_nz, [1, heads, n, d]),
                    attn_mask=attn_mask,
                    dropout_mask=None,
                    alibi_mask=None,
                    tiling_stgy=TilingStrategy.from_strategy_name("sparse"),
                    kernel_name=key,
                    disable_debug=True,
                )
                inst.compute_process()
                src = work / "kernel_meta" / (key + ".o")
                meta_src = work / "kernel_meta" / (key + ".json")
                if not src.is_file() or not src.stat().st_size or not meta_src.is_file():
                    raise RuntimeError(f"TBE build did not produce {src} and {meta_src}")
                load_meta(meta_src, expected_name=key)
                staged_obj = work / "publish.o"
                staged_meta = work / "publish.json"
                shutil.copyfile(src, staged_obj)
                shutil.copyfile(meta_src, staged_meta)
            finally:
                os.chdir(prev)
            obj.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_obj, obj)
            os.replace(staged_meta, meta_path)
    finally:
        try:
            os.chdir(prev)
        except OSError:
            pass
    meta = load_meta(meta_path, expected_name=key)
    print(f"built H={heads} blockDim={meta['blockDim']} -> {obj}")
    return obj, meta_path


def load_meta(path: Path | str, expected_name: str | None = None) -> dict:
    """Validate an object metadata JSON and return it."""
    with open(path) as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError(f"bad kernel metadata in {path}: not an object")
    name = meta.get("kernelName")
    if not isinstance(name, str) or not name:
        raise ValueError(f"bad kernel metadata in {path}: missing kernelName")
    if expected_name is not None and (
        name not in (expected_name, expected_name + "__kernel0")
        or meta.get("binFileName", expected_name) != expected_name
    ):
        raise ValueError(f"kernel metadata name {name!r} does not match {expected_name!r} in {path}")
    block = meta.get("blockDim")
    if type(block) is not int or not 1 <= block <= 32:
        raise ValueError(f"bad kernel metadata in {path}: invalid blockDim {block!r}")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--heads", type=int, required=True, choices=SUPPORTED_HEADS)
    ap.add_argument(
        "--ref-pkg",
        default=os.environ.get("FA910A_REF_PKG", ""),
        help="local directory containing the trusted TBE flash_attention source "
        "(also FA910A_REF_PKG); nothing is downloaded",
    )
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[2] / "build" / "masked_fa"),
        help="build output directory (default: build/masked_fa)",
    )
    ap.add_argument("--force", action="store_true", help="rebuild even if the object exists")
    args = ap.parse_args(argv)
    try:
        build_kernel(args.heads, Path(args.out_dir), args.ref_pkg, force=args.force)
    except (BuildSourceError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
