# SPDX-License-Identifier: Apache-2.0
"""Check one fixed TP4/8 prompt expert grid on a single allocated 910A."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch

if __package__:
    from . import check_environment, probe_fused_moe_910a, probe_int8_moe
    from . import ri_int8_prompt_910a as prompt
    from .probe_graph_910a import _cases
else:
    import check_environment
    import probe_fused_moe_910a
    import probe_int8_moe
    import ri_int8_prompt_910a as prompt
    from probe_graph_910a import _cases


@torch.inference_mode()
def check_grid(op, tp=8):
    # The first recording must not depend on starting at full capacity.
    order = (3, 16, 1, 5, 2, 15, 4, 14, 6, 13, 7, 12, 8, 11, 9, 10, 16, 3)
    with ExitStack() as stack:
        routes = prompt.ri.DeviceRoutes(op.device, fixed_prompt=True)
        stack.callback(routes.close)
        reader = prompt.FixedPromptExpert(op, True, routes=routes, site=0, vote=lambda tag: tag is not None, tp=tp)
        stack.callback(reader.close)
        controls = {}
        for n in order:
            outputs = []
            for i, (x, ids, weights) in enumerate(_cases(n)):
                if i in (1, 2):
                    weights = weights.float() + 0.00013
                result = reader(x.to(op.device), weights.to(op.device), ids.to(op.device))
                if result.shape != (n, 2048) or result.dtype != torch.float16:
                    raise RuntimeError("Padded rows leaked into the expert result")
                outputs.append(result.cpu())
            equal = prompt.ri._bitwise_equal
            if not equal(outputs[0], outputs[-1]) or not equal(outputs[0], controls.setdefault(n, outputs[0])):
                raise RuntimeError("Failed to restore the same W8A8 prompt")
            if any(equal(a, b) for a, b in zip(outputs, outputs[1:])):
                raise RuntimeError("Expert did not follow route or activation changes")
        # Invalid routes go to the guard only; do not submit any more raw
        # kernels until a complete valid prompt has overwritten its inputs.
        before = routes.stats()
        x, ids, weights = _cases(3)[0]
        rejected = 0
        for field, invalid in ((0, -1), (0, 256), (1, float("nan")), (1, 65520.0), (1, -65520.0)):
            values = (ids.clone(), weights.float())
            values[field][-1, -1] = invalid
            try:
                routes.stage(values[0].to(op.device), values[1].to(op.device), True)
            except ValueError as exc:
                if "Invalid INT8 device route" not in str(exc):
                    raise
                rejected += 1
            else:
                raise RuntimeError("Accepted an invalid fixed-grid route")
        if routes.stats() != before or not equal(
            reader(x.to(op.device), weights.to(op.device), ids.to(op.device)), controls[3]
        ):
            raise RuntimeError("Invalid prompt contaminated the next replay")
        stats = dict(**reader.stats(), **reader.prompt_stats([reader]), **routes.stats(), rejected=rejected)
        if not (
            stats["graphs"] == stats["first_checks"] == stats["route_graphs"] == 3
            and stats["calls"] == stats["verify_calls"] == stats["route_checks"] == stats["route_audits"] == 91
            and stats["rows"] == stats["route_rows"] == 778
            and stats["prompt_replays"] == 81
            and stats["prompt_tail_checks"] == 71
            and stats["prompt_graphs"] == 1
            and stats["prompt_changes"] == 15
            and stats["fallbacks"] == 0
        ):
            raise RuntimeError(f"Incomplete fixed-grid coverage: {stats}")
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Generate one local shard on CPU")
    source.add_argument("--model", type=Path, help="Use target layer 0, rank 0 of a trusted local snapshot")
    parser.add_argument("--tp-size", type=int, choices=(4, 8), default=8, help="Shard geometry, not device count")
    parser.add_argument("--int8-moe", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0" or args.int8_moe.suffix != ".so" or not args.int8_moe.is_file():
        parser.error("Set TASK_QUEUE_ENABLE=0 and provide a trusted local W8A8 .so")
    if args.model is not None and not (args.model / "model.safetensors.index.json").is_file():
        parser.error("Expected a local model with a safetensors index")
    check_environment.check(device=True)
    import torch_npu

    if torch_npu.npu.get_soc_version() != 102 or torch.npu.device_count() != 1:
        parser.error("Select one allocated Ascend 910A")
    torch.npu.set_device(0)
    shard = (
        probe_fused_moe_910a.synthetic_shard(args.tp_size, torch.Generator(device="cpu").manual_seed(918))
        if args.synthetic
        else probe_int8_moe.load_shard(args.model, 0, args.tp_size, 0)
    )
    op = probe_int8_moe.Int8Experts(*shard, args.int8_moe, "npu:0")
    del shard
    result = dict(synthetic=args.synthetic, tp=args.tp_size, rank=0, **check_grid(op, args.tp_size))
    print("RI_INT8_PROMPT_OK", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
