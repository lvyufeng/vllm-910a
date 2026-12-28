# SPDX-License-Identifier: Apache-2.0
"""Exercise W8A8 expert and vocabulary graphs on one real shard. Not a decoder."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch

if __package__:
    from . import probe_int8_head as vocab, probe_int8_moe as experts
    from .probe_graph_910a import VerifiedExpertReplay, _bitwise_equal, _cases
    from .ri_int8_910a import HeadReplay
else:
    import probe_int8_head as vocab
    import probe_int8_moe as experts
    from probe_graph_910a import VerifiedExpertReplay, _bitwise_equal, _cases
    from ri_int8_910a import HeadReplay


@torch.inference_mode()
def verify(model, head_lib, expert_lib, tp, device):
    w13, w2 = experts.load_shard(model, 0, tp, 0)
    op = experts.Int8Experts(w13, w2, expert_lib, device)
    del w13, w2
    head = vocab.Int8Head(vocab.load_shard(model, tp, 0), head_lib, device)
    with ExitStack() as stack:
        routes = stack.enter_context(VerifiedExpertReplay(op))
        logits = HeadReplay(head, verify=True)
        stack.callback(logits.close)
        controls = {}
        for n in (1, 2, 5):
            outputs = []
            for x, ids, weights in _cases(n):
                routed = routes(x.to(device), weights.to(device), ids.to(device))
                # Synthetic connection between two real weight shards, not
                # an approximation to the intervening distributed model.
                scores = logits(routed).cpu()
                if scores.shape != (n, 248320 // tp) or scores.dtype != torch.float32:
                    raise AssertionError("Unexpected local vocabulary layout")
                outputs.append(scores)
            if not _bitwise_equal(outputs[0], outputs[-1]) or any(
                _bitwise_equal(a, b) for a, b in zip(outputs, outputs[1:])
            ):
                raise AssertionError("Local scores did not follow routing and activation controls")
            controls[n] = outputs[0]
        for n in (2, 1):
            x, ids, weights = _cases(n)[0]
            scores = logits(routes(x.to(device), weights.to(device), ids.to(device)))
            if not _bitwise_equal(scores, controls[n]):
                raise AssertionError("Scores changed across graph shapes")
        hs, ms = logits.stats(), routes.stats()
        if (
            hs != dict(calls=17, rows=43, verify_calls=17, shapes=[1, 2, 5])
            or ms["replays"] != 17
            or ms["rows"] != 43
            or ms["graphs"] != 3
            or not ms["route_changes"]
        ):
            raise RuntimeError(f"Incomplete INT8 controls: {hs}, {ms}")
        return dict(tp=tp, rank=0, layer=0, expert=ms, head=hs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--int8-head", type=Path, required=True)
    parser.add_argument("--int8-moe", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("Set TASK_QUEUE_ENABLE=0 before starting the probe")
    from check_environment import check

    check(device=True)
    import torch_npu

    if torch_npu.npu.get_soc_version() != 102 or torch.npu.device_count() != 1:
        parser.error("select one allocated Ascend 910A")
    torch.npu.set_device(0)
    for tp in (8, 4):
        result = verify(args.model, args.int8_head, args.int8_moe, tp, torch.device("npu:0"))
        print("RI_INT8_OK", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
