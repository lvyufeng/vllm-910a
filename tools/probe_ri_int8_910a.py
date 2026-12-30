# SPDX-License-Identifier: Apache-2.0
"""Exercise W8A8 expert and vocabulary graphs on one real shard. Not a decoder."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch

if __package__:
    from . import probe_int8_head as vocab, probe_int8_moe as experts
    from .probe_graph_910a import VerifiedExpertReplay, _bitwise_equal, _cases
    from .ri_int8_910a import DeviceRoutes, ExpertReplay, HeadReplay
else:
    import probe_int8_head as vocab
    import probe_int8_moe as experts
    from probe_graph_910a import VerifiedExpertReplay, _bitwise_equal, _cases
    from ri_int8_910a import DeviceRoutes, ExpertReplay, HeadReplay


def check_routes(op):
    """Only give invalid inputs to the route guard, never to a raw kernel."""
    with ExitStack() as stack:
        guard = DeviceRoutes(op.device)
        stack.callback(guard.close)
        graph = ExpertReplay(op, verify=True, routes=guard)
        stack.callback(graph.close)
        rejected = 0
        for n in (1, 2, 3, 5, 16):
            outputs = []
            for j, (x, ids, weights) in enumerate(_cases(n)):
                if j % 2:
                    weights = weights.float()
                outputs.append(graph(x.to(op.device), weights.to(op.device), ids.to(op.device)).cpu())
            if not _bitwise_equal(outputs[0], outputs[-1]) or any(
                _bitwise_equal(a, b) for a, b in zip(outputs, outputs[1:])
            ):
                raise RuntimeError("Expert replay did not follow changing device routes")
            before = guard.stats()
            for field, value in (
                ("id", -1),
                ("id", 256),
                ("weight", float("nan")),
                ("weight", float("inf")),
                ("weight", -65520.0),
                ("weight", 65536.0),
            ):
                bad_ids, bad_weights = ids.clone(), weights.float().clone()
                (bad_ids if field == "id" else bad_weights)[-1, -1] = value
                try:
                    guard.stage(bad_ids.to(op.device), bad_weights.to(op.device), False)
                except ValueError as exc:
                    if "Invalid INT8 device route" not in str(exc):
                        raise
                    rejected += 1
                else:
                    raise RuntimeError(f"Accepted an invalid route: {field} rows={n}")
            if before != guard.stats():
                raise RuntimeError("Rejected inputs were counted as successful checks")
            # Reuse the same buffers after a failed verdict.
            restored = graph(x.to(op.device), weights.to(op.device), ids.to(op.device))
            if not _bitwise_equal(restored, outputs[0]):
                raise RuntimeError("A rejected route leaked into the next valid replay")
        stats = guard.stats()
        if (
            stats != dict(route_checks=30, route_rows=162, route_graphs=5, route_audits=30)
            or graph.checked != graph.calls
            or graph.calls != 30
            or rejected != 30
        ):
            raise RuntimeError(f"Incomplete device route controls: {stats}")
        return dict(**stats, rejected=rejected, expert_checks=graph.checked)


def check_joined(op, hc_library):
    """Preflight the native task sequence, not HCCL or the distributed hooks."""
    return _check_joined(op, hc_library, None, lambda t: t * 2, lambda v, *_: v.mul_(2), lambda errors: errors)


def _check_joined(op, hc_library, rank, reduce, eager_sum, agree, *, comparison=None):
    """Use the same controls for the single-shard probe and the separate TP8 probe."""
    if __package__:
        from . import probe_fused_hc_910a as hc_probe, ri_decode_910a as decode, ri_joined_bridge_910a as joined
    else:
        import probe_fused_hc_910a as hc_probe
        import ri_decode_910a as decode
        import ri_joined_bridge_910a as joined

    if op.width != 64 or (comparison is not None and rank is None):
        raise ValueError("Use a TP8 expert shard for the joined bridge probe")
    fused, hc = hc_probe._modules()
    _, oracle = joined.native.runtimes(fused, hc_library, True)
    regions, samples = {}, {1: [], 2: []}
    with ExitStack() as stack:
        guard = DeviceRoutes(op.device)
        stack.callback(guard.close)
        reader = ExpertReplay(op, verify=True, routes=guard)
        stack.callback(reader.close)

        def run(graph, x, reference):
            n = len(x)
            # The final replay restores all inputs. HC inputs are replicated;
            # the synthetic shared contribution is different on each rank.
            step = len(samples[n]) % 4
            cpu = hc_probe.make_case(n, seed=910 + step)
            case = hc_probe._to_device(cpu, op.device)
            shared, hidden, injection = case["block"], case["hidden"], case["injection"]
            if rank is not None:
                shared = hc_probe.make_case(n, seed=2000 + rank * 10 + step)["block"].to(op.device)
            # Do not let the eager oracle silently share an offset/stride bug
            # with the recording. Only the input under test uses the view.
            start = cpu["lowrank"]
            dense = cpu["merged"][:, start : start + 4].clone(memory_format=torch.contiguous_format).to(op.device)
            first = n not in regions
            if first:
                receiver = SimpleNamespace(
                    hc_norm=SimpleNamespace(weight=case["weight"]),
                    config=SimpleNamespace(rms_norm_eps=1e-6),
                    hc_count=4,
                )
                region = joined.JoinedRegion(hc, reduce, receiver, shared, oracle=oracle, graph=graph)
            else:
                region, receiver, replay = regions[n]
            region.stage(receiver, shared, hidden, injection)
            if comparison is not None:
                comparison.before(region)
            if first:
                replay = stack.enter_context(decode._record(region))
                regions[n] = region, receiver, replay

            def vote(errors):
                if comparison is not None:
                    comparison.validate_inputs(region, errors)
                if dense.storage_offset() or not _bitwise_equal(region.inputs[2], dense):
                    errors.append("injection")
                if rank is not None:
                    local, total = region.local.cpu(), region.outputs[0].cpu()
                    if _bitwise_equal(local, total) or _bitwise_equal(local * 2, total):
                        errors.append("degenerate TP sum")
                return agree(errors)

            region.check_join(
                replay,
                lambda a, b, **kw: a + b,
                eager_sum,
                vote,
                shared,
                reference,
                hidden,
                dense,
            )
            samples[n].append(
                tuple(t.detach().to("cpu", copy=True) for t in (graph.out, region.local, *region.outputs))
            )
            if comparison is not None:
                comparison.check(stack, region, receiver, replay, samples[n][-1])
            return graph.out.clone()

        reader.join = run
        for pairs in zip(_cases(1), _cases(2), strict=True):
            for x, ids, weights in pairs:
                reader(x.to(op.device), weights.float().to(op.device), ids.to(op.device))
        for seq in samples.values():
            if any(not _bitwise_equal(a, b) for a, b in zip(seq[0], seq[-1], strict=True)) or any(
                _bitwise_equal(a[0], b[0]) for a, b in zip(seq, seq[1:])
            ):
                raise RuntimeError("Joined replay did not follow or restore its inputs")
        stats = oracle.stats()
        if (
            len(regions) != 2
            or reader.calls != 10
            or reader.checked != 10
            or reader.rows != 15
            or reader.fallbacks
            or guard.calls != 10
            or guard.audits != 10
            or guard.rows != 15
            or stats["verify_calls"] != 10
            or stats["fallbacks"]
        ):
            raise RuntimeError("Incomplete joined native checks")
        result = dict(graphs=2, checks=reader.checked, rows=reader.rows, max_abs=stats["max_abs_error"])
        if comparison is not None:
            result["timings"] = comparison.measure()
        return result


@torch.inference_mode()
def verify(model, head_lib, expert_lib, tp, device, *, device_routes=False, joined_hc=None):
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
        result = dict(tp=tp, rank=0, layer=0, expert=ms, head=hs)
    if device_routes:
        result["device_routes"] = check_routes(op)
    if joined_hc is not None and tp == 8:
        result["joined"] = check_joined(op, joined_hc)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--int8-head", type=Path, required=True)
    parser.add_argument("--int8-moe", type=Path, required=True)
    parser.add_argument(
        "--check-device-routes",
        action="store_true",
        help="Also test guarded device routes and invalid input rejection",
    )
    parser.add_argument(
        "--check-joined-hc", type=Path, metavar="HC_DSO", help="Also test a TP8 shard with a v2 HC library"
    )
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
        result = verify(
            args.model,
            args.int8_head,
            args.int8_moe,
            tp,
            torch.device("npu:0"),
            device_routes=args.check_device_routes or args.check_joined_hc is not None,
            joined_hc=args.check_joined_hc,
        )
        print("RI_INT8_OK", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
