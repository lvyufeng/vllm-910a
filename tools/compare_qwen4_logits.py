"""Compare CPU and 910A Qwen4 traces under exactly the same token history."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def _route_keys(trace):
    return {key for key in trace if key.startswith("route.")}


def _route_layers(keys):
    layers = {}
    for key in keys:
        parts = key.split(".")
        if len(parts) != 3 or parts[0] != "route" or parts[2] not in ("ids", "threshold_gap"):
            raise ValueError(f"Invalid route trace field: {key}")
        try:
            layer = int(parts[1])
        except ValueError as exc:
            raise ValueError(f"Invalid route trace field: {key}") from exc
        layers.setdefault(layer, set()).add(parts[2])
    for layer, fields in layers.items():
        if fields != {"ids", "threshold_gap"}:
            raise ValueError(f"Incomplete route trace fields for layer {layer}: {sorted(fields)}")
    return sorted(layers)


def compare_routes(reference, actual, tie_tolerance=0.0):
    """Compare last-row routed expert IDs and report the first/tied mismatches."""
    if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie-tolerance must be finite and non-negative")
    ref_keys, act_keys = _route_keys(reference), _route_keys(actual)
    if not ref_keys and not act_keys:
        return {"compared": False, "reason": "no route records"}
    if bool(ref_keys) != bool(act_keys):
        return {
            "compared": False,
            "reason": "only one trace contains route records",
            "reference_fields": len(ref_keys),
            "actual_fields": len(act_keys),
        }
    if ref_keys != act_keys:
        raise ValueError(f"Route fields disagree: {sorted(ref_keys ^ act_keys)}")
    layers = _route_layers(ref_keys)
    steps = int(reference["tokens"].numel())
    entries = []
    for layer in layers:
        ids_key, gap_key = f"route.{layer}.ids", f"route.{layer}.threshold_gap"
        r_ids, a_ids = reference[ids_key], actual[ids_key]
        r_gap, a_gap = reference[gap_key], actual[gap_key]
        if r_ids.shape != a_ids.shape:
            raise ValueError(f"Shape mismatch for {ids_key}")
        if r_gap.shape != a_gap.shape:
            raise ValueError(f"Shape mismatch for {gap_key}")
        if (
            r_ids.ndim != 2
            or r_ids.shape[0] != steps
            or not r_ids.shape[1]
            or any(ids.dtype not in (torch.int16, torch.int32, torch.int64) for ids in (r_ids, a_ids))
        ):
            raise ValueError(f"Expected integer [steps, top_k] for {ids_key}")
        if r_gap.shape not in ((steps,), (steps, 1)):
            raise ValueError(f"Expected [steps] or [steps, 1] for {gap_key}")
        r_gap_rows = r_gap.reshape(steps, -1)
        a_gap_rows = a_gap.reshape(steps, -1)
        for i in range(steps):
            reference_ids = [int(v) for v in r_ids[i].reshape(-1).tolist()]
            actual_ids = [int(v) for v in a_ids[i].reshape(-1).tolist()]
            if any(v < 0 for v in reference_ids + actual_ids):
                raise ValueError(f"Negative expert id in {ids_key} at step {i}")
            r_gap_value = float(r_gap_rows[i].item())
            a_gap_value = float(a_gap_rows[i].item())
            r_tied = math.isfinite(r_gap_value) and r_gap_value <= tie_tolerance
            a_tied = math.isfinite(a_gap_value) and a_gap_value <= tie_tolerance
            entries.append(
                {
                    "step": i,
                    "layer": layer,
                    "reference_ids": reference_ids,
                    "actual_ids": actual_ids,
                    "same_set": sorted(reference_ids) == sorted(actual_ids),
                    "same_order": reference_ids == actual_ids,
                    "reference_threshold_gap": r_gap_value if math.isfinite(r_gap_value) else None,
                    "actual_threshold_gap": a_gap_value if math.isfinite(a_gap_value) else None,
                    "reference_tied": r_tied,
                    "actual_tied": a_tied,
                    "tie": r_tied or a_tied,
                }
            )
    entries.sort(key=lambda item: (item["step"], item["layer"]))
    mismatches = [entry for entry in entries if not entry["same_set"]]
    order_only = [entry for entry in entries if entry["same_set"] and not entry["same_order"]]
    tied_mismatches = [entry for entry in mismatches if entry["tie"]]
    return {
        "compared": True,
        "layers": layers,
        "steps": steps,
        "tie_tolerance": tie_tolerance,
        "first_mismatch": mismatches[0] if mismatches else None,
        "first_order_mismatch": next((entry for entry in entries if not entry["same_order"]), None),
        "first_tie_mismatch": tied_mismatches[0] if tied_mismatches else None,
        "mismatches": mismatches,
        "order_only_mismatches": order_only,
        "tie_mismatch_count": len(tied_mismatches),
        "tie_selection_count": sum(entry["tie"] for entry in entries),
    }


def compare(reference, actual, top_k=5, tie_tolerance=0.0):
    route_ref_keys, route_act_keys = _route_keys(reference), _route_keys(actual)
    base_ref = {key for key in reference if key not in route_ref_keys}
    base_act = {key for key in actual if key not in route_act_keys}
    if base_ref != base_act:
        raise ValueError(f"Trace fields disagree: {sorted(base_ref ^ base_act)}")
    for key in ("prompt_length", "input_ids"):
        if not torch.equal(reference[key], actual[key]):
            raise ValueError(f"Different {key}; replay the candidate history with --force-ids before comparing")
    n = int(reference["prompt_length"])
    steps = reference["tokens"].numel()
    if n <= 0 or steps <= 0 or reference["input_ids"].shape != (n + steps - 1,):
        raise ValueError("Invalid number of input tokens")
    if not torch.equal(actual["input_ids"][n:], actual["tokens"][:-1]):
        raise ValueError("The candidate did not consume its sampled tokens")
    for name in sorted(base_ref):
        if reference[name].shape != actual[name].shape:
            raise ValueError(f"Shape mismatch for {name}")
        if not (name.startswith("layer.") or name == "logits"):
            continue
        if reference[name].ndim != 2 or len(reference[name]) != steps:
            raise ValueError(f"Expected [steps, width] for {name}")
        if not torch.isfinite(reference[name]).all() or not torch.isfinite(actual[name]).all():
            raise ValueError(f"Non-finite values in {name}")

    a, b = reference["logits"].double(), actual["logits"].double()
    if top_k < 2 or top_k > a.shape[-1]:
        raise ValueError("top-k must be between two and vocabulary size")
    for data in (reference, actual):
        ids = data["tokens"]
        if (ids < 0).any() or (ids >= a.shape[1]).any():
            raise ValueError("Out-of-range sampled token")
        scores = data["logits"]
        if not torch.equal(scores.gather(1, ids[:, None]).squeeze(1), scores.amax(-1)):
            raise ValueError("Sampled token was not a raw-logit maximum")

    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    top_a, top_b = a.topk(top_k, dim=-1), b.topk(top_k, dim=-1)
    layers = {}
    for key in sorted(reference):
        if key.startswith("layer."):
            x, y = reference[key].float(), actual[key].float()
            cosine = F.cosine_similarity(x, y, dim=-1)
            # A pair of identical zero rows is a match, not an orthogonal pair.
            layers[key] = torch.where((x == y).all(-1), 1.0, cosine).tolist()
    result = []
    for i in range(steps):
        picked = int(reference["tokens"][i])
        src, dst = top_a.indices[i].tolist(), top_b.indices[i].tolist()
        delta = b[i] - a[i]
        row = {
            "step": i,
            "reference_token": picked,
            "actual_token": int(actual["tokens"][i]),
            "top_k_overlap": len(set(src) & set(dst)),
            "top_k_same_order": src == dst,
            "reference_margin": float(top_a.values[i, 0] - top_a.values[i, 1]),
            "actual_margin": float(top_b.values[i, 0] - top_b.values[i, 1]),
            "reference_token_logprob_delta": float(log_b[i, picked] - log_a[i, picked]),
            "logit_cosine": float(F.cosine_similarity(a[i], b[i], dim=0)),
            "centered_cosine": float(F.cosine_similarity(a[i] - a[i].mean(), b[i] - b[i].mean(), dim=0)),
            "logit_mae": float(delta.abs().mean()),
            "logit_max_abs": float(delta.abs().max()),
            "kl_reference_to_actual": float((log_a[i].exp() * (log_a[i] - log_b[i])).sum()),
        }
        if layers:
            worst = min(layers, key=lambda name, step=i: layers[name][step])
            row.update(worst_layer=worst, worst_layer_cosine=layers[worst][i])
        result.append(row)
    return {
        "vocab_size": a.shape[1],
        "top_k": top_k,
        "steps": result,
        "layer_cosine": layers,
        "routes": compare_routes(reference, actual, tie_tolerance),
    }


def compare_shared_prefix(reference, actual, top_k=5):
    """Compare free-running target scores, including but not past the first flip."""
    n = int(reference["prompt_length"])
    for run in (reference, actual):
        inputs, tokens, logits = run["input_ids"], run["tokens"], run["logits"]
        if int(run["prompt_length"]) != n or not torch.equal(reference["input_ids"][:n], inputs[:n]):
            raise ValueError("Different prompts; no comparable target rows")
        if n < 1 or tokens.ndim != 1 or not tokens.numel() or inputs.shape != (n + len(tokens) - 1,):
            raise ValueError("Invalid prompt, history or token count")
        if logits.ndim != 2 or len(logits) != len(tokens):
            raise ValueError("Expected one target score row per token")
        if not torch.equal(inputs[n:], tokens[:-1]):
            raise ValueError("--shared-prefix requires free-running histories; use exact mode for forced replay")
    lengths = [len(run["tokens"]) for run in (reference, actual)]
    limit = min(lengths)
    diff = (reference["tokens"][:limit] != actual["tokens"][:limit]).nonzero().flatten()
    count = int(diff[0]) + 1 if diff.numel() else limit

    def visible(run):
        return {
            "prompt_length": run["prompt_length"],
            "input_ids": run["input_ids"][: n + count - 1],
            "tokens": run["tokens"][:count],
            "logits": run["logits"][:count],
        }

    report = compare(visible(reference), visible(actual), top_k)
    report["shared_prefix"] = {
        "reference_steps": lengths[0],
        "actual_steps": lengths[1],
        "compared_steps": count,
        "first_different_token_index": count - 1 if diff.numel() else None,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--shared-prefix", action="store_true", help="Compare only logits through the first differing prediction"
    )
    parser.add_argument(
        "--tie-tolerance", type=float, default=0.0, help="Threshold gap at or below which routing is tied"
    )
    parser.add_argument("--json", type=Path, help="Save all metrics, including each layer's cosine similarity")
    args = parser.parse_args()
    from safetensors.torch import load_file

    reference, actual = load_file(args.reference), load_file(args.actual)
    if args.shared_prefix:
        if args.tie_tolerance:
            parser.error("--shared-prefix compares scores, not expert routes")
        report = compare_shared_prefix(reference, actual, args.top_k)
    else:
        report = compare(reference, actual, args.top_k, args.tie_tolerance)
    print(json.dumps({key: val for key, val in report.items() if key != "layer_cosine"}, indent=2, allow_nan=False))
    if args.json:
        with args.json.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    if any(row["actual_token"] != row["reference_token"] for row in report["steps"]):
        raise SystemExit("Top-1 disagreement; check the margin and scores above")


if __name__ == "__main__":
    main()
