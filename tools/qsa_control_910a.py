# SPDX-License-Identifier: Apache-2.0
"""First short QSA layer only. Capture live boundaries and replay copies, not the KV cache."""

import hashlib

import torch


TAG = "layer.3.qsa."
WIDTHS = {"q_norm": 512, "k_norm": 256, "q": 512, "k": 256, "v": 256, "gate": 512, "pre_gate": 512}


def observe(stack, attn, save, override):
    if (
        (attn.num_heads, attn.num_kv_heads, attn.head_dim) != (2, 1, 256)
        or attn.use_fused_qsa_prepare
        or not attn.attn_output_gate
    ):
        raise ValueError("Expected eager gated TP8 QSA")

    def capture(name):
        def hook(module, args, result):
            save(TAG + name, result.flatten(1))

        return hook

    for name in ("q_norm", "k_norm"):
        stack.enter_context(getattr(attn, name).register_forward_hook(capture(name)))
    project = attn._project_qkv_gate
    run = attn._run_qsa

    def projected(qkv, positions):
        values = project(qkv, positions)
        for name, value in zip(("q", "k", "v", "gate"), values, strict=True):
            save(TAG + name, value.flatten(1))
        return values

    def attended(hidden_states, positions, query, key, value, output):
        result = run(hidden_states, positions, query, key, value, output)
        save(TAG + "pre_gate", output.flatten(1))
        return result

    override(stack, attn, "_project_qkv_gate", projected)
    override(stack, attn, "_run_qsa", attended)


def operands(records, count, chunk=0):
    if not 1 <= count <= 16:
        raise ValueError("Expected 1..16 QSA rows")
    tag = f"{chunk}." + TAG
    data = {key: records[tag + key] for key in WIDTHS}
    data["qkv"] = records[f"{chunk}.layer.3.qkv_proj"]
    data["gated"] = records[f"{chunk}.layer.3.attn.core"]
    for name, width in {**WIDTHS, "qkv": 1536, "gated": 512}.items():
        t = data[name]
        if (
            t.device.type != "cpu"
            or t.shape != (count, width)
            or t.dtype != torch.half
            or not torch.isfinite(t).all()
        ):
            raise ValueError(f"Invalid QSA boundary: {name}")
    qg, k, v = data["qkv"].split((1024, 256, 256), -1)
    q, gate = qg.reshape(count, 2, 512).chunk(2, -1)
    if not torch.equal(v, data["v"]) or not torch.equal(gate.flatten(1), data["gate"]):
        raise ValueError("Unexpected QSA V or gate layout")
    data.update(q_input=q, k_input=k[:, None])
    return data


def _sum256(x):
    if x.shape[-1] != 256 or x.dtype != torch.float32:
        raise ValueError("Expected 256 FP32 terms")
    while x.shape[-1] > 1:
        left, right = x.chunk(2, -1)
        x = left + right
    return x.squeeze(-1)


def _norm(x, weight, eps):
    t = x.float()
    return (t * torch.rsqrt(_sum256(t.square()).unsqueeze(-1) / 256 + eps) * (weight.float() + 1)).half()


def _scores(q, k, scale, fixed):
    products = q.float()[None] * k.float()[:, :, None]
    return (_sum256(products) if fixed else products.sum(-1)) * scale


def _prefix(q, k, v, scale, fixed, *, serial_values=True):
    scores = _scores(q, k, scale, fixed)
    prob = scores.softmax(0)
    values = prob[..., None] * v.float()[:, :, None]
    if fixed and serial_values:
        output = values[0]
        for i in range(1, len(values)):
            output = output + values[i]
    else:
        output = values.sum(0)
    return scores, prob, output, output.half()


def _stats(samples, ref, live=None):
    batch = torch.stack(samples).detach().cpu().contiguous()
    if batch.shape[1:] != ref.shape or not torch.isfinite(batch).all() or not torch.isfinite(ref).all():
        raise ValueError("Bad QSA replay shape or non-finite result")

    def digest(t):
        return hashlib.blake2b(t.contiguous().view(torch.uint8).numpy(), digest_size=16).hexdigest()

    fingerprints = [digest(t) for t in batch]
    stats = dict(
        variants=len(set(fingerprints)),
        max_abs_to_fp64=float((batch.double() - ref).abs().max()),
        changed=int((batch != batch[0]).any(0).sum()),
    )
    if live is not None:
        if live.shape != ref.shape or live.dtype != batch.dtype:
            raise ValueError("Unexpected QSA live output")
        stats.update(
            matches_live=fingerprints.count(digest(live)),
            different_from_rounded_fp64=int((batch[0] != ref.half()).sum()),
        )
    return stats


@torch.inference_mode()
def replay(attn, records, repeats=64):
    """Short first block: all earlier positions are visible, no previous chunk or external history."""
    n = len(records["0.layer.3.qkv_proj"])
    if not 2 <= repeats <= 64 or attn.indexer.skip_topk or attn.indexer.token_topk < n or attn.impl.scale != 1 / 16:
        raise ValueError("Expected a short dense TP8 causal prefix with scale 1/16")
    data = operands(records, n)
    fixed_qk = getattr(attn, "_910a_fixed_qk", False)
    if any(getattr(norm, "_910a_fixed_qk", False) != fixed_qk for norm in (attn.q_norm, attn.k_norm)):
        raise ValueError("Inconsistent QSA norm and attention reduction flags")
    device = attn.q_norm.weight.device
    results = {}
    for name in ("q", "k"):
        layer = getattr(attn, name + "_norm")
        x = data[name + "_input"].to(device, copy=True)
        eps = layer.variance_epsilon
        w = layer.weight.detach()
        if w.shape != (256,) or w.device != device or not 0 < eps < 1:
            raise ValueError("Invalid QSA norm configuration")
        t = data[name + "_input"].double()
        ref = (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps) * (1 + w.cpu().double())).flatten(1)
        for method in ("module", "tree"):
            samples = [(layer(x) if method == "module" else _norm(x, w, eps)).flatten(1) for _ in range(repeats)]
            results[name + "_norm." + method] = _stats(samples, ref, data[name + "_norm"])
    q, k, v = [data[name].view(n, -1, 256).to(device, copy=True) for name in ("q", "k", "v")]
    for i in range(n):
        query = q[i].reshape(1, 2, 256)
        key, value = k[: i + 1], v[: i + 1]
        scores = (query.cpu().double()[None] * key.cpu().double()[:, :, None]).sum(-1) / 16
        prob = scores.softmax(0)
        out = (prob[..., None] * value.cpu().double()[:, :, None]).sum(0)
        # Freeze inputs to downstream reductions as well. A changing dot
        # product would otherwise contaminate both comparisons.
        fixed_scores = _scores(query, key, 1 / 16, False)
        fixed_prob = fixed_scores.softmax(0)
        terms = fixed_prob[..., None] * value.float()[:, :, None]
        results[f"{i}.softmax_only"] = _stats(
            [fixed_scores.softmax(0) for _ in range(repeats)], fixed_scores.cpu().double().softmax(0)
        )
        results[f"{i}.sum_only"] = _stats([terms.sum(0) for _ in range(repeats)], terms.cpu().double().sum(0))
        for method in ("original", "qk_only", "tree"):
            rows = [
                _prefix(query, key, value, 1 / 16, method != "original", serial_values=method == "tree")
                for _ in range(repeats)
            ]
            for j, (name, ref) in enumerate(
                zip(("scores", "prob", "sum", "out"), (scores, prob, out, out), strict=True)
            ):
                live = data["pre_gate"][i].view_as(out) if name == "out" else None
                results[f"{i}.{name}.{method}"] = _stats([r[j] for r in rows], ref, live)
    y, g = (data[name].to(device, copy=True) for name in ("pre_gate", "gate"))
    results["gate"] = _stats(
        [y * torch.sigmoid(g) for _ in range(repeats)],
        data["pre_gate"].double() * data["gate"].double().sigmoid(),
        data["gated"],
    )
    return dict(rows=n, repeats=repeats, fixed_qk=fixed_qk, results=results)
