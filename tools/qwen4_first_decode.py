# SPDX-License-Identifier: Apache-2.0
"""Extra eager observations for one whole prefill followed by one AR decode."""

import torch


class WeightCast(torch.overrides.TorchFunctionMode):
    """Copy the real Tensor.to result in the 910A expert, not a second device cast."""

    def __init__(self, weights, save):
        super().__init__()
        self.weights = weights
        self.save = save

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.Tensor.to and args and args[0] is self.weights and result.dtype == torch.half:
            self.save(result)
        return result


def observe_gate(stack, gate, save, override, digest):
    """Trace the unquantized projection before AscendGateLinear widens its result."""
    weight, method = gate.weight, gate.quant_method
    if (
        weight.shape != (256, 2048)
        or weight.dtype != torch.float16
        or gate.bias is not None
        or gate.out_dtype != torch.float32
        or not gate.is_unquantized
        or hasattr(gate, "weight_fp32")
    ):
        raise ValueError("Expected a bias-free FP16 gate with FP32 logits")
    original = method.apply
    source = digest(weight.detach().cpu().contiguous())

    def projection(layer, x, bias=None):
        if layer is not gate or layer.weight is not weight or bias is not None:
            raise ValueError("Unexpected internal gate projection")
        save("gate.input", x)
        result = original(layer, x, bias)
        save("gate.raw", result)
        return result

    def verify():
        if (
            "apply" in vars(method)
            or gate.quant_method is not method
            or gate.weight is not weight
            or digest(weight.detach().cpu().contiguous()) != source
        ):
            raise ValueError("Unrestored gate method or changed gate weight")
        return source

    override(stack, method, "apply", projection)
    return verify


def observe_state(stack, layer, save, override, gdn, metadata):
    """Snapshot only a live AR slot. Never read uninitialized cache history."""
    original = layer._forward_core
    calls = 0

    def core(mixed_qkv, b, a, core_attn_out, z=None):
        nonlocal calls
        md = metadata()
        conv, ssm = layer.kv_cache
        if md.num_spec_decodes or md.num_decodes + md.num_prefills != 1:
            raise ValueError("Expected a single AR GDN segment")
        [(start, end, slot, initial)] = gdn._segments(md, len(ssm))
        if (
            start != 0
            or end != len(mixed_qkv)
            or end < 1
            or calls not in (0, 1)
            or bool(initial) != bool(calls)
            or md.num_decodes != calls
            or (calls and end != 1)
        ):
            raise ValueError("Unexpected GDN prefill or decode schedule")
        window = gdn._conv_layout(layer, conv, ssm, mixed_qkv.shape[1])[slot, : layer.conv_kernel_size - 1]
        if initial:
            save("gdn.conv_in", window)
            save("gdn.state_in", ssm[slot])
        result = original(mixed_qkv, b, a, core_attn_out, z=z)
        save("gdn.conv_out", window)
        save("gdn.state_out", ssm[slot])
        calls += 1
        return result

    override(stack, layer, "_forward_core", core)


def attach(stack, block, save, override, digest):
    if hasattr(block, "linear_attn"):
        from vllm.forward_context import get_forward_context
        from vllm_ascend.attention import gdn_910a
        from vllm_ascend.attention.gdn import _host_gdn_metadata

        layer = block.linear_attn

        def metadata():
            ctx = get_forward_context()
            return _host_gdn_metadata(ctx.attn_metadata[layer.prefix], ctx)

        observe_state(stack, layer, save, override, gdn_910a, metadata)
    return observe_gate(stack, block.mlp.gate, save, override, digest)


def check_layer(records, layer, chunks, digest):
    for i, n in enumerate(chunks):
        tag = f"{i}.layer.{layer}."

        def matrix(field, width, dtype):
            value = records[tag + field]
            if value.shape != (n, width) or value.dtype != dtype:
                raise ValueError(f"Invalid router operand at {tag}{field}")
            return value

        matrix("gate.input", 2048, torch.half)
        raw = matrix("gate.raw", 256, torch.half)
        logits = matrix("router.logits", 256, torch.float32)
        weights = matrix("experts.weights", 8, torch.float32)
        narrowed = matrix("experts.cast", 8, torch.half)
        if digest(raw.float()) != digest(logits) or digest(weights.half()) != digest(narrowed):
            raise ValueError(f"Unexpected router or expert weight cast at {tag}")
    if layer % 4 != 3:
        for field in ("conv", "state"):
            saved = records[f"0.layer.{layer}.gdn.{field}_out"]
            resumed = records[f"1.layer.{layer}.gdn.{field}_in"]
            updated = records[f"1.layer.{layer}.gdn.{field}_out"]
            if any(v.shape != saved.shape or v.dtype != saved.dtype for v in (resumed, updated)) or digest(
                saved
            ) != digest(resumed):
                raise ValueError(f"GDN {field} history discontinuity in layer {layer}")


def _ple_dot(x):
    """Fixed tree on each stream; no reassociation between HC streams."""
    while x.shape[-1] > 1:
        a, b = x.chunk(2, -1)
        x = a + b
    return x.squeeze(-1)


def _ple_stages(key, query, value, nk, nq, eps, mean, fixed_dot, products=None):
    # Mirror every materialized FP16 boundary, including the rounded product.
    km, qm = mean(key), mean(query)
    k = (key * torch.rsqrt(km + eps) * (1 + nk)).half()
    q = (query * torch.rsqrt(qm + eps) * (1 + nq)).half()
    terms = (k.float() * q.float()).half() if products is None else products
    total = _ple_dot(terms.float()) if fixed_dot else terms.float().sum(-1)
    dot = total.half().float()
    d = (dot / (2048**0.5)).half().float()
    sign = torch.where(d < 0, -1.0, torch.where(d > 0, 1.0, 0.0))
    magnitude = torch.sqrt(torch.clamp(d.abs(), min=1e-6)).half()
    g = torch.sigmoid(sign * magnitude).half().float()
    gated = (g.unsqueeze(-1) * value).half().flatten(1)
    return dict(k_mean=km, q_mean=qm, k=k, q=q, products=terms, total=total, dot=dot, scale=g, gate=gated)


@torch.inference_mode()
def replay_ple(ple, records, ops, digest, repeats=64):
    """No cache access. Replay copies of the first real decode row after detaching all hooks."""
    tag = "1.layer.1.ple."
    data = {name: records[tag + name] for name in ("input", "kv", "gate", "conv_input")}
    for name, t in data.items():
        if (
            t.shape != (1, 10240 if name == "kv" else 8192)
            or t.device.type != "cpu"
            or t.dtype != torch.half
            or not torch.isfinite(t).all()
        ):
            raise ValueError(f"Unexpected PLE replay operand {name}")
    eps = ple.norm_key.eps
    weights = [layer.weight.detach() for layer in (ple.norm_key, ple.norm_query, ple.norm_conv)]
    device = weights[0].device
    if (
        not 2 <= repeats <= 64
        or not 0 < eps < 1
        or any(t.device != device or t.numel() != 8192 or not torch.isfinite(t.cpu()).all() for t in weights)
    ):
        raise ValueError("Invalid PLE replay configuration")
    key, value = data["kv"].to(device, copy=True).split([8192, 2048], -1)
    hidden = data["input"].to(device, copy=True)
    k, q, v = [t.float().reshape(1, -1, 2048) for t in (key, hidden, value)]
    nk, nq = (w.float().reshape(4, 2048) for w in weights[:2])
    args = (k, q, v, nk, nq, eps)

    def plain(x):
        return (x * x).mean(-1, keepdim=True)

    def stats(values, live=None):
        host = torch.stack(values).cpu().contiguous()
        if not torch.isfinite(host).all():
            raise ValueError("Non-finite PLE replay")
        hashes = [digest(t) for t in host]
        result = dict(variants=len(set(hashes)), first=hashes[0], changed=int((host != host[0]).any(0).sum()))
        if live is not None:
            result.update(matches_live=hashes.count(digest(live)))
        return result

    direct = [ops.ple_gate_910a(key, value, hidden, *weights, eps) for _ in range(repeats)]
    results = {
        "module": {
            name: stats([row[j] for row in direct], data[name]) for j, name in enumerate(("gate", "conv_input"))
        }
    }
    terms = _ple_stages(*args, ops._mean_square, True)["products"]
    for mode, mean, tree, frozen in (
        ("original", plain, False, False),
        ("norm_only", ops._mean_square, False, False),
        ("dot_only", plain, True, False),
        ("both", ops._mean_square, True, False),
        ("frozen_sum", ops._mean_square, False, True),
        ("frozen_tree", ops._mean_square, True, True),
    ):
        samples = [_ple_stages(*args, mean, tree, terms if frozen else None) for _ in range(repeats)]
        metrics = {name: stats([s[name] for s in samples], data.get(name)) for name in samples[0]}
        products = torch.stack([s["products"] for s in samples]).cpu().double()
        total = torch.stack([s["total"] for s in samples]).cpu().double()
        error = (total - products.sum(-1)).abs()
        if (error > products.abs().sum(-1) * 2e-5 + 1e-7).any():
            raise ValueError("PLE dot outside FP64 guard")
        metrics["total"]["max_abs_to_fp64"] = float(error.max())
        for name, x in (("k_mean", k), ("q_mean", q)):
            reference = x.cpu().double().square().mean(-1, keepdim=True)
            actual = torch.stack([s[name] for s in samples]).cpu().double()
            torch.testing.assert_close(actual, reference.expand_as(actual), rtol=2e-5, atol=1e-10)
            metrics[name]["max_abs_to_fp64"] = float((actual - reference).abs().max())
        results[mode] = metrics
    return dict(
        repeats=repeats,
        eps=eps,
        weights=[digest(w.cpu().contiguous()) for w in weights],
        inputs={k: digest(t) for k, t in data.items()},
        results=results,
    )
