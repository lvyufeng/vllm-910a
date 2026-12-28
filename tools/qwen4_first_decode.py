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
