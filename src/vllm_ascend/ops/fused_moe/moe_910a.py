"""
Pure-torch routed MoE execution for Ascend 910A bring-up.

The 910A / CANN 9.3 stack lacks the Ascend MoE kernels used by vllm-ascend
(npu_moe_init_routing_v2, npu_grouped_matmul, npu_swiglu,
npu_moe_token_unpermute, ...).  This path keeps the upstream FusedMoE layer
weights and router but evaluates the routed experts with plain torch ops.
It only handles the unquantized, non-expert-parallel, TP-sharded case.
"""

import torch
import torch.nn.functional as F

_fused_executor = None


def set_fused_executor(executor):
    """Optionally install an opt-in routed-expert executor (e.g. fused_fp16_910a)."""
    global _fused_executor
    _fused_executor = executor


def apply_unquantized_moe_910a(
    layer, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> torch.Tensor:
    w13 = layer.w13_weight
    config = layer.moe_config
    if (
        config.num_experts != w13.shape[0]
        or config.has_bias
        or layer.apply_router_weight_on_input
        or layer.router.eplb_state is not None
        or getattr(layer, "_ascend_moe_lora_context", None) is not None
    ):
        raise NotImplementedError(
            "910A eager MoE supports TP-only, bias-free, unquantized experts without LoRA/EPLB"
        )
    executor = _fused_executor
    if executor is not None:
        result = executor(layer, x, topk_weights, topk_ids)
        if result is not None:
            return result
    return _apply_unquantized_moe_fp16(layer, x, topk_weights, topk_ids)


def _apply_unquantized_moe_fp16(
    layer, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> torch.Tensor:
    w13 = layer.w13_weight
    w2 = layer.w2_weight
    T, H = x.shape
    top_k = topk_ids.shape[1]
    ids = topk_ids.to(torch.long)
    weights = topk_weights.to(dtype=x.dtype)
    out = torch.zeros_like(x)
    # Bound peak memory for prefill: process token chunks.
    chunk = 16
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        xc = x[s:e]
        idc = ids[s:e]
        wc = weights[s:e]
        tc = xc.shape[0]
        e_flat = idc.reshape(-1)
        x_exp = xc.unsqueeze(1).expand(tc, top_k, H).reshape(tc * top_k, H)
        gu_w = w13.index_select(0, e_flat)  # [tc*K, 2I, H]
        gu = torch.bmm(gu_w, x_exp.unsqueeze(-1)).squeeze(-1)
        del gu_w
        g, u = gu.chunk(2, dim=-1)
        act = F.silu(g) * u
        down_w = w2.index_select(0, e_flat)  # [tc*K, H, I]
        o = torch.bmm(down_w, act.unsqueeze(-1)).squeeze(-1).view(tc, top_k, H)
        del down_w
        out[s:e] = (o * wc.unsqueeze(-1)).sum(dim=1)
    return out
