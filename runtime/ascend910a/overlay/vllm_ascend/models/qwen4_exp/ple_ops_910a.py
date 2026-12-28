# SPDX-License-Identifier: Apache-2.0
"""Torch PLE hashing and FP16 gate for 910A."""

import torch

from .hc_910a import _mean_square


def ngram_ids_910a(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    output: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> None:
    # Pure torch CPU fallback for 910A (no working Triton backend).
    inp = input_ids.reshape(-1).cpu().long()
    T = inp.numel()
    if T == 0:
        return
    qsl = query_start_loc.long().cpu().reshape(-1)
    num_reqs = qsl.numel() - 1
    ctx = ngram_context.long().cpu()
    ctx_len = ctx.shape[1]
    H = ctx_len * heads_per_ngram
    t = torch.arange(T, device="cpu")
    req = torch.searchsorted(qsl[1:], t, right=True).clamp(max=max(num_reqs - 1, 0))
    chunk_pos = t - qsl[req]
    mult = layer_multipliers.long().cpu().reshape(-1)
    mixed = inp[:, None] * mult[0]
    g = torch.arange(H, device="cpu")
    order = g // heads_per_ngram + 2
    crossed = torch.zeros(T, dtype=torch.bool, device="cpu")
    for shift in range(1, ctx_len + 1):
        in_step = chunk_pos >= shift
        ctx_col = (ctx_len - shift + chunk_pos).clamp(0, ctx_len - 1)
        step_token = inp[(t - shift).clamp(0, T - 1)]
        context_token = ctx[req, ctx_col]
        candidate = torch.where(in_step, step_token, context_token).long()
        candidate = torch.where(crossed, torch.full_like(candidate, eos_token_id), candidate)
        crossed = crossed | (candidate == eos_token_id)
        term = candidate[:, None] * mult[shift]
        mask = (order > shift)[None, :]
        mixed = mixed ^ torch.where(mask, term, torch.zeros_like(term))
    sizes = ngram_heads_vocab_sizes.long().cpu().reshape(-1)[:H]
    offsets = ngram_heads_offsets.long().cpu().reshape(-1)[:H]
    rem = mixed % sizes[None, :]
    rem = torch.where(rem < 0, rem + sizes[None, :], rem)
    ids = rem + offsets[None, :]
    output[:T].copy_(ids.to(device=output.device, dtype=output.dtype))


def _sum_2048(terms: torch.Tensor) -> torch.Tensor:
    """Pair halves within each FP32 stream. No cross-stream accumulation."""
    if terms.shape[-1] != 2048 or terms.dtype != torch.float32:
        raise ValueError("Expected 2048 FP32 terms per PLE stream")
    for _ in range(11):
        left, right = terms.chunk(2, -1)
        terms = left + right
    return terms.squeeze(-1)


def ple_gate_910a(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Pure torch fallback for 910A (no Triton). Matches the per-token
    # intermediate fp16 rounding of the original kernel.
    dtype = hidden.dtype
    T = hidden.shape[0]
    H = value.shape[-1]
    HC = hidden.shape[-1] // H
    k = key.reshape(T, HC, H).float()
    q = hidden.reshape(T, HC, H).float()
    nk = norm_key_w.reshape(HC, H).float()
    nq = norm_query_w.reshape(HC, H).float()
    ncw = norm_conv_w.reshape(HC, H).float()
    # A 2048-term sum varied even with the rounded products held fixed on
    # dav-c100. Keep the original materialization boundaries on both paths.
    short = 1 <= T <= 16 and (HC, H) == (4, 2048) and dtype == torch.float16
    k_mean = _mean_square(k) if short else (k * k).mean(dim=-1, keepdim=True)
    q_mean = _mean_square(q) if short else (q * q).mean(dim=-1, keepdim=True)
    k_n = (k * torch.rsqrt(k_mean + eps) * (1.0 + nk)).to(dtype)
    q_n = (q * torch.rsqrt(q_mean + eps) * (1.0 + nq)).to(dtype)
    products = (k_n.float() * q_n.float()).to(dtype)
    total = _sum_2048(products.float()) if short else products.float().sum(dim=-1)
    dot = total.to(dtype).float()
    d = (dot / (H**0.5)).to(dtype).float()
    sign = torch.where(d < 0, -1.0, torch.where(d > 0, 1.0, 0.0))
    magnitude = torch.sqrt(torch.clamp(d.abs(), min=1e-6)).to(dtype)
    g = torch.sigmoid(sign * magnitude)
    g = g.to(dtype).float()
    v = value.reshape(T, 1, H).float()
    gated = (g.unsqueeze(-1) * v).to(dtype)  # [T, HC, H]
    gf = gated.float()
    # Convolution always consumes the normalized, already rounded gate.
    normed = gf * torch.rsqrt(_mean_square(gf) + eps) * (1.0 + ncw)
    return gated.reshape(T, HC * H), normed.to(dtype).reshape(T, HC * H)
