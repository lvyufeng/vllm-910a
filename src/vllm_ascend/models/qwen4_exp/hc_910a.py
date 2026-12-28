"""Pure-torch HyperConnection fallbacks for Ascend 910A (no Triton/BF16)."""

import torch
import torch.nn.functional as F


_hook = None


def _set_hook(hook):
    """Install or clear the optional fused HC hook (see fused_hc_910a)."""
    global _hook
    _hook = hook


def _mean_square(xf):
    """FP32 mean square for the 2048-wide Qwen4 streams on 910A."""
    squares = xf.square()
    if xf.shape[-1] != 2048 or not xf.numel():
        return squares.mean(-1, keepdim=True)
    # On dav-c100 a single 2048-wide mean varies on identical inputs.
    # Reducing 64 lanes then 32 partials also needs a row bound: the
    # second stage varied above 32 rows (8 tokens with 4 HC streams).
    tiles = squares.reshape(-1, 32, 64)
    partials = tiles.sum(-1)
    if len(partials) <= 32:
        total = partials.sum(-1, keepdim=True)
    else:
        total = torch.cat([rows.sum(-1, keepdim=True) for rows in partials.split(32)])
    return total.view(*xf.shape[:-1], 1) * (1.0 / 2048)


def _grouped_gemma_rmsnorm(x, weight, eps, num_groups):
    n, dim = x.shape
    assert dim % num_groups == 0
    group_dim = dim // num_groups
    xf = x.float().view(n, num_groups, group_dim)
    rrms = torch.rsqrt(_mean_square(xf) + eps)
    if weight.numel() == group_dim:
        w = weight.float().view(1, 1, group_dim)
    else:
        w = weight.float().view(1, num_groups, group_dim)
    y = xf * rrms
    y = y + y * w
    return y.view(n, dim).to(x.dtype)


def grouped_gemma_rmsnorm(x, weight, eps, num_groups):
    hook = _hook
    if hook is not None:
        out = hook.grouped_gemma_rmsnorm(x, weight, eps, num_groups)
        if out is not None:
            return out
    return _grouped_gemma_rmsnorm(x, weight, eps, num_groups)


def hc_silu(x, hc_count):
    return F.silu(x.float() / hc_count).to(x.dtype)


def _hc_gate_mix(x, gate, hc_count):
    n, dim = x.shape
    hc_dim = dim // hc_count
    xf = x.float().view(n, hc_count, hc_dim)
    gf = gate.float().view(n, hc_count, hc_dim)
    out = (torch.sigmoid(gf) * xf).sum(dim=1) / hc_count
    return out.to(x.dtype)


def hc_gate_mix(x, gate, hc_count):
    hook = _hook
    if hook is not None:
        out = hook.hc_gate_mix(x, gate, hc_count)
        if out is not None:
            return out
    return _hc_gate_mix(x, gate, hc_count)


def _hc_combine(residual, block_output, injection_logits, hc_count):
    n, dim = residual.shape
    inj = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
    out = residual.float() + (block_output.float().unsqueeze(1) * inj.unsqueeze(2)).reshape(n, dim)
    return out.to(residual.dtype)


def hc_combine(residual, block_output, injection_logits, hc_count):
    hook = _hook
    if hook is not None:
        out = hook.hc_combine(residual, block_output, injection_logits, hc_count)
        if out is not None:
            return out
    return _hc_combine(residual, block_output, injection_logits, hc_count)


def _hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
    # Keep the original cast to residual.dtype before normalization.
    out = _hc_combine(residual, block_output, injection_logits, hc_count)
    return out, _grouped_gemma_rmsnorm(out, norm_weight, eps, hc_count)


def hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
    hook = _hook
    if hook is not None:
        out = hook.hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count)
        if out is not None:
            return out
    return _hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count)
