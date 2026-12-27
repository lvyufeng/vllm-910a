"""Pure-torch HyperConnection fallbacks for Ascend 910A (no Triton/BF16)."""

import torch
import torch.nn.functional as F


def grouped_gemma_rmsnorm(x, weight, eps, num_groups):
    n, dim = x.shape
    assert dim % num_groups == 0
    group_dim = dim // num_groups
    xf = x.float().view(n, num_groups, group_dim)
    rrms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight.numel() == group_dim:
        w = weight.float().view(1, 1, group_dim)
    else:
        w = weight.float().view(1, num_groups, group_dim)
    y = xf * rrms
    y = y + y * w
    return y.view(n, dim).to(x.dtype)


def hc_silu(x, hc_count):
    return F.silu(x.float() / hc_count).to(x.dtype)


def hc_gate_mix(x, gate, hc_count):
    n, dim = x.shape
    hc_dim = dim // hc_count
    xf = x.float().view(n, hc_count, hc_dim)
    gf = gate.float().view(n, hc_count, hc_dim)
    out = (torch.sigmoid(gf) * xf).sum(dim=1) / hc_count
    return out.to(x.dtype)


def hc_combine(residual, block_output, injection_logits, hc_count):
    n, dim = residual.shape
    inj = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
    out = residual.float() + (block_output.float().unsqueeze(1) * inj.unsqueeze(2)).reshape(n, dim)
    return out.to(residual.dtype)


def hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
    n, dim = residual.shape
    hc_dim = dim // hc_count
    inj = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
    out = (residual.float() + (block_output.float().unsqueeze(1) * inj.unsqueeze(2)).reshape(n, dim)).to(
        residual.dtype
    )
    of = out.float().view(n, hc_count, hc_dim)
    rrms = torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)
    if norm_weight.numel() == hc_dim:
        w = norm_weight.float().view(1, 1, hc_dim)
    else:
        w = norm_weight.float().view(1, hc_count, hc_dim)
    y = of * rrms
    y = y + y * w
    return out, y.view(n, dim).to(residual.dtype)
