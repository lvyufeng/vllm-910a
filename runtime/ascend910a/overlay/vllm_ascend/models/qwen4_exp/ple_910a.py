"""Pure-torch Qwen4 PLE dilated short convolution for Ascend 910A.

Same signature as ``vllm.models.qwen4_exp.common.ops.ple.ple_conv``.
vllm-ascend canonicalizes the cache to SD, so ``conv_state`` is
``[slots, window, channels]``.  Non-spec modes read/write the first
``state_len=(K-1)*dilation`` entries; ``mode="spec"`` also needs the speculative
rollback/extension entries (``window >= state_len + spec_query_len - 1``).
Taps accumulate in FP32, round to the residual dtype before SiLU, and preserve
upstream null-slot and fused-residual semantics.  The 910A MTP path uses k=1
(``spec_query_len=2``): two rollout positions per request with rollback selected
by ``num_accepted_tokens``.
"""

from __future__ import annotations

import itertools

import torch

NULL_BLOCK_ID = 0  # vllm.v1.attention.backends.utils; PAD_SLOT_ID is -1.


def _ints(value, name):
    if value is None:
        raise ValueError(f"{name} is required")
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    if t.ndim != 1 or t.dtype.is_floating_point or t.dtype.is_complex:
        raise ValueError(f"{name} must be a 1-D integer tensor")
    return [int(v) for v in t.detach().to("cpu").tolist()]


def _check(name, t, c, rows):
    if t is not None and (t.ndim != 2 or t.shape[1] != c or t.shape[0] < rows):
        raise ValueError(f"{name} must have shape [>={rows}, {c}], got {tuple(t.shape)}")


def ple_conv(
    inputs,
    residual,
    conv_state,
    conv_weights,
    state_indices,
    outer_residual,
    *,
    mode,
    dilation,
    query_start_loc=None,
    num_accepted_tokens=None,
    has_initial_states=None,
    spec_query_len=1,
    token_indices=None,
):
    """Eager in-place PLE short conv for ``mode`` in {"prefill", "decode", "spec"}."""
    if mode not in ("prefill", "decode", "spec"):
        raise ValueError(f"unsupported PLE short-conv mode {mode!r}")
    spec = mode == "spec"
    if not spec and (num_accepted_tokens is not None or spec_query_len not in (1, None)):
        raise NotImplementedError("PLE speculative parameters require mode='spec'")
    if spec:
        if query_start_loc is None or num_accepted_tokens is None:
            raise ValueError("spec requires query_start_loc and num_accepted_tokens")
        if spec_query_len is None or int(spec_query_len) < 1:
            raise ValueError(f"spec_query_len must be >= 1, got {spec_query_len!r}")
        spec_query_len = int(spec_query_len)
    else:
        spec_query_len = 1
    if dilation is None or int(dilation) <= 0:
        raise ValueError(f"dilation must be positive, got {dilation!r}")
    dilation = int(dilation)
    if not torch.is_tensor(inputs) or inputs.ndim != 2:
        raise ValueError("inputs must be a 2-D tensor [T, C]")
    if not torch.is_tensor(conv_weights) or conv_weights.ndim != 2:
        raise ValueError("conv_weights must be a 2-D tensor [C, K]")
    T, C = inputs.shape
    if conv_weights.shape[0] != C or conv_weights.shape[1] < 1:
        raise ValueError(f"conv_weights must have shape [{C}, K>=1]")
    K = int(conv_weights.shape[1])
    L = (K - 1) * dilation
    state_width = L + (spec_query_len - 1 if spec else 0)
    min_window = state_width
    if not (
        torch.is_tensor(conv_state)
        and conv_state.ndim == 3
        and conv_state.shape[2] == C
        and conv_state.shape[1] >= min_window
    ):
        raise ValueError(f"conv_state must be SD [slots, window>={min_window}, channels={C}]")
    width = int(conv_state.shape[1])
    slots = int(conv_state.shape[0])

    if token_indices is not None:
        token_list = _ints(token_indices, "token_indices")
        if any(i < 0 or i >= T for i in token_list):
            raise ValueError("token_indices row out of range")
        token_t = torch.tensor(token_list, dtype=torch.long, device=inputs.device)
        rows, n = max(token_list, default=-1) + 1, len(token_list)
        x = inputs.index_select(0, token_t)
    else:
        token_t, rows, n = None, T, T
        x = inputs
    _check("residual", residual, C, rows)
    _check("outer_residual", outer_residual, C, rows)

    sids = _ints(state_indices, "state_indices")
    if mode == "prefill":
        if query_start_loc is None or has_initial_states is None:
            raise ValueError("prefill requires query_start_loc and has_initial_states")
        qsl = _ints(query_start_loc, "query_start_loc")
        R = len(sids)
        if len(qsl) < R + 1:
            raise ValueError(f"invalid query_start_loc {qsl} for {R} requests and {n} tokens")
        qsl = qsl[: R + 1]
        if qsl[0] != 0 or qsl[-1] > n or any(b < a for a, b in itertools.pairwise(qsl)):
            raise ValueError(f"invalid query_start_loc {qsl} for {R} requests and {n} tokens")
        init = _ints(has_initial_states, "has_initial_states")
        if len(init) < R:
            raise ValueError("has_initial_states is shorter than state_indices")
        reqs = [(sids[r], qsl[r], qsl[r + 1], bool(init[r]), 0) for r in range(R)]
    elif mode == "decode":
        if len(sids) < n:
            raise ValueError("state_indices is shorter than the decode row count")
        sids = sids[:n]
        init = [True] * n if has_initial_states is None else _ints(has_initial_states, "has_initial_states")
        if len(init) < n:
            raise ValueError("has_initial_states is shorter than the decode row count")
        reqs = [(sids[r], r, r + 1, bool(init[r]), 0) for r in range(n)]
    else:
        qsl = _ints(query_start_loc, "query_start_loc")
        R = len(sids)
        if len(qsl) < R + 1:
            raise ValueError(f"invalid spec query_start_loc {qsl} for {R} requests and {n} tokens")
        qsl = qsl[: R + 1]
        if qsl[0] != 0 or qsl[-1] > n or any(b < a for a, b in itertools.pairwise(qsl)):
            raise ValueError(f"invalid spec query_start_loc {qsl} for {R} requests and {n} tokens")
        num_acc = _ints(num_accepted_tokens, "num_accepted_tokens")
        if len(num_acc) < R:
            raise ValueError("num_accepted_tokens is shorter than state_indices")
        reqs = [
            (sids[r], qsl[r], qsl[r + 1], True, min(max(num_acc[r] - 1, 0), spec_query_len - 1)) for r in range(R)
        ]
    for sid, *_ in reqs:
        if sid != NULL_BLOCK_ID and not (0 <= sid < slots):
            raise ValueError(f"active state slot {sid} outside [0, {slots})")

    res_dtype, state_dtype = residual.dtype, conv_state.dtype
    w_f = conv_weights.detach().to(device=inputs.device, dtype=torch.float32)
    conv = torch.zeros((n, C), dtype=res_dtype, device=residual.device)
    updates, written = [], set()
    for sid, q0, q1, has_init, slot_off in reqs:
        qlen = q1 - q0
        if qlen <= 0:
            if spec and sid != NULL_BLOCK_ID and L > 0:
                if sid in written:
                    raise ValueError(f"duplicate active PLE state slot {sid}")
                written.add(sid)
                hist = conv_state[sid][slot_off : slot_off + L]
                write_n = min(L - 1, width)
                if write_n > 0:
                    updates.append((sid, hist[1 : 1 + write_n].clone(), write_n))
            continue
        if sid == NULL_BLOCK_ID and not spec:
            continue
        if L > 0 and ((spec and sid != NULL_BLOCK_ID) or (not spec and has_init)):
            start = slot_off if spec else 0
            hist = conv_state[sid][start : start + L]
            hist_f = hist.to(device=inputs.device, dtype=torch.float32)
        else:
            hist = None
            hist_f = torch.zeros((L, C), dtype=torch.float32, device=inputs.device)
        xr = x[q0:q1]
        xf = xr.detach().to(device=inputs.device, dtype=torch.float32)
        combined_f = torch.cat((hist_f, xf), dim=0) if L > 0 else xf
        acc = torch.zeros((qlen, C), dtype=torch.float32, device=inputs.device)
        for k in range(K):
            off = k * dilation
            acc = acc + combined_f[off : off + qlen] * w_f[:, k]
        c32 = acc.to(res_dtype).float()
        conv[q0:q1] = (c32 * torch.sigmoid(c32)).to(res_dtype).to(residual.device)
        if sid != NULL_BLOCK_ID and (L > 0 or spec):
            if sid in written:
                raise ValueError(f"duplicate active PLE state slot {sid}")
            written.add(sid)
            xs = xr.detach().to(device=conv_state.device, dtype=state_dtype)
            hs = hist if hist is not None else torch.zeros((L, C), dtype=state_dtype, device=conv_state.device)
            combined_s = torch.cat((hs, xs), dim=0)
            if spec:
                write_n = min(L + qlen - 1, state_width)
                new_prefix = combined_s[1 : 1 + write_n].clone()
            else:
                write_n = L
                new_prefix = combined_s[qlen : qlen + L].clone()
            updates.append((sid, new_prefix, write_n))
    for sid, new_prefix, write_n in updates:
        row = conv_state[sid]
        row[:write_n] = new_prefix

    if n == 0:
        return
    if outer_residual is None:
        result = conv
    else:
        if token_t is not None:
            old, outer = residual.index_select(0, token_t), outer_residual.index_select(0, token_t)
        else:
            old, outer = residual[:n], outer_residual[:n]
        result = (outer.float() + (old + conv).to(res_dtype).float()).to(res_dtype)
    if token_t is not None:
        residual.index_copy_(0, token_t, result.to(res_dtype))
    else:
        residual[:n].copy_(result.to(res_dtype))


__all__ = ["NULL_BLOCK_ID", "ple_conv"]
