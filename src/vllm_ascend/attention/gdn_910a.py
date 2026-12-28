# SPDX-License-Identifier: Apache-2.0
"""Eager Qwen4Exp GDN using vLLM's per-request conv and recurrent slots.

The caller owns the profile guard and layerwise KV connector wait/save pair.
Supports non-speculative prefill/decode and k=1 speculative verification with
the two-slot SSM rollback and wide conv window used by vLLM's GDN metadata.
"""

import torch
import torch.nn.functional as F

# Optional callback installed by fused_gdn_910a.install(); None keeps this
# module fully standalone and never imports the native loader.
_fused_ssm = None


def _segments(md, num_slots, num_tokens=None, seen=None):
    """Map decode-first non-spec batches to token/state segments."""
    segments = []
    decodes = md.num_decodes
    offset = 0
    if decodes:
        bounds_raw = md.non_spec_query_start_loc[: decodes + 1]
        slots_raw = md.non_spec_state_indices_tensor[:decodes]
        bounds = bounds_raw.tolist() if torch.is_tensor(bounds_raw) else list(bounds_raw)
        slots = slots_raw.tolist() if torch.is_tensor(slots_raw) else list(slots_raw)
        if len(bounds) != decodes + 1 or len(slots) != decodes or bounds[0] != 0:
            raise ValueError("incomplete GDN decode metadata")
        for i, slot in enumerate(slots):
            if bounds[i + 1] - bounds[i] not in (0, 1):
                raise ValueError("expected single-token GDN decode")
            segments.append((bounds[i], bounds[i + 1], slot, True))
        offset = bounds[-1]
    if md.num_prefills:
        starts = getattr(md, "prefill_query_start_loc", None)
        slots = getattr(md, "prefill_state_indices", None)
        flags = getattr(md, "prefill_has_initial_state", None)
        if starts is None and getattr(md, "non_spec_query_start_loc", None) is not None:
            starts = md.non_spec_query_start_loc[decodes:] - offset if decodes else md.non_spec_query_start_loc
        if slots is None and getattr(md, "non_spec_state_indices_tensor", None) is not None:
            slots = md.non_spec_state_indices_tensor[decodes:]
        if flags is None and getattr(md, "has_initial_state", None) is not None:
            flags = md.has_initial_state
            if decodes and len(flags) >= md.num_prefills + decodes:
                flags = flags[decodes : decodes + md.num_prefills]
        if starts is None or slots is None or flags is None:
            raise ValueError("incomplete GDN prefill metadata")
        starts = starts.tolist() if torch.is_tensor(starts) else list(starts)
        slots = slots.tolist() if torch.is_tensor(slots) else list(slots)
        flags = flags.tolist() if torch.is_tensor(flags) else list(flags)
        if len(starts) != md.num_prefills + 1 or starts[0] != 0 or min(len(slots), len(flags)) < md.num_prefills:
            raise ValueError("incomplete GDN prefill metadata")
        for i in range(md.num_prefills):
            segments.append((offset + starts[i], offset + starts[i + 1], slots[i], flags[i]))
        offset += starts[-1]
    expected = md.num_actual_tokens if num_tokens is None else num_tokens
    if offset != expected:
        raise ValueError("GDN segments do not cover the live token range")
    # Validate all slots before mutating any state. Zero is NULL_BLOCK_ID.
    seen = set() if seen is None else seen
    for start, end, slot, _ in segments:
        if end < start:
            raise ValueError("non-monotonic GDN query boundaries")
        if start == end:
            continue
        if not 0 < slot < num_slots or slot in seen:
            raise ValueError(f"invalid or reused GDN state slot {slot}")
        seen.add(slot)
    return segments


def _sum_head_tile(x):
    halves = x.square().reshape(*x.shape[:-1], 2, 64).sum(-1)
    return halves[..., :1] + halves[..., 1:]


def _sum_squares(x):
    """Sum the squared FP32 values of each GDN head, keeping the last dimension."""
    if x.shape[-1] != 128 or not x.numel():
        return x.square().sum(-1, keepdim=True)
    # On dav-c100 two 64-lane partials alone still varied at 10 head
    # rows. Bound the reduction, not the token sequence or the SSM state.
    if x.numel() <= 8 * 128:
        return _sum_head_tile(x)
    tiles = x.reshape(-1, 128).split(8)
    return torch.cat([_sum_head_tile(tile) for tile in tiles]).reshape(*x.shape[:-1], 1)


def _gated_norm(norm, x, z):
    if norm.group_size not in (None, x.shape[-1]) or norm.activation not in ("sigmoid", "silu", "swish"):
        raise NotImplementedError("unsupported GDN gate or normalization group")
    gate = torch.sigmoid(z.float()) if norm.activation == "sigmoid" else F.silu(z.float())
    if not norm.norm_before_gate:
        x = x * gate
    mean = _sum_squares(x) * (1.0 / 128) if x.shape[-1] == 128 else x.square().mean(-1, keepdim=True)
    y = x * torch.rsqrt(mean + norm.eps) * norm.weight.float()
    return y * gate if norm.norm_before_gate else y


def _conv_module(layer):
    return getattr(layer.conv1d, "base_layer", layer.conv1d)


def _conv_output(layer, module, history, qkv, tokens):
    """Depthwise causal conv over ``history + qkv``; returns window and y."""
    window = torch.cat((history, qkv), dim=0)
    taps = module.weight.reshape(qkv.shape[1], layer.conv_kernel_size).float()
    # Depthwise convolution without grouped Conv1D. Accumulate in FP32.
    activations = torch.zeros_like(qkv, dtype=torch.float32)
    for j in range(layer.conv_kernel_size):
        activations.add_(window[j : j + tokens].float() * taps[:, j])
    if module.bias is not None:
        activations.add_(module.bias.float())
    return window, F.silu(activations).to(qkv.dtype)


def _prepare_vectors(y, heads, key_heads, dk, dv):
    tokens = len(y)
    ratio = heads // key_heads
    q, k, v = y.split([key_heads * dk, key_heads * dk, heads * dv], dim=-1)

    def normalized(x):
        x = x.reshape(tokens, key_heads, dk).float()
        x = x * torch.rsqrt(_sum_squares(x) + 1e-6)
        return x.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(tokens, heads, dk)

    q = normalized(q) * (dk**-0.5)
    k = normalized(k)
    v = v.reshape(tokens, heads, dv).float()
    return q, k, v


def _prepare_gates(layer, b, a):
    decay = torch.exp(-layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias.float()))
    beta = torch.sigmoid(b.float())
    return decay, beta


def _prepare_qkv(layer, y, b, a, heads, key_heads, dk, dv):
    return (*_prepare_vectors(y, heads, key_heads, dk, dv), *_prepare_gates(layer, b, a))


def _ssm_run(state, q, k, v, decay, beta, store_prefix=None):
    """Run the delta-rule recurrence; optionally store every intermediate state."""
    if _fused_ssm is not None:
        output = _fused_ssm(state, q, k, v, decay, beta, store_prefix)
        if output is not None:
            return output
    return _ssm_eager(state, q, k, v, decay, beta, store_prefix)


def _ssm_eager(state, q, k, v, decay, beta, store_prefix=None):
    """Reference recurrence, also used for an isolated same-input check."""
    outputs = []
    for i in range(len(v)):
        state.mul_(decay[i, :, None, None])
        key = k[i, :, None, :]
        delta = (v[i] - (state * key).sum(-1)) * beta[i, :, None]
        state.add_(delta.unsqueeze(-1) * key)
        outputs.append((state * q[i, :, None, :]).sum(-1))
        if store_prefix is not None:
            store_prefix(i, state)
    return torch.stack(outputs, dim=0)


def _recurrent(layer, conv, state, qkv, b, a, initial, *, conv_offset=0, spec_conv=False, store=None, slots=None):
    """Run one request; non-spec uses a narrow conv view, spec a wide window."""
    if not initial and not spec_conv and 2 <= len(qkv) <= 16:
        prompt = getattr(layer, "_ri_prompt_910a", None)
        if prompt is not None and store is None and not conv_offset:
            return prompt(conv, state, qkv, b, a)
    pages = getattr(layer, "_ri_pages_910a", None)
    if pages is not None and initial and slots is not None and (len(qkv) == 1 or (spec_conv and len(qkv) == 2)):
        # This path owns both writes. Pass validated physical slots, not the
        # request-specific conv/SSM addresses or the eager store callback.
        return pages(slots, conv_offset, qkv, b, a)
    ri = getattr(layer, "_ri_recurrent_910a", None)
    if ri is not None and initial and (len(qkv) == 1 or (spec_conv and len(qkv) == 2)):
        return ri(conv, state, qkv, b, a, conv_offset=conv_offset, spec_conv=spec_conv, store=store)
    tokens = len(qkv)
    heads, dv, dk = state.shape
    key_heads = layer.num_k_heads // layer.tp_size
    module = _conv_module(layer)
    keep = layer.conv_kernel_size - 1
    hist_view = conv[conv_offset : conv_offset + keep]
    hist = hist_view if initial else torch.zeros_like(hist_view)
    window, y = _conv_output(layer, module, hist, qkv, tokens)
    q, k, v, decay, beta = _prepare_qkv(layer, y, b, a, heads, key_heads, dk, dv)
    ssm = state.float().clone() if initial else torch.zeros_like(state, dtype=torch.float32)
    output = _ssm_run(ssm, q, k, v, decay, beta, store_prefix=store)
    if spec_conv:
        conv[: layer.conv_kernel_size - 2 + tokens].copy_(window[1:])
    else:
        conv.copy_(window[tokens:])
    if store is None:
        state.copy_(ssm)
    return output


def _as_list(value, cast=int):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().to("cpu").reshape(-1).tolist()
    return [cast(v) for v in value]


def _conv_layout(layer, conv, ssm, channels):
    keep = layer.conv_kernel_size - 1
    if conv.ndim != 3 or conv.shape[0] != ssm.shape[0]:
        raise ValueError("unexpected GDN conv/SSM state shapes")
    s1, s2 = conv.shape[1:]
    sd = s2 == channels and s1 >= keep
    ds = s1 == channels and s2 >= keep
    if not sd and not ds:
        raise ValueError("unexpected GDN conv cache layout")
    if sd and not ds:
        dim_first, state_len = False, s1
    elif ds and not sd:
        dim_first, state_len = True, s2
    else:
        try:
            from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

            dim_first = bool(is_conv_state_dim_first())
        except ImportError:
            dim_first = False
        state_len = s2 if dim_first else s1
    if state_len > keep + 1:
        raise NotImplementedError("910A GDN only supports non-spec or k=1 conv windows")
    return conv if not dim_first else conv.transpose(1, 2)


def _forward_spec(layer, md, conv_buf, ssm, mixed_qkv, b, a, z, core_attn_out):
    n, keep = md.num_actual_tokens, layer.conv_kernel_size - 1
    heads, dv = ssm.shape[1:3]
    if getattr(layer, "num_spec", None) not in (None, 0, 1):
        raise NotImplementedError("910A GDN only supports k=1 speculative rollback")
    if conv_buf.shape[1] != keep + 1:
        raise NotImplementedError("910A GDN k=1 rollback requires a wide conv window")
    num_spec = int(md.num_spec_decodes)
    if num_spec <= 0:
        raise ValueError("speculative GDN metadata has no spec decodes")
    num_slots = len(ssm)
    spec_qsl = _as_list(getattr(md, "spec_query_start_loc", None))
    spec_state = getattr(md, "spec_state_indices_tensor", None)
    state_rows = spec_state.detach().to("cpu").tolist() if torch.is_tensor(spec_state) else spec_state
    accepted = _as_list(getattr(md, "num_accepted_tokens", None))
    if spec_qsl is None or spec_state is None or accepted is None:
        raise ValueError("incomplete speculative GDN metadata")
    if len(spec_qsl) < num_spec + 1:
        raise ValueError("spec_query_start_loc is too short")
    if len(state_rows) < num_spec:
        raise ValueError("missing GDN state rows for speculative requests")
    if torch.is_tensor(spec_state):
        if spec_state.ndim != 2 or spec_state.shape[1] != 2:
            raise NotImplementedError("910A GDN only supports k=1 (two SSM slots per row)")
    elif any(len(row) != 2 for row in state_rows[:num_spec]):
        raise NotImplementedError("910A GDN only supports k=1 (two SSM slots per row)")
    if len(accepted) < num_spec:
        raise ValueError("num_accepted_tokens is too short")
    if spec_qsl[0] != 0:
        raise ValueError("spec_query_start_loc must start at 0")

    seen = set()
    spec_rows = []
    for i in range(num_spec):
        start, end = spec_qsl[i], spec_qsl[i + 1]
        if end < start:
            raise ValueError("non-monotonic spec_query_start_loc")
        tokens = end - start
        if tokens > 2:
            raise NotImplementedError("910A GDN only supports k=1 (at most 2 tokens per row)")
        if tokens == 0:
            continue
        slots = state_rows[i]
        if len(slots) < 2:
            raise ValueError("missing k=1 SSM state slots")
        s0, s1 = int(slots[0]), int(slots[1])
        if not 0 < s0 < num_slots or not 0 < s1 < num_slots:
            raise ValueError("invalid GDN state slot in speculative metadata")
        if s0 == s1 or s0 in seen or s1 in seen:
            raise ValueError("reused GDN state slot in speculative metadata")
        acc = int(accepted[i])
        if acc not in (1, 2):
            if acc > 2:
                raise NotImplementedError("910A GDN only supports k=1 accepted counts (1 or 2)")
            raise ValueError(f"invalid GDN accepted token count {acc}")
        seen.update((s0, s1))
        spec_rows.append((start, end, (s0, s1), acc))
    spec_total = spec_qsl[num_spec]
    if spec_total != md.num_spec_decode_tokens or spec_total > n:
        raise ValueError("inconsistent GDN speculative token range")

    has_non_spec = bool(md.num_prefills or md.num_decodes)
    if has_non_spec:
        spec_indices = _as_list(getattr(md, "spec_token_indx", None))
        ns_indices = _as_list(getattr(md, "non_spec_token_indx", None))
        if spec_indices is None or ns_indices is None:
            raise ValueError("mixed speculative GDN metadata lacks token indices")
        ns_total = len(ns_indices)
        if len(spec_indices) < spec_total:
            raise ValueError("spec_token_indx is too short")
        segments = _segments(md, num_slots, num_tokens=ns_total, seen=seen)
        # In eager mode these two maps partition exactly the live input rows.
        # Validate on the host before copying them or mutating any state.
        spec_indices = spec_indices[:spec_total]
        if sorted(spec_indices + ns_indices) != list(range(n)):
            raise ValueError("mixed GDN token indices do not partition the live rows")
        spec_idx = torch.tensor(spec_indices, device=mixed_qkv.device, dtype=torch.long)
        ns_idx = torch.tensor(ns_indices, device=mixed_qkv.device, dtype=torch.long)
        spec_x = mixed_qkv.index_select(0, spec_idx)
        spec_b = b.index_select(0, spec_idx)
        spec_a = a.index_select(0, spec_idx)
        spec_z = z.index_select(0, spec_idx) if z is not None else None
        ns_x = mixed_qkv.index_select(0, ns_idx)
        ns_b = b.index_select(0, ns_idx)
        ns_a = a.index_select(0, ns_idx)
        ns_z = z.index_select(0, ns_idx) if z is not None else None
        spec_out = torch.empty(spec_total, heads, dv, dtype=torch.float32, device=mixed_qkv.device)
        ns_out = torch.empty(ns_total, heads, dv, dtype=torch.float32, device=mixed_qkv.device)
    else:
        if spec_total != n:
            raise ValueError("speculative GDN rows must cover num_actual_tokens")
        segments = []
        ns_total = 0
        spec_x, spec_b, spec_a = mixed_qkv[:spec_total], b[:spec_total], a[:spec_total]
        spec_z = z[:spec_total] if z is not None else None
        spec_out = torch.empty(spec_total, heads, dv, dtype=torch.float32, device=mixed_qkv.device)

    # Process all state updates only after metadata and slots are validated.
    tail = getattr(layer, "_ri_gdn_tail_910a", None)
    if tail is not None:
        if has_non_spec or num_spec != 1 or len(spec_rows) != 1 or spec_rows[0][:2] != (0, n) or n != len(mixed_qkv):
            raise ValueError("GDN tail requires a single unpadded verification span")
        _, _, slots, acc = spec_rows[0]
        tail(slots, acc - 1, mixed_qkv, b, a, z, core_attn_out)
        return
    for start, end, slots, acc in spec_rows:
        offset = acc - 1

        def _store(i, state, slots=slots):
            ssm[slots[i]].copy_(state)

        # vLLM keeps the per-sequence conv window in column 0's slot; the SSM
        # state after token t is stored in column t and resumed from column
        # accepted-1.
        output = _recurrent(
            layer,
            conv_buf[slots[0]],
            ssm[slots[offset]],
            spec_x[start:end],
            spec_b[start:end].reshape(-1, heads),
            spec_a[start:end].reshape(-1, heads),
            True,
            conv_offset=offset,
            spec_conv=True,
            store=_store,
            slots=slots,
        )
        if spec_z is not None:
            output = _gated_norm(layer.norm, output, spec_z[start:end].reshape_as(output))
        spec_out[start:end].copy_(output)

    if has_non_spec:
        for start, end, slot, initial in segments:
            if start == end:
                continue
            output = _recurrent(
                layer,
                conv_buf[slot, :keep],
                ssm[slot],
                ns_x[start:end],
                ns_b[start:end].reshape(-1, heads),
                ns_a[start:end].reshape(-1, heads),
                initial,
                slots=(slot,),
            )
            if ns_z is not None:
                output = _gated_norm(layer.norm, output, ns_z[start:end].reshape_as(output))
            ns_out[start:end].copy_(output)
        if spec_total:
            core_attn_out.index_copy_(
                0, spec_idx, spec_out.reshape_as(core_attn_out[:spec_total]).to(core_attn_out.dtype)
            )
        if ns_total:
            core_attn_out.index_copy_(
                0, ns_idx, ns_out.reshape_as(core_attn_out[:ns_total]).to(core_attn_out.dtype)
            )
    else:
        if spec_total:
            core_attn_out[:spec_total].copy_(spec_out.reshape_as(core_attn_out[:spec_total]))


def forward_core_910a(layer, mixed_qkv, b, a, core_attn_out, z=None, *, metadata):
    md = metadata
    if getattr(layer, "use_gdn_recoverssm", False) or getattr(layer, "use_replayssm", False):
        raise NotImplementedError("910A GDN cannot consume RecoverSSM or ReplaySSM pages")
    if getattr(layer, "enable_fused_gdn_spec_decode", False):
        raise NotImplementedError("fused speculative GDN decode is not supported on 910A")
    if md.checkpoint is not None or getattr(md, "flashinfer_checkpoint_plan", None) is not None:
        raise NotImplementedError("910A GDN prefix-cache checkpoints are not supported")
    if (
        getattr(getattr(layer, "out_proj", None), "pcp_group", None) is not None
        or getattr(layer, "beta_scale", 1.0) != 1.0
        or layer.activation not in ("silu", "swish")
    ):
        raise NotImplementedError("expected non-PCP Qwen4 GDN with SiLU and unscaled beta")
    conv, ssm = layer.kv_cache
    heads = layer.num_v_heads // layer.tp_size
    key_heads = layer.num_k_heads // layer.tp_size
    dv, dk = layer.head_v_dim, layer.head_k_dim
    channels = 2 * key_heads * dk + heads * dv
    if (
        not key_heads
        or heads % key_heads
        or mixed_qkv.shape[1] != channels
        or ssm.shape[1:] != (heads, dv, dk)
        or conv.shape[0] != ssm.shape[0]
    ):
        raise ValueError("GDN state shape or TP split is inconsistent with projections")
    conv_buf = _conv_layout(layer, conv, ssm, channels)
    keep = layer.conv_kernel_size - 1
    n = md.num_actual_tokens
    if not 0 <= n <= len(mixed_qkv):
        raise ValueError("invalid GDN live-token count")

    has_spec = bool(
        getattr(md, "num_spec_decodes", 0)
        or getattr(md, "num_spec_decode_tokens", 0)
        or getattr(md, "spec_sequence_masks", None) is not None
        or getattr(md, "spec_state_indices_tensor", None) is not None
        or getattr(md, "spec_query_start_loc", None) is not None
    )
    if has_spec:
        _forward_spec(layer, md, conv_buf, ssm, mixed_qkv, b, a, z, core_attn_out)
        return

    segments = _segments(md, len(ssm))
    tail = getattr(layer, "_ri_gdn_tail_910a", None)
    if tail is not None and not md.num_prefills:
        if n != 1 or len(mixed_qkv) != n or len(segments) != 1 or segments[0][:2] != (0, 1):
            raise ValueError("GDN tail requires a single AR step")
        tail((segments[0][2],), 0, mixed_qkv, b, a, z, core_attn_out)
        return
    for start, end, slot, initial in segments:
        if start == end:
            continue
        rows = slice(start, end)
        output = _recurrent(
            layer,
            conv_buf[slot, :keep],
            ssm[slot],
            mixed_qkv[rows],
            b[rows].reshape(-1, heads),
            a[rows].reshape(-1, heads),
            initial,
            slots=(slot,),
        )
        if z is not None:
            output = _gated_norm(layer.norm, output, z[rows].reshape_as(output))
        core_attn_out[rows].copy_(output.reshape_as(core_attn_out[rows]))
