# SPDX-License-Identifier: Apache-2.0
"""Eager 910A hooks for vLLM k=1 MTP speculative decoding.

Supported mode is intentionally narrow: k=1 MTP with a greedy draft, greedy
target sampling (``temperature == 0``), standard rejection sampling and the
regular logprob flattening path.  Everything else raises instead of silently
changing the algorithm.  No Triton kernel or random draw is needed for this
mode; all token-sized work stays in torch tensors on their original device.

Only torch is imported so the module can be loaded offline by the repository
tests as well as by the worker patch.
"""

from __future__ import annotations

import torch


def _cpu_list(value, *, dtype=None):
    if value is None:
        return None
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        if dtype is not None:
            if dtype is int:
                tensor = tensor.to(torch.int64)
            elif dtype is float:
                tensor = tensor.to(torch.float32)
            else:
                tensor = tensor.to(dtype)
        return tensor.tolist()
    if dtype is not None:
        return [dtype(item) for item in value]
    return list(value)


def _flatten_nested(values):
    if values and isinstance(values[0], list):
        return [item for row in values for item in row]
    return values


# ---------------------------------------------------------------------------
# Draft prefill inputs (target_dependent_ar/speculator.py)
# ---------------------------------------------------------------------------
def prepare_prefill_inputs(
    last_token_indices,
    current_draft_step,
    input_buffers,
    input_batch,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    max_num_reqs,
):
    """Eager equivalent of ``_prepare_prefill_inputs_kernel``.

    Shifts each request's target tokens left by one, appends the next token
    (last sampled token for decode, next prefill token for chunked prefill),
    copies the live positions, and pads the draft input buffers for graph use.
    Positions/tokens beyond ``query_len - num_rejected`` are intentionally left
    untouched, matching the kernel.  Only per-request metadata is read on the
    host; token and position slices are copied on their original device.
    """
    num_reqs = int(input_batch.num_reqs)
    max_num_reqs = int(max_num_reqs)
    if num_reqs < 0 or max_num_reqs < 0:
        raise ValueError("num_reqs and max_num_reqs must be non-negative")
    if num_reqs == 0:
        return last_token_indices

    qsl = _cpu_list(input_batch.query_start_loc)
    seq_lens = _cpu_list(input_batch.seq_lens)
    idx_mapping = _cpu_list(input_batch.idx_mapping)
    sampled_counts = _cpu_list(num_sampled)
    rejected_counts = _cpu_list(num_rejected)
    last_sampled_flat = _flatten_nested(_cpu_list(last_sampled))
    next_prefill_flat = _flatten_nested(_cpu_list(next_prefill_tokens))

    if len(qsl) < num_reqs + 1:
        raise ValueError("query_start_loc must cover every request")
    if len(seq_lens) < num_reqs:
        raise ValueError("seq_lens must cover every request")
    if len(idx_mapping) < num_reqs:
        raise ValueError("idx_mapping must cover every request")
    if len(sampled_counts) < num_reqs or len(rejected_counts) < num_reqs:
        raise ValueError("num_sampled/num_rejected must cover every request")

    draft_ids = input_buffers.input_ids
    draft_positions = input_buffers.positions
    draft_qsl = input_buffers.query_start_loc
    draft_seq_lens = input_buffers.seq_lens

    target_ids = input_batch.input_ids
    target_positions = input_batch.positions

    num_tokens = int(target_ids.shape[0])
    if int(draft_ids.shape[0]) < num_tokens:
        raise ValueError("draft input_ids buffer is shorter than the target buffer")

    for req_idx in range(num_reqs):
        query_start = int(qsl[req_idx])
        query_end = int(qsl[req_idx + 1])
        query_len = query_end - query_start
        seq_len = int(seq_lens[req_idx])
        req_state_idx = int(idx_mapping[req_idx])

        if query_start < 0 or query_end < query_start or query_end > num_tokens:
            raise ValueError(f"invalid query span [{query_start}, {query_end}) for request {req_idx}")

        # Query starts and sequence lengths are written for every request,
        # including rows whose state mapping is masked below.
        draft_qsl[req_idx] = query_start
        draft_seq_lens[req_idx] = seq_len

        rejected = int(rejected_counts[req_idx])
        if rejected < 0:
            raise ValueError("num_rejected must be non-negative")
        live_query_len = query_len - rejected
        if req_state_idx < 0:
            # Masked rows do not exist in the upstream kernel's valid input
            # domain; leave their token/position writes untouched.
            continue
        if live_query_len <= 0:
            raise ValueError(
                f"request {req_idx} has no live draft tokens (query_len={query_len}, rejected={rejected})"
            )
        if req_state_idx >= len(last_sampled_flat) or req_state_idx >= len(next_prefill_flat):
            raise IndexError(f"request state index {req_state_idx} is out of range")

        if int(sampled_counts[req_idx]) > 0:
            next_token = int(last_sampled_flat[req_state_idx])
        else:
            next_token = int(next_prefill_flat[req_state_idx])

        if live_query_len > 1:
            draft_ids[query_start : query_start + live_query_len - 1].copy_(
                target_ids[query_start + 1 : query_start + live_query_len]
            )

        last_token_index = query_start + live_query_len - 1
        last_token_indices[req_idx] = last_token_index
        draft_ids[last_token_index] = next_token

        draft_positions[query_start : query_start + live_query_len].copy_(
            target_positions[query_start : query_start + live_query_len]
        )

    # Reset the current draft step.  The kernel stores a scalar at pointer 0.
    if not torch.is_tensor(current_draft_step):
        raise TypeError("current_draft_step must be a tensor")
    current_draft_step.zero_()

    # Pad the draft input buffers.  ``query_end`` is the target batch's total
    # token count, i.e. query_start_loc[num_reqs], not the rejected-trimmed end.
    padded_end = int(qsl[num_reqs])
    if max_num_reqs >= num_reqs:
        draft_qsl[num_reqs : max_num_reqs + 1].fill_(padded_end)
        draft_seq_lens[num_reqs:max_num_reqs].zero_()
        last_token_indices[num_reqs:max_num_reqs].zero_()

    return last_token_indices


# ---------------------------------------------------------------------------
# Draft logits row gather (rejection_sampler.py)
# ---------------------------------------------------------------------------
def gather_draft_sampled(
    input_ids,
    positions,
    logits_indices,
    expanded_idx_mapping,
    expanded_local_pos,
    prefill_len,
):
    """Gather each logits row's token/position and mask draft placeholders.

    Draft rows of requests that have not yet sampled past their prefill are
    marked ``-1`` so the rejection kernels reject them (same condition as the
    upstream kernel).
    """
    num_logits = int(logits_indices.shape[0])
    if num_logits == 0:
        return input_ids.new_empty((0,)), positions.new_empty((0,))

    token_index = logits_indices.long()
    num_input_tokens = int(input_ids.shape[0])
    if int(token_index.min()) < 0 or int(token_index.max()) >= num_input_tokens:
        raise IndexError("logits_indices contains an out-of-range token index")

    token_id = input_ids.index_select(0, token_index.to(input_ids.device))
    pos = positions.index_select(0, token_index.to(positions.device))

    req_state_idx = expanded_idx_mapping.long()
    local_pos = expanded_local_pos.long()
    if req_state_idx.shape[0] != num_logits or local_pos.shape[0] != num_logits:
        raise ValueError("expanded mapping/local position must match the logits rows")

    # Negative entries are masked rows in other eager helpers; treating them as
    # placeholders keeps them from being accepted.  The upstream kernel assumes
    # every row has a valid state index.
    safe_req = req_state_idx.clamp_min(0).to(prefill_len.device)
    req_prefill = prefill_len.index_select(0, safe_req).to(pos.device, torch.int64)
    pos_i64 = pos.to(torch.int64)
    local_i64 = local_pos.to(pos.device, torch.int64)
    is_placeholder = (req_state_idx.to(pos.device) < 0) | ((local_i64 > 0) & (pos_i64 - local_i64 < req_prefill))
    negative = torch.full((), -1, dtype=token_id.dtype, device=token_id.device)
    draft_sampled = torch.where(is_placeholder.to(token_id.device), negative, token_id)
    return draft_sampled, pos


# ---------------------------------------------------------------------------
# Sampled-token flatten (used by rejection_sampler._get_logprobs_tensors)
# ---------------------------------------------------------------------------
def flatten_sampled(
    flat_sampled,
    sampled,
    sampled_stride,
    num_sampled,
    cu_num_logits,
):
    """Copy each request's ``num_sampled`` tokens into the flat logits layout."""
    if flat_sampled.dtype != sampled.dtype:
        raise ValueError("flat_sampled and sampled must have the same dtype")
    if sampled.ndim != 2:
        raise ValueError("sampled must be 2-D [num_reqs, num_speculative_steps + 1]")
    if int(sampled_stride) != int(sampled.stride(0)):
        raise ValueError("sampled_stride does not match sampled.stride(0)")

    cu = _cpu_list(cu_num_logits, dtype=int)
    counts = _cpu_list(num_sampled, dtype=int)
    num_reqs = len(cu) - 1
    if num_reqs < 0:
        raise ValueError("cu_num_logits must have at least one entry")
    if len(counts) < num_reqs:
        raise ValueError("num_sampled must cover every request")
    if num_reqs == 0:
        return flat_sampled
    if cu[0] != 0 or cu[-1] != int(flat_sampled.shape[0]):
        raise ValueError("cu_num_logits must start at 0 and end at num_logits")
    for req_idx in range(num_reqs):
        start, end = cu[req_idx], cu[req_idx + 1]
        count = counts[req_idx]
        if end < start or count < 0 or count > end - start or count > sampled.shape[1]:
            raise ValueError(f"invalid sampled count {count} for request {req_idx}")

    # Vectorized copy stays on the tensors' device; only the tiny request
    # boundary/count arrays were inspected on the host above.
    device = flat_sampled.device
    cu_t = torch.tensor(cu, dtype=torch.long, device=device)
    counts_t = torch.tensor(counts[:num_reqs], dtype=torch.long, device=device)
    lengths = cu_t[1:] - cu_t[:-1]
    row_idx = torch.repeat_interleave(torch.arange(num_reqs, device=device), lengths)
    row_start = torch.repeat_interleave(cu_t[:-1], lengths)
    local_pos = torch.arange(flat_sampled.shape[0], device=device) - row_start
    valid = local_pos < counts_t.index_select(0, row_idx)
    flat_index = torch.nonzero(valid, as_tuple=True)[0]
    if flat_index.numel():
        rows = row_idx.index_select(0, flat_index)
        cols = local_pos.index_select(0, flat_index)
        flat_sampled[flat_index] = sampled.to(device)[rows, cols].to(flat_sampled.dtype)
    return flat_sampled


class _EagerKernel:
    """Expose an eager callable through the upstream ``kernel[grid](...)`` API."""

    def __init__(self, fn):
        self._fn = fn

    def __getitem__(self, grid):
        del grid

        def launch(*args, **kwargs):
            kwargs.pop("num_warps", None)
            return self._fn(*args, **kwargs)

        return launch


flatten_sampled_kernel = _EagerKernel(flatten_sampled)


# ---------------------------------------------------------------------------
# Standard rejection sampling: k=1, greedy draft, greedy target
# ---------------------------------------------------------------------------
def rejection_sample(
    target_logits: torch.Tensor,
    draft_logits_cache,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor | None,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    contexts: torch.Tensor | None = None,
    watermarking: torch.Tensor | None = None,
    watermarking_skip_mask: torch.Tensor | None = None,
    watermark_key: int | None = None,
    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
    skip_masked_vocab_blocks: bool = False,
    draft_temperature: torch.Tensor | None = None,
):
    """Greedy standard rejection sampling for k=1 MTP with a greedy draft.

    Returns ``(sampled, num_sampled)`` with the upstream contract:
    ``sampled`` is ``[num_reqs, 2]`` (int64) and ``num_sampled`` is
    ``[num_reqs]`` (int32: 2 when the draft matched the target argmax,
    1 otherwise).  Greedy target sampling makes the rejected-token resample
    equal to the target argmax, so no random draw or residual distribution is
    needed.  ``num_rejected`` is derived later by
    ``get_num_sampled_and_rejected`` from ``cu_num_logits - num_sampled``.
    """
    del expanded_local_pos, pos, seed
    if int(num_speculative_steps) != 1:
        raise NotImplementedError("910A MTP speculative decoding supports only k=1")
    if draft_logits_cache is not None:
        raise NotImplementedError("910A MTP supports only greedy drafting (no draft logits)")
    if draft_temperature is not None and draft_temperature.shape != temperature.shape:
        raise ValueError("draft_temperature and temperature must have the same shape")
    if use_fp64:
        raise NotImplementedError("910A MTP supports only greedy target sampling")
    if synthetic_conditional_rates is not None:
        raise NotImplementedError("synthetic rejection sampling is not supported on 910A")
    if use_block_verification:
        raise NotImplementedError("block verification is not supported on 910A")
    if int(fly_window_size) != 0:
        raise NotImplementedError("FLy rejection sampling is not supported on 910A")
    if (
        contexts is not None
        or watermarking is not None
        or watermarking_skip_mask is not None
        or watermark_key is not None
    ):
        raise NotImplementedError("watermarking is not supported on 910A")
    del skip_masked_vocab_blocks, fly_entropy_threshold, fly_entropy_top_k

    if target_logits.ndim != 2 or target_logits.shape[1] <= 0:
        raise ValueError("target_logits must be 2-D [num_logits, vocab]")
    num_logits, _ = target_logits.shape
    if int(draft_sampled.shape[0]) != num_logits:
        raise ValueError("draft_sampled must have one entry per logits row")
    if int(expanded_idx_mapping.shape[0]) != num_logits:
        raise ValueError("expanded_idx_mapping must have one entry per logits row")

    cu = _cpu_list(cu_num_logits, dtype=int)
    if len(cu) < 1 or cu[0] != 0 or cu[-1] != num_logits:
        raise ValueError("cu_num_logits must start at 0 and end at num_logits")
    num_reqs = len(cu) - 1
    for req_idx in range(num_reqs):
        span = cu[req_idx + 1] - cu[req_idx]
        if span not in (1, 2):
            raise NotImplementedError(f"k=1 MTP expects one target row plus at most one draft row, got span {span}")

    device = draft_sampled.device
    if num_reqs == 0:
        return (
            torch.zeros((0, 2), dtype=torch.int64, device=device),
            torch.ones((0,), dtype=torch.int32, device=device),
        )

    idx = _cpu_list(idx_mapping, dtype=int)
    if len(idx) < num_reqs:
        raise ValueError("idx_mapping must cover every request")
    temps = _cpu_list(temperature)
    # The default vLLM sampling state shares the target and draft buffers.
    draft_temps = None if draft_temperature is temperature else _cpu_list(draft_temperature)
    if not temps:
        raise ValueError("temperature must not be empty")
    for req_idx in range(num_reqs):
        state_idx = idx[req_idx]
        if state_idx < 0 or state_idx >= len(temps):
            raise IndexError(f"invalid request state index {state_idx}")
        if float(temps[state_idx]) != 0.0:
            raise NotImplementedError(
                "910A MTP supports only greedy target sampling (temperature == 0), "
                f"got temperature={temps[state_idx]} for request {req_idx}"
            )
        if draft_temps is not None and float(draft_temps[state_idx]) != 0.0:
            raise NotImplementedError("910A MTP supports only greedy drafting (draft_temperature == 0)")

    logits_device = target_logits.device
    if target_logits.dtype.is_floating_point:
        safe_logits = torch.where(
            torch.isnan(target_logits),
            torch.full_like(target_logits, float("-inf")),
            target_logits,
        )
    else:
        safe_logits = target_logits
    # First-index tie breaking and NaN-as--inf match greedy_argmax/_compute_global_target_argmax.
    row_argmax = torch.argmax(safe_logits, dim=-1).to(torch.int64)

    cu_t = torch.tensor(cu, dtype=torch.long, device=logits_device)
    row0 = cu_t[:-1]
    has_draft = (cu_t[1:] - row0) == 2
    argmax0 = row_argmax.index_select(0, row0)
    draft_row = (row0 + 1).clamp_max(max(num_logits - 1, 0))
    draft_token = draft_sampled.to(logits_device).to(torch.int64).index_select(0, draft_row)
    accepted = has_draft & (draft_token >= 0) & (draft_token == argmax0)

    sampled = torch.zeros((num_reqs, 2), dtype=torch.int64, device=device)
    sampled[:, 0] = argmax0.to(device)
    bonus = row_argmax.index_select(0, draft_row).to(device)
    sampled[:, 1] = torch.where(accepted.to(device), bonus, torch.zeros_like(bonus))
    num_sampled = torch.ones((num_reqs,), dtype=torch.int32, device=device)
    num_sampled = num_sampled + accepted.to(device=device, dtype=torch.int32)
    return sampled, num_sampled
