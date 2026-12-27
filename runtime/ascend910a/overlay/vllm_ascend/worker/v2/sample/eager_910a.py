# SPDX-License-Identifier: Apache-2.0
"""Eager implementations of vLLM 0.35 sampler operations without Triton.

Keep the original Sampler, request state, processing order, and logprob API.
Opt-in processors use host tensors; the greedy path keeps the vocab on device.
"""

import itertools

import numpy as np
import torch


def bincount(
    expanded_idx_mapping,
    all_token_ids,
    prompt_len,
    prefill_len,
    prompt_bin_mask,
    output_bin_counts,
    max_prefill_len,
):
    vocab = output_bin_counts.shape[1]
    for req in expanded_idx_mapping.tolist():
        if req < 0:
            continue
        n = int(prefill_len[req])
        split = int(prompt_len[req])
        if not 0 <= split <= n <= min(max_prefill_len, all_token_ids.shape[1]):
            raise ValueError("invalid prompt/prefill lengths")
        tokens = all_token_ids[req, :n].cpu().long()
        if ((tokens < 0) | (tokens >= vocab)).any():
            raise ValueError("invalid token in penalty history")
        # Deduplicate before summing bits; bit 31 is signed in the packed mask.
        ids = tokens[:split].unique()
        mask = torch.zeros(prompt_bin_mask.shape[1], dtype=torch.int64, device="cpu")
        mask.scatter_add_(0, ids // 32, 1 << (ids % 32))
        prompt_bin_mask[req].copy_(mask.int())
        output_bin_counts[req].copy_(torch.bincount(tokens[split:], minlength=vocab).int())


def apply_penalties(
    logits,
    expanded_idx_mapping,
    token_ids,
    expanded_local_pos,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    prompt_bin_mask,
    output_bin_counts,
):
    bits = torch.arange(32, device="cpu")
    for i, req in enumerate(expanded_idx_mapping.tolist()):
        if req < 0:
            continue
        rep, freq, pres = (
            float(repetition_penalty[req]),
            float(frequency_penalty[req]),
            float(presence_penalty[req]),
        )
        if (rep, freq, pres) == (1.0, 0.0, 0.0):
            continue
        counts = output_bin_counts[req].cpu().clone()
        n = int(expanded_local_pos[i])
        if n:
            prev = token_ids[i - n + 1 : i + 1].cpu().long()
            counts.scatter_add_(0, prev, torch.ones_like(prev, dtype=counts.dtype))
        seen = counts > 0
        row = logits[i].cpu().float()
        if rep != 1.0:
            mask = ((prompt_bin_mask[req].cpu()[:, None] >> bits) & 1).flatten()[: row.numel()]
            scale = torch.where(mask.bool() | seen, rep, 1.0)
            row = torch.where(row > 0, row / scale, row * scale)
        logits[i].copy_(row - freq * counts - pres * seen)


def apply_logit_bias(
    logits,
    expanded_idx_mapping,
    pos,
    num_allowed_token_ids,
    allowed_token_ids,
    num_logit_bias,
    logit_bias_token_ids,
    logit_bias,
    min_lens,
    num_stop_token_ids,
    restore_when_all_masked,
    stop_token_ids,
    check_all_masked_rows=False,
):
    for i, req in enumerate(expanded_idx_mapping.tolist()):
        if req < 0:
            continue
        row = logits[i].cpu()
        n = int(num_allowed_token_ids[req])
        if n:
            ids = allowed_token_ids[req, :n].cpu().long()
            saved = row[ids]
            row.fill_(-torch.inf)
            row[ids] = saved
        n = int(num_logit_bias[req])
        if n:
            row[logit_bias_token_ids[req, :n].cpu().long()] += logit_bias[req, :n].cpu()
        n = int(num_stop_token_ids[req])
        if n and int(pos[i]) + 1 < int(min_lens[req]):
            ids = stop_token_ids[req, :n].cpu().long()
            saved = row[ids]
            row[ids] = -torch.inf
            if check_all_masked_rows and bool(restore_when_all_masked[req]) and row.isneginf().all():
                finite = saved.isfinite()
                row[ids[finite]] = saved[finite]
        logits[i].copy_(row)


def apply_bad_words(
    logits,
    expanded_idx_mapping,
    bad_word_token_ids,
    bad_word_offsets,
    num_bad_words,
    all_token_ids,
    prompt_len,
    total_len,
    input_ids,
    expanded_local_pos,
    max_num_bad_words,
):
    for i, req in enumerate(expanded_idx_mapping.tolist()):
        if req < 0 or not (n := int(num_bad_words[req])):
            continue
        bounds = bad_word_offsets[req, : n + 1].tolist()
        words = bad_word_token_ids[req, : bounds[-1]].tolist()
        start, end = int(prompt_len[req]), int(total_len[req])
        prev = int(expanded_local_pos[i])
        history = all_token_ids[req, max(start, end - len(words)) : end].tolist()
        history += input_ids[i - prev + 1 : i + 1].tolist()
        for a, b in itertools.pairwise(bounds):
            prefix = words[a : b - 1]
            if not prefix or history[-len(prefix) :] == prefix:
                logits[i, words[b - 1]] = -torch.inf


def apply_temperature(logits, expanded_idx_mapping, temperature):
    temp = temperature.index_select(0, expanded_idx_mapping.long()).float()
    logits.div_(torch.where(temp == 0, 1.0, temp)[:, None])


def apply_min_p(logits, expanded_idx_mapping, min_p):
    p = min_p.index_select(0, expanded_idx_mapping.long()).float()
    threshold = logits.float().amax(-1) + p.log()
    logits.masked_fill_(logits < threshold[:, None], -torch.inf)


def apply_top_k_top_p(logits, k, p, has_topp_only_rows=True):
    if k is None and p is None:
        return logits
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    filtered = apply_top_k_top_p_pytorch(
        logits.cpu(), None if k is None else k.cpu(), None if p is None else p.cpu()
    )
    return filtered.to(logits.device)


def _draw32(seed, pos, size, domain=0):
    # Same 4-word Murmur3 counter as the v0.35 Gumbel kernel. Use uint32
    # arrays (not Python scalars) so overflow wraps even on NumPy 2.x.
    h = np.array([domain], dtype=np.uint32)
    for word in (seed, seed >> 32, pos, np.arange(size, dtype=np.uint32)):
        key = np.asarray(word & 0xFFFFFFFF, dtype=np.uint32).reshape(-1) * np.uint32(0xCC9E2D51)
        key = ((key << 15) | (key >> 17)) * np.uint32(0x1B873593)
        h = h ^ key
        h = ((h << 13) | (h >> 19)) * np.uint32(5) + np.uint32(0xE6546B64)
    h ^= 16
    h = (h ^ (h >> 16)) * np.uint32(0x85EBCA6B)
    h = (h ^ (h >> 13)) * np.uint32(0xC2B2AE35)
    return h ^ (h >> 16)


def _noise(seed, pos, size, fp64):
    lo = _draw32(seed, pos, size)
    if fp64:
        hi = _draw32(seed, pos, size, 0x9E3779B9).astype(np.uint64)
        u = ((((hi << 32) | lo) >> 11).astype(np.float64) + 0.5) * 2.0**-53
        return -np.log(-np.log(np.minimum(u, 1.0 - 2.0**-53)))
    u = ((lo.astype(np.float64) + 0.5) * 2.0**-32).astype(np.float32)
    return -np.log(-np.log1p(-np.minimum(u, np.float32(1.0 - 2.0**-24))))


def gumbel_sample(
    logits,
    expanded_idx_mapping,
    temperature,
    seed,
    pos,
    apply_temperature,
    is_drafting,
    logits_cache=None,
    logits_cache_col=None,
    use_fp64=False,
    logits_cache_source=None,
    logits_cache_row_mapping=None,
    bias=None,
):
    n, vocab = logits.shape
    values = logits if bias is None else logits + bias
    mapping = expanded_idx_mapping.tolist()
    temps = temperature.tolist()
    if logits_cache_source is not None and (bias is not None or logits_cache is None):
        raise ValueError("separate draft logits require a cache and no bias")
    if logits_cache is not None:
        src = values if logits_cache_source is None else logits_cache_source
        if src.shape != logits.shape or src.dtype != logits_cache.dtype or logits_cache.shape[-1] < vocab:
            raise ValueError("draft cache shape or dtype mismatch")
        if logits_cache_col is None:
            raise ValueError("draft cache requires column indices")
        cols = logits_cache_col.flatten().tolist()
        if len(cols) == 1:
            cols *= n
        if len(cols) != n:
            raise ValueError("invalid number of draft cache columns")
        for i, req in enumerate(mapping):
            if req < 0:
                continue
            row = req if logits_cache_row_mapping is None else int(logits_cache_row_mapping[req])
            if row >= 0:
                if not 0 <= cols[i] < logits_cache.shape[1]:
                    raise IndexError("invalid draft cache column")
                logits_cache[row, cols[i], :vocab].copy_(src[i])
    if all(req < 0 or temps[req] == 0 for req in mapping):
        return values.argmax(-1).long()
    scores = values.detach().cpu().float().numpy()
    positions, seeds = pos.tolist(), seed.tolist()
    sampled = []
    for i, req in enumerate(mapping):
        row = scores[i]
        if req >= 0 and (temp := temps[req]) != 0:
            if apply_temperature:
                row = row / temp
            step_seed = seeds[req] ^ (cols[i] << 32) if logits_cache is not None else seeds[req]
            step_pos = positions[i] + ((1 << 30) if is_drafting else 0)
            row = row + _noise(step_seed, step_pos, vocab, use_fp64)
        sampled.append(int(row.argmax()))
    return torch.tensor(sampled, device=logits.device, dtype=torch.int64)


def compute_token_logprobs(logits, token_ids):
    return torch.log_softmax(logits.float(), -1).gather(1, token_ids.long())


def compute_topk_scores(
    logits,
    num_logprobs,
    sampled_token_ids,
    cu_num_logits=None,
    logprob_token_ids_state=None,
    expanded_idx_mapping=None,
    max_per_req_token_ids=0,
    logits_mode=False,
):
    from vllm.v1.outputs import LogprobsTensors

    rows = logits.cpu().float()
    sampled = sampled_token_ids.cpu().long().reshape(-1, 1)
    width = max(num_logprobs, max_per_req_token_ids)
    ids = torch.zeros((rows.shape[0], 1 + width), dtype=torch.long, device="cpu")
    ids[:, :1] = sampled
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[:, 1 + num_logprobs :] = False
    if num_logprobs:
        ids[:, 1 : 1 + num_logprobs] = rows.topk(num_logprobs, dim=-1).indices
    if max_per_req_token_ids:
        state = logprob_token_ids_state
        for i, req in enumerate(expanded_idx_mapping.tolist()):
            if req >= 0 and (count := int(state.num_token_ids.gpu[req])):
                ids[i, 1 : 1 + count] = state.token_ids.gpu[req, :count].cpu()
                ids[i, 1 + count :] = 0
                valid[i, : 1 + count] = True
                valid[i, 1 + count :] = False
    scores = rows.gather(1, ids) if logits_mode else compute_token_logprobs(rows, ids)
    ranks = (rows >= rows.gather(1, sampled)).sum(-1)
    tensor_offsets = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=ids.to(logits.device),
        logprobs=scores.masked_fill_(~valid, -torch.inf).to(logits.device),
        selected_token_ranks=ranks.to(logits.device),
        cu_num_generated_tokens=None if tensor_offsets else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if tensor_offsets else None,
    )
