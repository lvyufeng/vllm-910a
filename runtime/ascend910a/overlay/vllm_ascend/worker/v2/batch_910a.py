# SPDX-License-Identifier: Apache-2.0
"""TP-only, eager equivalents of v0.35 request and block-table kernels.

Use the runner's device state rather than a second long-lived CPU mirror.
The CPU copy of num_computed_tokens_np is optimistic after draft rejection.
"""

import torch


def compute_token_to_req_indices(query_start_loc, out, num_mapped_tokens, num_tokens):
    # The CPU mirror has the same total, but not necessarily the same split
    # when speculative verification has adjusted the query lengths on device.
    ends = query_start_loc[1:].cpu().contiguous()
    mapped = torch.arange(num_mapped_tokens, dtype=ends.dtype, device="cpu")
    if num_mapped_tokens and (not len(ends) or int(ends[-1]) < num_mapped_tokens):
        raise ValueError("query boundaries do not cover all mapped tokens")
    out[:num_mapped_tokens].copy_(torch.searchsorted(ends, mapped, right=True))
    out[num_mapped_tokens:num_tokens].zero_()
    return out[:num_tokens]


class EagerBlockZeroer:
    """Zero only the addressed manager blocks of each attention cache view."""

    def __init__(self, groups, context, num_blocks, device):
        self.views = []
        self.num_blocks = num_blocks
        for group in groups:
            for name in group.layer_names:
                kv = context[name].kv_cache
                if kv.device.type != device.type:
                    continue
                if group.kernel_block_stride:
                    kv = group.map_kv_cache_to_manager_blocks(kv, num_blocks)
                ratio, remainder = divmod(kv.shape[0], num_blocks)
                if not ratio or remainder:
                    raise ValueError(f"{name}: incompatible 910A KV page layout")
                self.views.append((kv, ratio))

    def zero_block_ids(self, block_ids):
        for block in block_ids:
            if not 0 <= block < self.num_blocks:
                raise IndexError(f"invalid KV manager block {block}")
            for kv, ratio in self.views:
                kv[block * ratio : (block + 1) * ratio].zero_()

    def warmup(self, num_kv_blocks):
        if num_kv_blocks:
            self.zero_block_ids([0])


def prepare_prefill_inputs(
    input_ids, next_prefill_tokens, idx_mapping, query_start_loc, all_token_ids, prefill_len, num_computed_tokens
):
    boundaries = query_start_loc.tolist()
    lengths, computed = prefill_len.tolist(), num_computed_tokens.tolist()
    for i, req in enumerate(idx_mapping.tolist()):
        if req < 0 or computed[req] >= lengths[req]:
            continue
        begin, end = boundaries[i : i + 2]
        pos = computed[req]
        length = min(end - begin, lengths[req] - pos)
        input_ids[begin : begin + length].copy_(all_token_ids[req, pos : pos + length])
        pos += length
        n = min(next_prefill_tokens.shape[0], lengths[req] - pos)
        next_prefill_tokens[:, req].zero_()
        if n:
            next_prefill_tokens[:n, req].copy_(all_token_ids[req, pos : pos + n])


def prepare_pos_seq_lens(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens):
    boundaries = query_start_loc.tolist()
    computed = num_computed_tokens.tolist()
    positions = torch.zeros(boundaries[len(idx_mapping)], dtype=pos.dtype, device="cpu")
    lengths = torch.zeros_like(seq_lens, device="cpu")
    for i, req in enumerate(idx_mapping.tolist()):
        if req < 0:
            continue
        start, end = boundaries[i : i + 2]
        lengths[i] = computed[req] + end - start
        positions[start:end] = torch.arange(computed[req], int(lengths[i]), device="cpu")
    pos[: len(positions)].copy_(positions)
    seq_lens.copy_(lengths)


def combine_sampled_and_draft_tokens(
    input_ids,
    idx_mapping,
    last_sampled_tokens,
    query_start_loc,
    seq_lens,
    prefill_len,
    draft_tokens,
    cu_num_logits,
    num_logits,
    num_new_sampled_tokens=1,
):
    if num_new_sampled_tokens not in (0, 1):
        raise ValueError("expected zero or one bonus token")
    indices = torch.empty(num_logits, dtype=torch.long, device="cpu")
    bounds, offsets = query_start_loc.tolist(), cu_num_logits.tolist()
    lengths, prefill = seq_lens.tolist(), prefill_len.tolist()
    for i, req in enumerate(idx_mapping.tolist()):
        a, b = offsets[i : i + 2]
        end = bounds[i + 1]
        start = end - (b - a)
        indices[a:b] = torch.arange(start, end, device="cpu")
        if req < 0 or lengths[i] <= prefill[req] or a == b:
            continue
        if num_new_sampled_tokens and lengths[i] - (b - a) >= prefill[req]:
            input_ids[start : start + 1].copy_(last_sampled_tokens[req].reshape(1))
        n = b - a - num_new_sampled_tokens
        if n > 0:
            input_ids[end - n : end].copy_(draft_tokens[req, :n])
    return indices.to(input_ids.device)


def expand_idx_mapping(idx_mapping, total_num_logits, cu_num_logits, max_expand_len):
    offsets = cu_num_logits.cpu().long()[: len(idx_mapping) + 1]
    lengths = offsets.diff()
    expanded = idx_mapping.cpu().repeat_interleave(lengths, output_size=total_num_logits)
    positions = torch.arange(total_num_logits, device="cpu") - offsets[:-1].repeat_interleave(lengths)
    return expanded.to(idx_mapping.device), positions.int().to(idx_mapping.device)


def update_num_accepted(idx_mapping, num_sampled, num_accepted):
    # Mamba stores a neutral one for unsampled chunks, unlike token history.
    sampled = [num_sampled] * len(idx_mapping) if isinstance(num_sampled, int) else num_sampled.tolist()
    for i, req in enumerate(idx_mapping.tolist()):
        if req >= 0:
            num_accepted[req] = max(1, sampled[i])


def post_update_num_computed_tokens(idx_mapping, num_computed_tokens, query_start_loc):
    # Unsampled chunks have no post_update() call to advance their positions.
    bounds = query_start_loc.tolist()
    for i, req in enumerate(idx_mapping.tolist()):
        if req >= 0:
            num_computed_tokens[req].add_(bounds[i + 1] - bounds[i])


def post_update(
    idx_mapping,
    num_computed_tokens,
    last_sampled_tokens,
    output_bin_counts,
    sampled_tokens,
    num_sampled,
    num_rejected,
    query_start_loc,
    all_token_ids,
    total_len,
    draft_tokens=None,
    draft_tokens_out=None,
):
    offsets = query_start_loc.tolist() if query_start_loc is not None else [0] * (len(idx_mapping) + 1)
    totals, accepted, rejected = total_len.tolist(), num_sampled.tolist(), num_rejected.tolist()
    for i, req in enumerate(idx_mapping.tolist()):
        if req < 0:
            continue
        if draft_tokens is not None:
            draft_tokens_out[req].copy_(draft_tokens[i])
        n = accepted[i]
        if n:
            start = totals[req]
            ids = sampled_tokens[i, :n]
            all_token_ids[req, start : start + n].copy_(ids)
            last_sampled_tokens[req].view(-1).copy_(ids[-1:])
            total_len[req] = start + n
            if output_bin_counts is not None:
                for token in ids.tolist():
                    output_bin_counts[req, token].add_(1)
        delta = offsets[i + 1] - offsets[i] - rejected[i]
        if delta:
            num_computed_tokens[req].add_(delta)


def gather_block_tables(self, idx_mapping, num_reqs_padded, out=None, out_ptrs=None, num_computed_tokens=None):
    rows = num_reqs_padded
    if out is None:
        out = self.input_block_tables
        rows = max(rows, self._num_dirty_rows)
        self._num_dirty_rows = idx_mapping.numel()
    mapping = idx_mapping.tolist()
    computed = num_computed_tokens.tolist() if num_computed_tokens is not None else None
    for g, table in enumerate(out):
        table[:rows].zero_()
        reach = self._sliding_window_reach[g]
        for i, req in enumerate(mapping):
            if req < 0:
                continue
            end = int(self.num_blocks.np[g, req])
            start = max(computed[req] - reach, 0) // self.block_sizes[g] if reach and computed is not None else 0
            if start < end:
                table[i, start:end].copy_(self.block_tables[g].gpu[req, start:end])
    return tuple(table[:num_reqs_padded] for table in out)


def compute_slot_mappings(self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None):
    if self.cp_size != 1:
        raise NotImplementedError("910A eager slot mapping does not support context parallelism")
    slots = self.slot_mappings if out is None else out
    slots.fill_(-1)
    mapping, bounds = idx_mapping.tolist(), query_start_loc.tolist()
    pos = positions[: bounds[len(mapping)]].cpu().long()
    for g, enabled in enumerate(self._slot_mapping_enabled):
        if not enabled:  # Circular KV groups have state slots, not token slots.
            continue
        size = self.block_sizes[g]
        for i, req in enumerate(mapping):
            start, end = bounds[i : i + 2]
            if req < 0 or start == end:
                continue
            local = pos[start:end]
            cols = local // size
            if cols.min() < 0 or cols.max() >= int(self.num_blocks.np[g, req]):
                raise ValueError(f"invalid KV block column for group={g}, request={req}")
            row = self.block_tables[g].gpu[req]
            # Query spans are short; avoid copying a 1M context's whole table.
            first, last = int(cols.min()), int(cols.max()) + 1
            blocks = row[first:last].cpu().long()[cols - first]
            slots[g, start:end].copy_((blocks * size + local % size).to(slots.dtype))
    return slots[:, :num_tokens_padded]
