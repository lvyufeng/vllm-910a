# SPDX-License-Identifier: Apache-2.0
"""Eager Qwen4Exp QSA on the native 910A hybrid cache, without GBSA/QLI.

All views here are [physical page, offset, heads, dim], possibly strided.
Never flatten the first two axes: different layers can share the backing.
"""

from copy import copy

import torch


# Only an explicitly configured offline worker can supply this implementation.
_dense_attention = None


def fixed_sum_256(terms):
    """Pair the halves at each stage without a cross-core FP32 reduction."""
    if terms.dtype != torch.float32 or terms.shape[-1] != 256:
        raise ValueError("Expected 256 FP32 terms per QSA head")
    while terms.shape[-1] > 1:
        left, right = terms.chunk(2, dim=-1)
        terms = left + right
    return terms.squeeze(-1)


def short_qk_mean_square(x):
    # Only the TP8 target QSA norms opt in. Keep the prior path for large
    # execution batches, including profiling and padded dummy rows.
    squares = x.square()
    if x.ndim == 3 and 1 <= len(x) <= 16 and x.shape[1] in (1, 2) and x.shape[-1] == 256:
        return fixed_sum_256(squares).unsqueeze(-1) * (1.0 / 256)
    return squares.mean(-1, keepdim=True)


def host_metadata(metadata, forward_cache):
    """Copy only read-only index fields, once per shared group and forward.

    The runner reuses the same device buffers for unrelated requests. Never
    keep these views on a layer or a builder, or replace the runner metadata
    that the connector and next draft step still need on the device.
    """
    key = id(metadata)
    if key not in forward_cache:
        host = copy(metadata)
        for name in (
            "block_table",
            "slot_mapping",
            "seq_lens",
            "query_start_loc",
            "token_to_req",
            "logical_positions",
        ):
            tensor = getattr(metadata, name, None)
            if tensor is not None:
                setattr(host, name, tensor.cpu())
        forward_cache[key] = host
    return forward_cache[key]


def store(cache, slots, rows):
    for i, slot in enumerate(slots.reshape(-1).tolist()):
        if slot < 0:
            continue
        page, offset = divmod(slot, cache.shape[1])
        if not 0 < page < cache.shape[0]:
            raise ValueError(f"invalid QSA write to page {page}")
        cache[page, offset].copy_(rows[i].reshape_as(cache[page, offset]))


def compress(keys, positions, ring, table, requests, starts, logical, slots, ratio, rope_ring):
    """Pool completed groups before the current step overwrites the raw ring."""
    pooled = torch.zeros_like(keys)
    first = positions.new_zeros((len(keys), 3))
    starts, requests, logical = starts.tolist(), requests.tolist(), logical.tolist()
    pages = table[:, 0].tolist()
    for i, slot in enumerate(slots[: len(keys)].tolist()):
        if slot < 0:
            continue
        req, pos = requests[i], logical[i]
        if req < 0 or req >= len(pages) or pos < 0 or (pos + 1) % ratio:
            raise ValueError("QSA compression requires a complete, mapped group")
        # A group's first row may precede this chunk. Those earlier keys
        # must come from the request's ring, not another request in the batch.
        left = i + 1 - ratio
        start = max(starts[req], left)
        group = keys[start : i + 1]
        if left < start:
            page = pages[req]
            if not 0 < page < ring.shape[0] or ring.shape[1] % ratio:
                raise ValueError("missing or misaligned QSA raw history")
            offset = (pos + 1 - ratio) % ring.shape[1]
            prior = ring[page, offset : offset + start - left]
            group = torch.cat((prior, group))
            if rope_ring is not None:
                first[i].copy_(rope_ring[page, offset].reshape(3))
            else:
                first[i].fill_(pos + 1 - ratio)
        else:
            first[i].copy_(positions[left].reshape(3))
        pooled[i].copy_(group.float().mean(0))
    return pooled, first


def _gather(cache, table_row, indices):
    # Construct indices on the host; only fetch selected live pages on NPU.
    pages = table_row[indices // cache.shape[1]]
    if (pages <= 0).any() or (pages >= cache.shape[0]).any():
        raise ValueError("missing QSA page for visible history")
    return cache[pages.to(cache.device), (indices % cache.shape[1]).to(cache.device)]


def _prefix(cache, table_row, count):
    """Read only the live ranges of a dense causal prefix; keep page strides."""
    block_size = cache.shape[1]
    blocks = (count + block_size - 1) // block_size
    pages = table_row[:blocks].tolist()
    if len(pages) != blocks or any(not 0 < page < cache.shape[0] for page in pages):
        raise ValueError("missing QSA page for visible history")
    parts = [cache[page, : min(block_size, count - i * block_size)] for i, page in enumerate(pages)]
    return parts[0] if blocks == 1 else torch.cat(parts)


def select(query, cache, metadata, budget, ratio, out):
    """Expand selected groups into *logical token IDs*, then append the open tail."""
    if budget <= 0 or budget % ratio:
        raise ValueError("QSA budget must be a positive multiple of compression ratio")
    width = budget + ratio - 1
    result = torch.full((len(query), width), -1, dtype=torch.int32, device="cpu")
    table = metadata.block_table.cpu().long()
    lengths = metadata.seq_lens.tolist()
    for i, (req, pos) in enumerate(zip(metadata.token_to_req.tolist(), metadata.logical_positions.tolist())):
        if i >= len(query):
            break
        if req < 0 or pos < 0:
            continue
        end = min(pos + 1, lengths[req])
        groups = end // ratio
        if groups <= budget // ratio:
            # Every complete group fits. No scoring is needed; keep natural order.
            result[i, :end] = torch.arange(end, device="cpu")
            continue
        # Bounded workspace even on long histories. Only group ranks matter,
        # so the positive head-size scaling of MQA logits cancels out.
        scores = []
        for lo in range(0, groups, 2048):
            rows = torch.arange(lo, min(lo + 2048, groups), device="cpu")
            keys = _gather(cache, table[req], rows).float()
            scores.append(((keys * query[i].float()).sum(-1).relu().sum(-1)).cpu())
        chosen = torch.cat(scores).topk(budget // ratio).indices
        result[i, :budget] = (chosen[:, None] * ratio + torch.arange(ratio, device="cpu")).flatten()
        result[i, budget : budget + end % ratio] = torch.arange(groups * ratio, end, device="cpu")
    if out is None:
        return result.to(query.device)
    out.copy_(result)
    return out


def attend(
    query, key, value, metadata, selected, requests, logical, lengths, scale, out, *, dense_width=0, fixed_qk=False
):
    """Paged grouped-query attention; do not touch masked, stale or future KV."""
    n = metadata.num_actual_tokens
    table = metadata.block_table.cpu().long()
    reqs, positions, lens = requests.tolist(), logical.tolist(), lengths.tolist()
    # In the short-context case select() emitted the entire prefix. Avoid
    # a device round trip through the 2048+3 entry selection scratch buffer.
    dense = dense_width > 0 and max(lens, default=0) <= dense_width
    use_tree = (
        fixed_qk
        and dense
        and 1 <= n <= 16
        and max(lens, default=0) <= 128
        and query.shape[1:] == (2, 256)
        and key.shape[2:] == (1, 256)
    )
    if dense and _dense_attention is not None:
        result = _dense_attention(query, key, value, table, reqs, positions, lens, scale, out, n, use_tree)
        if result is not None:
            return result
    ids = None if dense else selected[:n].cpu().long()
    return _attend_eager(query, key, value, table, reqs, positions, lens, scale, out, n, use_tree, ids)


def _attend_eager(query, key, value, table, reqs, positions, lens, scale, out, n, use_tree, ids=None):
    dense = ids is None
    out.zero_()
    for i in range(n):
        req, pos = reqs[i], positions[i]
        if req < 0 or pos < 0:
            continue
        if dense:
            count = min(pos + 1, lens[req])
            if count <= 0:
                continue
            k = _prefix(key, table[req], count).float()
            v = _prefix(value, table[req], count).float()
        else:
            row = ids[i]
            row = row[(row >= 0) & (row <= pos) & (row < lens[req])]
            if not row.numel():
                continue
            k = _gather(key, table[req], row).float()
            v = _gather(value, table[req], row).float()
        q = query[i].float().reshape(key.shape[2], -1, key.shape[-1])
        products = q[None] * k[:, :, None]
        scores = (fixed_sum_256(products) if use_tree else products.sum(-1)) * scale
        prob = scores.softmax(0)
        out[i].copy_((prob[..., None] * v[:, :, None]).sum(0).reshape_as(out[i]))
    return out
