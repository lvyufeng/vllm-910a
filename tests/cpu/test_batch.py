"""Stateful eager runner regression tests using the vLLM 0.35 tensor ABI."""

from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

batch = load_overlay("worker/v2/batch_910a.py")


def test_request_indices_skip_empty_rows_and_clear_padding():
    result = torch.full((9,), -1, dtype=torch.int32)
    bounds = torch.tensor([0, 0, 2, 2, 5, 5], dtype=torch.int32)
    view = batch.compute_token_to_req_indices(bounds, result, 5, 7)
    assert view.tolist() == [1, 1, 3, 3, 3, 0, 0]
    assert view.data_ptr() == result.data_ptr() and result[7:].eq(-1).all()
    batch.compute_token_to_req_indices(torch.tensor([0]), result, 0, 5)
    assert not result[:5].any()


def test_mamba_postprocess_skips_filtered_rows_and_keeps_neutral_one():
    accepted = torch.tensor([9, 8, 7, 6], dtype=torch.int32)
    mapping = torch.tensor([2, -1, 0])
    batch.update_num_accepted(mapping, torch.tensor([0, 55, 3]), accepted)
    assert accepted.tolist() == [3, 8, 1, 6]
    batch.update_num_accepted(mapping, 0, accepted)
    assert accepted.tolist() == [1, 8, 1, 6]
    batch.update_num_accepted(mapping, 2, accepted)
    assert accepted.tolist() == [2, 8, 2, 6]


def test_interleaved_prefill_decode_and_rejection():
    # Slot 2 is continuing a prompt, slot 0 is verifying draft tokens.
    mapping = torch.tensor([2, 0])
    bounds = torch.tensor([0, 2, 5])
    cu = torch.tensor([0, 1, 4])
    prefill = torch.tensor([2, 0, 5])
    total = torch.tensor([3, 0, 5])
    computed = torch.tensor([2, 0, 2])
    tokens = torch.zeros(3, 10, dtype=torch.int32)
    tokens[0, :3] = torch.tensor([3, 4, 8])
    tokens[2, :5] = torch.arange(11, 16)
    draft = torch.tensor([[9, 7], [0, 0], [0, 0]])
    last = torch.tensor([[8], [0], [0]])
    lookahead = torch.full((2, 3), -1)
    ids = torch.full((5,), -1)
    pos, lengths = torch.empty_like(ids), torch.full((3,), -1)
    batch.prepare_prefill_inputs(ids, lookahead, mapping, bounds, tokens, prefill, computed)
    batch.prepare_pos_seq_lens(mapping, bounds, computed, pos, lengths)
    assert lookahead[:, 2].tolist() == [15, 0]
    assert pos.tolist() == [2, 3, 2, 3, 4] and lengths.tolist() == [4, 5, 0]
    indices = batch.combine_sampled_and_draft_tokens(ids, mapping, last, bounds, lengths, prefill, draft, cu, 4)
    assert ids.tolist() == [13, 14, 8, 9, 7]
    assert indices.tolist() == [1, 2, 3, 4]
    expanded, local = batch.expand_idx_mapping(mapping, 4, cu, 3)
    assert expanded.tolist() == [2, 0, 0, 0] and local.tolist() == [0, 0, 1, 2]
    counts = torch.zeros((3, 16), dtype=torch.int32)
    sampled = torch.tensor([[15, -1, -1], [9, 9, -1]])
    batch.post_update(
        mapping, computed, last, counts, sampled, torch.tensor([0, 2]), torch.tensor([0, 1]), bounds, tokens, total
    )
    assert computed.tolist() == [4, 0, 4] and total.tolist() == [5, 0, 5]
    assert last[:, 0].tolist() == [9, 0, 0] and counts[0, 9] == 2 and counts.sum() == 2
    assert tokens[0, :5].tolist() == [3, 4, 8, 9, 9] and tokens[2, 5] == 0
    batch.post_update_num_computed_tokens(torch.tensor([2, -1]), computed, torch.tensor([0, 1, 2]))
    assert computed.tolist() == [4, 0, 5]


def test_multigroup_block_tables_and_padding():
    table = NS(
        _num_dirty_rows=3,
        cp_size=1,
        _slot_mapping_enabled=[True, False],
        _sliding_window_reach=[2, 0],
        block_sizes=[4, 384],
        block_tables=[
            NS(gpu=torch.tensor([[11, 22, 33], [77, 88, 99], [1, 2, 3]])),
            NS(gpu=torch.tensor([[5], [6], [7]])),
        ],
        num_blocks=NS(np=torch.tensor([[3, 2, 1], [1, 1, 1]])),
        input_block_tables=[torch.full((3, 3), 99), torch.full((3, 1), 99)],
        slot_mappings=torch.full((2, 10), 88, dtype=torch.int32),
    )
    view = batch.gather_block_tables(table, torch.tensor([1, 0]), 2, num_computed_tokens=torch.tensor([7, 3, 1]))
    assert view[0].tolist() == [[77, 88, 0], [0, 22, 33]]
    assert view[1].tolist() == [[6], [5]] and not table.input_block_tables[0][2].any()
    slots = batch.compute_slot_mappings(
        table, torch.tensor([1, 0, -1]), torch.tensor([0, 2, 4, 5]), torch.tensor([3, 4, 7, 8, 500]), 6
    )
    assert slots[0].tolist() == [311, 352, 91, 132, -1, -1]
    assert slots[1].eq(-1).all() and table.slot_mappings[:, 6:].eq(-1).all()
    with pytest.raises(ValueError, match="invalid KV block column"):
        batch.compute_slot_mappings(table, torch.tensor([2]), torch.tensor([0, 1]), torch.tensor([4]), 1)


def test_noncontiguous_virtual_pages_only_clear_target():
    storage = torch.ones(6, 8)
    ctx = {"attention": NS(kv_cache=storage[:, 1::2])}
    group = NS(layer_names=["attention"], kernel_block_stride=False)
    zeroer = batch.EagerBlockZeroer([group], ctx, 3, storage.device)
    zeroer.zero_block_ids([1])
    assert not storage[2:4, 1::2].any() and storage.sum() == 40
    with pytest.raises(IndexError):
        zeroer.zero_block_ids([-1])
