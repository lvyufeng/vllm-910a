"""vLLM 0.35 eager fallback contracts; no accelerator or installed vLLM needed."""

from types import SimpleNamespace

import pytest
import torch
from helpers import load_overlay

sampler = load_overlay("worker/v2/sample/eager_910a.py")
moe = load_overlay("ops/fused_moe/moe_910a.py")
ple = load_overlay("models/qwen4_exp/ple_ops_910a.py")


def test_penalty_history_reset_signed_mask_and_spec_positions():
    tokens = torch.tensor([[0] * 6, [31, 31, 32, 4, 4, 5]])
    mask = torch.full((2, 2), 22, dtype=torch.int32)
    counts = torch.full((2, 35), 22, dtype=torch.int32)
    sampler.bincount(torch.tensor([1]), tokens, torch.tensor([0, 3]), torch.tensor([0, 6]), mask, counts, 6)
    assert mask.tolist() == [[22, 22], [-(1 << 31), 1]]
    assert counts[0].eq(22).all() and counts[1].sum() == 3
    assert counts[1, 4] == 2 and counts[1, 5] == 1
    logits = torch.full((2, 35), 4.0)
    logits[:, 31] = -2
    sampler.apply_penalties(
        logits,
        torch.tensor([1, 1]),
        torch.tensor([5, 4]),
        torch.tensor([0, 1]),
        torch.tensor([1.0, 2.0]),
        torch.tensor([0.0, 0.5]),
        torch.tensor([0.0, 0.25]),
        mask,
        counts,
    )
    assert logits[:, [31, 32, 4, 5, 0]].tolist() == [[-4, 2, 0.75, 1.25, 4], [-4, 2, 0.25, 1.25, 4]]
    assert counts[1, 4] == 2  # rejected drafts must not become committed history
    sampler.bincount(torch.tensor([1]), tokens, torch.zeros(2), torch.zeros(2), mask, counts, 0)
    assert mask[1].eq(0).all() and counts[1].eq(0).all()


def test_greedy_even_when_temperature_already_applied_and_cache_remapped():
    scores = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.9], [1.0, 0.0, 2.0]])
    bias = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    cache = torch.full((2, 3, 4), -7.0)
    output = sampler.gumbel_sample(
        scores,
        torch.tensor([2, 1, -1]),
        torch.zeros(3),
        torch.arange(3),
        torch.arange(3),
        False,
        True,
        logits_cache=cache,
        logits_cache_col=torch.tensor([1, 2, 0]),
        bias=bias,
        logits_cache_row_mapping=torch.tensor([-1, 0, 1]),
    )
    assert output.tolist() == [0, 0, 2]
    assert cache[1, 1].tolist() == [1, 1, 0, -7]
    assert cache[0, 2].tolist() == [3, 1, pytest.approx(0.9), -7]
    assert cache.ne(-7).sum() == 6


@pytest.mark.parametrize("fp64", [True, False])
def test_seeded_sampling_survives_reordering(fp64):
    rows = torch.zeros((3, 1024))
    pos = torch.tensor([1, 5, 6])
    seed = torch.tensor([-(1 << 62), 564, 564])
    order = torch.tensor([2, 0, 1])
    temp = torch.tensor([0.5, 1.0, 0.7])
    rng = torch.random.get_rng_state()
    first = sampler.gumbel_sample(rows, torch.arange(3), temp, seed, pos, True, False, use_fp64=fp64)
    second = sampler.gumbel_sample(rows[order], order, temp, seed, pos[order], True, False, use_fp64=fp64)
    assert torch.equal(first[order], second)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert first[1] != first[2]
    draft = sampler.gumbel_sample(rows, torch.arange(3), temp, seed, pos, True, True, use_fp64=fp64)
    assert not torch.equal(first, draft)


def test_bias_minimum_length_restore_and_bad_words():
    logits = torch.zeros(2, 5)
    mapping = torch.tensor([0, 0])
    sampler.apply_logit_bias(
        logits,
        mapping,
        torch.tensor([1, 2]),
        torch.tensor([1]),
        torch.tensor([[4]]),
        torch.tensor([1]),
        torch.tensor([[4]]),
        torch.tensor([[0.5]]),
        torch.tensor([4]),
        torch.tensor([1]),
        torch.tensor([1]),
        torch.tensor([[4]]),
        True,
    )
    assert logits[:, :4].isneginf().all() and logits[:, 4].eq(0.5).all()
    # A banned word spans committed token 2 and speculative token 1.
    sampler.apply_bad_words(
        logits,
        mapping,
        torch.tensor([[2, 1, 4]]),
        torch.tensor([[0, 3]]),
        torch.tensor([1]),
        torch.tensor([[0, 2]]),
        torch.tensor([1]),
        torch.tensor([2]),
        torch.tensor([2, 1]),
        torch.tensor([0, 1]),
        1,
    )
    assert logits[0, 4] == 0.5 and logits[1, 4].isneginf()


def test_ple_hash_eos_and_chunk_boundaries():
    ids = torch.empty((4, 2), dtype=torch.long)
    ple.ngram_ids_910a(
        torch.tensor([2, 0, 3, 4]),
        torch.tensor([0, 3, 4]),
        torch.tensor([[5, 1], [6, 7]]),
        torch.tensor([1, 8, 64]),
        torch.tensor([1024, 1024]),
        torch.tensor([0, 1024]),
        ids,
        0,
        1,
    )
    assert ids.tolist() == [[10, 1354], [16, 1104], [3, 1027], [60, 1468]]


def test_tp_experts_cross_chunk_boundary():
    torch.manual_seed(91)
    hidden = torch.randn(19, 16)
    weights = torch.rand(19, 2).softmax(-1)
    ids = torch.randint(0, 5, (19, 2), dtype=torch.int32)
    layer = SimpleNamespace(
        w13_weight=torch.randn(5, 8, 16),
        w2_weight=torch.randn(5, 16, 4),
        moe_config=SimpleNamespace(num_experts=5, has_bias=False),
        router=SimpleNamespace(eplb_state=None),
        apply_router_weight_on_input=False,
    )
    actual = moe.apply_unquantized_moe_910a(layer, hidden, weights, ids)
    expected = torch.zeros_like(hidden)
    for row in range(19):
        for col in range(2):
            expert = ids[row, col]
            gate, up = (layer.w13_weight[expert] @ hidden[row]).chunk(2)
            expected[row] += weights[row, col] * (layer.w2_weight[expert] @ (torch.nn.functional.silu(gate) * up))
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    layer.moe_config.num_experts = 10
    with pytest.raises(NotImplementedError):
        moe.apply_unquantized_moe_910a(layer, hidden, weights, ids)
