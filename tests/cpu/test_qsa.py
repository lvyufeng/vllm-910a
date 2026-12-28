"""Reference checks for the vLLM 0.35 QSA cache transaction."""

from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

qsa = load_overlay("models/qwen4_exp/qsa_910a.py")


def test_strided_ring_and_cross_chunk_group_first_mrope():
    # Two different live rings; a third request has no history. Keep the
    # exact 3-axis positions in the int64 tail of a two-byte indexer cache.
    storage = torch.full((5, 2, 4, 1, 16), float("nan"), dtype=torch.float16)
    ring = storage[:, 1, ..., :4]
    rope = storage[:, 1, ..., 4:].view(torch.int64)
    keys = torch.arange(48).reshape(12, 1, 4).half()
    positions = torch.arange(36).reshape(12, 1, 3) + 100000
    previous = torch.tensor([0, 1, 4, 5, 6])
    # Request 0 owns page 3, request 1 owns page 1.
    for cache, data in ((ring, keys), (rope, positions)):
        qsa.store(cache, torch.tensor([12, 13, 4, 5, 6]), data[previous])
    current = torch.tensor([2, 3, 7, 8, 9, 10, 11])
    slots = torch.tensor([-1, 8, 9, -1, -1, -1, 10])
    pooled, first = qsa.compress(
        keys[current],
        positions[current],
        ring,
        torch.tensor([[3], [1], [4]]),
        torch.tensor([0, 0, 1, 2, 2, 2, 2]),
        torch.tensor([0, 2, 3, 7]),
        torch.tensor([2, 3, 3, 0, 1, 2, 3]),
        slots,
        4,
        rope,
    )
    assert torch.equal(first[slots >= 0], positions[::4, 0])
    assert torch.equal(pooled[slots >= 0], keys.view(3, 4, 1, 4).mean(1))
    assert pooled[slots < 0].eq(0).all()
    assert storage[:, 0].isnan().all() and storage[0].isnan().all()
    with pytest.raises(ValueError, match="invalid QSA write"):
        qsa.store(ring, torch.tensor([0]), keys)


def test_sparse_selection_relu_before_head_sum_and_causal_tail():
    cache = torch.full((5, 2, 1, 2), float("nan"))
    # Three completed groups, budget two. A negative head score must not
    # cancel a strong positive one. Group 3 is in the future.
    keys = torch.tensor([[9.0, -100.0], [3.0, 4.0], [5.0, 0.0], [50.0, 50.0]])
    qsa.store(cache, torch.tensor([6, 7, 2, 3]), keys)
    meta = NS(
        block_table=torch.tensor([[3, 1]]),
        seq_lens=torch.tensor([16]),
        logical_positions=torch.tensor([13, 2, -1]),
        token_to_req=torch.tensor([0, 0, 0]),
    )
    indices = torch.empty((3, 11), dtype=torch.int32)
    result = qsa.select(torch.eye(2).expand(3, 2, 2), cache, meta, 8, 4, indices)
    assert result is indices
    assert result[0].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, -1]
    assert result[1].tolist() == [0, 1, 2] + [-1] * 8
    assert result[2].eq(-1).all()


@pytest.mark.parametrize("hnd", [False, True])
def test_paged_gqa_matches_dense_reference_on_selected_tokens(hnd):
    torch.manual_seed(13)
    storage = torch.full((5, 3, 4, 2, 8), float("nan"), dtype=torch.float16)
    if hnd:
        storage = storage.transpose(2, 3).contiguous().transpose(2, 3)
    key, value = storage[:, 0], storage[:, 1]
    k, v = torch.randn(2, 9, 2, 8).half()
    # Request 0 crosses a page boundary. Request 1 uses an unrelated page.
    slots = torch.tensor([12, 13, 14, 15, 4, 5, 8, 9, 10])
    qsa.store(key, slots, k)
    qsa.store(value, slots, v)
    meta = NS(block_table=torch.tensor([[3, 1], [2, 0]]), num_actual_tokens=3)
    selected = torch.tensor([[1, 2, 3, 4, 5], [0, 4, 5, -1, -1], [1, 2, 3, -1, -1]])
    query = torch.randn(4, 4, 8).half()
    out = torch.full_like(query, float("nan"))
    scale = 8**-0.5
    qsa.attend(
        query,
        key,
        value,
        meta,
        selected,
        torch.tensor([0, 0, 1]),
        torch.tensor([3, 5, 2]),
        torch.tensor([6, 3]),
        scale,
        out,
    )
    for i, live in enumerate(([1, 2, 3], [0, 4, 5], [7, 8])):
        ref_k = k[live].float().repeat_interleave(2, dim=1).transpose(0, 1)
        ref_v = v[live].float().repeat_interleave(2, dim=1).transpose(0, 1)
        ref = torch.nn.functional.scaled_dot_product_attention(query[i].float()[:, None], ref_k, ref_v)
        torch.testing.assert_close(out[i], ref[:, 0].half())
    assert out[-1].eq(0).all() and storage[:, 2].isnan().all()
    assert storage[0].isnan().all() and storage[4].isnan().all()


def test_qsa_host_metadata_lifetime_and_group_separation():
    class DeviceRows:
        def __init__(self, rows):
            self.rows = rows
            self.copies = 0

        def cpu(self):
            self.copies += 1
            return torch.tensor(self.rows)

    first = NS(block_table=DeviceRows([[3]]), slot_mapping=DeviceRows([12]), num_actual_tokens=1)
    second = NS(block_table=DeviceRows([[2]]), slot_mapping=DeviceRows([8]), num_actual_tokens=1)
    scratch = {}
    cached = qsa.host_metadata(first, scratch)
    assert cached is qsa.host_metadata(first, scratch) and first.slot_mapping.copies == 1
    assert cached is not first and cached.num_actual_tokens == 1
    assert qsa.host_metadata(second, scratch).block_table.item() == 2
    # A new forward can reuse the same device metadata object with new contents.
    first.slot_mapping.rows = [4]
    assert qsa.host_metadata(first, {}).slot_mapping.item() == 4
    assert cached.slot_mapping.item() == 12 and first.slot_mapping.copies == 2


@pytest.mark.parametrize("hnd", [False, True])
def test_dense_prefix_uses_only_live_pages_and_respects_sparse_boundary(hnd):
    torch.manual_seed(31)
    slab = torch.full((6, 3, 4, 2, 8), float("nan"), dtype=torch.float16)
    if hnd:
        slab = slab.transpose(2, 3).contiguous().transpose(2, 3)
    k, v = slab[:, 1], slab[:, 2]
    for cache in (k, v):
        qsa.store(cache, torch.tensor([12, 13, 14, 15, 4, 5, 16]), torch.randn(7, 2, 8).half())
    q = torch.randn(4, 4, 8).half()
    meta = NS(num_actual_tokens=4, block_table=torch.tensor([[3, 1], [4, 0]]))
    selected = torch.tensor([[0, 1, -1, -1, -1, -1], [0, 1, 2, 3, 4, 5], [0, -1, -1, -1, -1, -1], [-1] * 6])
    args = (torch.tensor([0, 0, 1, -1]), torch.tensor([1, 5, 0, -1]), torch.tensor([6, 1]), 8**-0.5)
    reference = qsa.attend(q, k, v, meta, selected, *args, torch.empty_like(q))
    # None deliberately disallows a D2H read from the selection scratch buffer.
    actual = qsa.attend(q, k, v, meta, None, *args, torch.empty_like(q), dense_width=6)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert actual[-1].eq(0).all() and actual.isfinite().all()
    # Long contexts must obey selected indices, not reinstate omitted keys.
    selected[1, :4] = -1
    sparse = qsa.attend(q, k, v, meta, selected, *args, torch.empty_like(q), dense_width=4)
    assert not torch.equal(sparse[1], reference[1])
    meta.block_table[0, 1] = 0
    with pytest.raises(ValueError, match="missing QSA page"):
        qsa.attend(q, k, v, meta, None, *args, torch.empty_like(q), dense_width=6)


def _independent_sum(x):
    terms = list(x.unbind(-1))
    while len(terms) > 1:
        half = len(terms) // 2
        terms = [terms[i] + terms[i + half] for i in range(half)]
    return terms[0]


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("n", [1, 4, 5, 16])
def test_short_norm_reduces_each_head_independently(heads, n):
    x = torch.randn((n, heads, 512), generator=torch.Generator().manual_seed(42))[:, :, ::2]
    ref = _independent_sum(x.square()).unsqueeze(-1) / 256
    assert torch.equal(qsa.short_qk_mean_square(x), ref)
    assert torch.equal(qsa.short_qk_mean_square(x[:1]), ref[:1])
    torch.testing.assert_close(ref.double(), x.double().square().mean(-1, keepdim=True), rtol=3e-7, atol=0)


def test_unrelated_norm_shapes_do_not_use_tree(monkeypatch):
    for bad in [torch.ones(1, 128), torch.ones(1, 256).half()]:
        with pytest.raises(ValueError, match="256 FP32"):
            qsa.fixed_sum_256(bad)
    monkeypatch.setattr(qsa, "fixed_sum_256", lambda _: pytest.fail("unexpected tree"))
    for shape in [(0, 2, 256), (17, 2, 256), (3, 4, 256), (3, 256), (5, 1, 128)]:
        x = torch.randn(shape)
        assert torch.equal(qsa.short_qk_mean_square(x), x.square().mean(-1, keepdim=True))


@pytest.mark.parametrize(
    "n,history,width,enabled,expected",
    [
        (1, 128, 2048, True, True),
        (5, 5, 2048, True, True),
        (16, 31, 2048, True, True),
        (5, 5, 2048, False, False),
        (17, 18, 2048, True, False),
        (1, 129, 2048, True, False),
        (5, 5, 0, True, False),
        (5, 5, 4, True, False),
    ],
)
def test_short_qk_paged_prefix_and_fallbacks(monkeypatch, n, history, width, enabled, expected):
    # Allocate non-adjacent pages and leave the remainder poisoned. Do not
    # replace the value reduction or read masked rows to make the test pass.
    rng = torch.Generator().manual_seed(31)
    k, v = torch.randn((2, history, 1, 256), generator=rng).half()
    q = torch.randn((n, 2, 256), generator=rng).half()
    pages = torch.arange(10, 1, -1)
    idx = torch.arange(history)
    slots = pages[idx // 16] * 16 + idx % 16
    slab = torch.full((11, 3, 16, 1, 256), float("nan"), dtype=torch.half)
    key, value = slab[:, 0], slab[:, 1]
    qsa.store(key, slots, k)
    qsa.store(value, slots, v)
    before = slab.view(torch.int16).clone()
    meta = NS(num_actual_tokens=n, block_table=pages[None])
    pos = torch.arange(history - n, history)
    selected = None if width >= history else idx[None].expand(n, -1)
    actual_calls = []
    reduce = qsa.fixed_sum_256

    def record(terms):
        actual_calls.append(len(terms))
        return reduce(terms)

    monkeypatch.setattr(qsa, "fixed_sum_256", record)
    out = qsa.attend(
        q,
        key,
        value,
        meta,
        selected,
        torch.zeros_like(pos),
        pos,
        torch.tensor([history]),
        1 / 16,
        torch.empty_like(q),
        dense_width=width,
        fixed_qk=enabled,
    )
    assert actual_calls == ((pos + 1).tolist() if expected else [])
    assert torch.equal(before, slab.view(torch.int16))
    for i, count in enumerate((pos + 1).tolist()):
        terms = q[i].float() * k[:count].float()
        scores = (_independent_sum(terms) if expected else terms.sum(-1)) / 16
        y = (scores.softmax(0)[..., None] * v[:count].float()).sum(0)
        assert torch.equal(out[i], y.half())
        ref = (q[i].double() * k[:count].double()).sum(-1) / 16
        torch.testing.assert_close(
            y.double(), (ref.softmax(0)[..., None] * v[:count].double()).sum(0), atol=2e-6, rtol=1e-5
        )
