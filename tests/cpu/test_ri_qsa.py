# SPDX-License-Identifier: Apache-2.0
"""Check fixed-width attention against the live 0.36 paged implementation."""

from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay

from tools import probe_ri_qsa_910a as probe
from tools import ri_qsa_910a as ri


@pytest.fixture
def qsa():
    return load_overlay("models/qwen4_exp/qsa_910a.py")


@pytest.mark.parametrize("heads", [2, 4])
def test_fixed_attention_remaps_prefix_and_blocks_future(qsa, heads):
    stats = probe.verify(qsa, heads, "cpu", record=lambda region: nullcontext(region.compute))
    assert stats["max_context"] == 128 and stats["shapes"] == 3
    assert stats["rows"] == 20
    assert qsa._dense_attention is None


@pytest.mark.parametrize("heads", [2, 4])
def test_tbe_abi_masks_each_row_and_zeroes_tail(qsa, heads):
    def kernel(q, k, v, mask, scale):
        assert mask.dtype == torch.bool and mask.shape == (len(q), 512)
        count = int((~mask).sum(-1).max())
        assert not k[count:].any() and not v[count:].any()
        return (
            torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1).float(),
                k.repeat_interleave(2, dim=1).transpose(0, 1).float(),
                v.repeat_interleave(2, dim=1).transpose(0, 1).float(),
                attn_mask=~mask,
                scale=scale,
            )
            .transpose(0, 1)
            .half()
        )

    stats = probe.verify(qsa, heads, "cpu", kernel=kernel)
    assert stats["verify_calls"] == 10 and stats["max_context"] == 128
    assert qsa._dense_attention is None


def test_dense_only_never_uses_explicit_sparse_rows_or_null_pages(qsa):
    k, v = torch.randn(2, 4, 16, 1, 256).half()
    query = torch.randn(2, 2, 256).half()
    out = torch.full_like(query, float("nan"))
    md = NS(block_table=torch.tensor([[3, 0]]), num_actual_tokens=2)
    selected = torch.tensor([[0, 2], [0, 3]])
    args = (query, k, v, md, selected, torch.tensor([0, 0]), torch.tensor([15, 16]), torch.tensor([17]), 1 / 16)
    ref = qsa.attend(*args, torch.empty_like(out))
    with ExitStack() as stack:
        op = ri.attach(stack, qsa, True, kernel=lambda *a: pytest.fail("unexpected execution"))
        with pytest.raises(RuntimeError, match="already active"):
            ri.attach(stack, qsa, False)
        with pytest.raises(ValueError, match="missing QSA page"):
            qsa.attend(*args, out, dense_width=2048)
        assert out.isnan().all()
        for width in (0, 16):
            assert torch.equal(qsa.attend(*args, out, dense_width=width), ref)
        assert not op.stats()["calls"]
    assert op.closed and qsa._dense_attention is None


def test_abort_before_publishing_nonfinite_output(qsa):
    with pytest.raises(RuntimeError, match="Non-finite"):
        probe.verify(qsa, 2, "cpu", kernel=lambda q, *a: torch.full_like(q, float("nan")))
    assert qsa._dense_attention is None
