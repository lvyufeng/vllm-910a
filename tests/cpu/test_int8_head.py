"""Check the opt-in projection with no device or shared library."""

from types import SimpleNamespace as NS

import pytest
import torch

from tools import int8_head_910a as head


def test_pack_layout_scales_and_tail_chunk():
    w = torch.randn(96, 128, generator=torch.Generator().manual_seed(41)).half()
    w[0].zero_()
    w[1, 0] = -127
    original = w.clone()
    packed, scales = head.pack_weight(w, chunk_rows=64)
    assert torch.equal(w, original)
    assert packed.dtype == torch.int8 and packed.shape == (3, 4, 2, 16, 32)
    assert packed.is_contiguous() and scales.is_contiguous()
    assert scales.dtype == torch.float16 and scales.shape == (96,)
    assert scales[0] == 0 and scales[1] == 1
    for i in range(len(w)):
        scale = max(1e-8, w[i].abs().float().max().item()) / 127
        expected = (w[i].float() / scale).round().clamp(-127, 127).to(torch.int8)
        row = packed[i // 32, :, (i // 16) % 2, i % 16].reshape(-1)
        assert torch.equal(row, expected)
        assert scales[i] == torch.tensor(scale, dtype=torch.float16)


@pytest.mark.parametrize("shape", [(0, 32), (32, 0), (31, 32), (32, 60), (32, 2080), (32, 32, 1)])
def test_reject_invalid_layout(shape):
    with pytest.raises(ValueError):
        head.pack_weight(torch.zeros(shape, dtype=torch.float16))


def test_reject_unsupported_weights():
    with pytest.raises(ValueError, match="FP16 matrix"):
        head.pack_weight(torch.ones(32, 32))
    for invalid in (0, 1, 33):
        with pytest.raises(ValueError, match="chunk_rows"):
            head.pack_weight(torch.ones(32, 32).half(), chunk_rows=invalid)
    for value, reason in [(float("inf"), "non-finite"), (float("nan"), "non-finite"), (1e-6, "underflow")]:
        with pytest.raises(ValueError, match=reason):
            head.pack_weight(torch.full((32, 32), value, dtype=torch.float16))


def test_hook_owns_local_projection_only(monkeypatch):
    weight = torch.zeros(1, 1, dtype=torch.float16).expand(31040, 2048)
    layer = NS(weight=weight, tp_size=8)
    model = NS(lm_head=layer, logits_processor=NS(projection_hook=None))
    monkeypatch.setattr(head, "Int8Head", lambda w, lib, dev: lambda x: x.float() + 1)
    with pytest.raises(ValueError, match="local head"):
        head.install_projection(model, "unused", 4)
    layer.bias = torch.zeros(1)
    with pytest.raises(ValueError, match="bias-free"):
        head.install_projection(model, "unused", 8)
    layer.bias = None
    hook = head.install_projection(model, "unused", 8)
    assert hook is model.logits_processor.projection_hook and layer.weight is weight
    x = torch.ones(2, 2048).half()
    assert hook(layer, x, None).eq(2).all() and hook.rows == 2
    with pytest.raises(RuntimeError, match="another head"):
        hook(NS(), x, None)
    with pytest.raises(ValueError, match="free Ascend"):
        head.install_projection(model, "unused", 8)
