"""CPU oracle for the HC stream normalization and its fused-combine contract."""

import pytest
import torch
from helpers import load_overlay


@pytest.fixture(scope="module")
def hc():
    return load_overlay("models/qwen4_exp/hc_910a.py")


@pytest.mark.parametrize("rows", [0, 1, 2, 4, 5, 8, 9, 15, 16, 17, 128])
def test_short_reductions_bound_rows_and_preserve_precision(hc, rows):
    generator = torch.Generator().manual_seed(910)
    x = torch.randn(rows, 4, 2048, generator=generator).half().float()
    if rows:
        x[0, 0].zero_()
        x[0, 1, 0] = 65504
    actual = hc._mean_square(x)
    assert actual.shape == (rows, 4, 1) and actual.dtype == torch.float32
    reference = x.double().square().mean(-1, keepdim=True)
    torch.testing.assert_close(actual.double(), reference, rtol=4e-7, atol=0)
    # Check that no stream of a later token can affect another token's mean.
    if rows > 8:
        halves = torch.cat([hc._mean_square(x[:8]), hc._mean_square(x[8:])])
        torch.testing.assert_close(actual, halves, rtol=0, atol=0)


@pytest.mark.parametrize("width", [64, 2048])
@pytest.mark.parametrize("shared", [False, True])
def test_combined_hc_preserves_residual_cast_and_weight_layout(hc, width, shared):
    generator = torch.Generator().manual_seed(9)

    def data(*shape):
        return torch.randn(*shape, generator=generator).half()

    hidden, block, injection = data(9, 4 * width), data(9, width), data(9, 4)
    weight = data(width if shared else 4 * width)
    actual, normalized = hc.hc_combine_norm(hidden, block, injection, weight, 1e-6, 4)
    gate = 2 * torch.sigmoid(injection.float() / 4)
    residual = (hidden.float().view(9, 4, width) + gate[:, :, None] * block.float()[:, None, :]).half()
    torch.testing.assert_close(actual, residual.flatten(1), rtol=0, atol=0)
    plain = hc.grouped_gemma_rmsnorm(actual, weight, 1e-6, 4)
    torch.testing.assert_close(normalized, plain, rtol=0, atol=0)
    reference = residual.double() * (residual.double().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    reference *= 1 + weight.double().view(1, -1, width)
    torch.testing.assert_close(normalized, reference.flatten(1).half(), rtol=1.1e-3, atol=2e-6)


@pytest.mark.parametrize("rows", [1, 4, 5, 9, 16])
def test_ple_conv_input_uses_rounded_gate_per_stream(hc, rows):
    ple = load_overlay("models/qwen4_exp/ple_ops_910a.py")
    generator = torch.Generator().manual_seed(11)

    def data(*shape):
        return torch.randn(*shape, generator=generator).half()

    # K and V share a non-contiguous row layout in the real merged projection.
    key, value = data(rows, 10240).split([8192, 2048], -1)
    hidden = data(rows, 8192)
    nk, nq, nc = data(3, 8192)
    gated, conv = ple.ple_gate_910a(key, value, hidden, nk, nq, nc, 1e-6)
    assert gated.shape == conv.shape == (rows, 8192)
    assert gated.dtype == conv.dtype == torch.float16
    x = gated.float().view(rows, 4, 2048)
    ref = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-6)
    ref *= 1 + nc.double().view(4, 2048)
    torch.testing.assert_close(conv, ref.flatten(1).half(), rtol=1.1e-3, atol=2e-6)
    tiled = x * torch.rsqrt(hc._mean_square(x) + 1e-6) * (1 + nc.float().view(4, 2048))
    assert torch.equal(conv, tiled.flatten(1).half())


def test_hc_observer_uses_fp64_reference(hc):
    from tools.probe_hc_910a import check_mean

    data = torch.ones(2, 4, 2048, dtype=torch.float16)
    weight = torch.zeros_like(data[:1])
    summary = check_mean(data, weight, hc._mean_square, 3, "cpu")
    assert summary["mean_variants"] == summary["norm_variants"] == 1
    assert summary["max_rel_mean"] == summary["max_fp16_err"] == 0
    with pytest.raises(AssertionError):
        check_mean(data, weight, lambda x: x.sum(-1, keepdim=True), 2, "cpu")


def test_qkvz_slices_each_projection_before_merging():
    from tools.probe_projection_910a import shard_qkvz

    rows = torch.arange(12288).view(-1, 1).expand(-1, 2048)
    shard = shard_qkvz(rows[:8192], rows[8192:], 3)
    assert shard.shape == (1536, 2048)
    expected = torch.cat([torch.arange(i, i + n) for i, n in [(768, 256), (2816, 256), (5632, 512), (9728, 512)]])
    assert torch.equal(shard[:, 0], expected.half()) and torch.equal(shard[:, -1], expected.half())
    with pytest.raises(ValueError):
        shard_qkvz(rows[:8192], rows[8192:], 8)


def test_projection_layouts_and_repeated_measurement():
    from tools.probe_projection_910a import layouts, measure

    x = torch.arange(15).reshape(5, 3).half()
    w = torch.arange(18).reshape(6, 3).half()
    oracle = x.double() @ w.double().T
    methods = dict(layouts(x, w))
    assert set(methods) == {"linear", "reverse", "pad16", "pad64", "pad128", "pad256"}
    for fn in methods.values():
        stats = measure(fn, oracle, 3)
        assert stats["variants"] == 1 and stats["max_abs_to_fp64"] == 0
    changed = oracle.half()
    changed[-1, 0] += 1
    results = iter([oracle.half(), changed, oracle.half()])
    stats = measure(lambda: next(results), oracle, 3)
    assert stats["variants"] == 2 and stats["changed_coordinates"] == 1
    assert stats["max_abs_to_fp64"] == 1
