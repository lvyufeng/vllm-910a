"""Check tiled ordering independently of CANN and reject unsafe projection controls."""

from types import SimpleNamespace

import pytest
import torch

from tools import probe_short_projection_910a as probe
from tools.short_projection_910a import exact_hc_weight, pack


class Tiled:
    device = torch.device("cpu")
    stream = SimpleNamespace(synchronize=lambda: None)

    def __init__(self, w):
        self.weight = pack(w)
        self.n, self.k = w.shape
        self.az = torch.full((self.k // 16, 16, 16), float("nan"), dtype=torch.half)

    def __call__(self, x):
        # One row per packing block; one 16-column tile per projection block.
        for i, row in enumerate(x):
            self.az[:, i].copy_(row.reshape(-1, 16))
        blocks = torch.einsum("kmi,nkji->nmj", self.az.float(), self.weight.float())
        return blocks.transpose(0, 1)[: len(x)].reshape(len(x), self.n).contiguous()


@pytest.mark.parametrize("n,k", [(16, 2048), (128, 2048), (1536, 2048), (272, 8192)])
def test_tiled_integer_projection_across_scratch_reuse(n, k):
    rng = torch.Generator().manual_seed(412)
    w, x = [torch.randint(-3, 4, (r, k), generator=rng).half() for r in (n, 16)]
    op = Tiled(w)
    assert op.weight.is_contiguous() and op.weight.shape == (n // 16, k // 16, 16, 16)
    probe.check_integer(op, w, x)
    op.weight.view(-1)[0] += 1
    with pytest.raises(AssertionError):
        probe.check_integer(op, w, x)


@pytest.mark.parametrize("n,k", [(0, 2048), (15, 2048), (17, 2048), (1552, 2048), (16, 4096)])
def test_bad_shapes(n, k):
    with pytest.raises(ValueError, match="aligned"):
        pack(torch.ones(n, k, dtype=torch.half))


def test_no_lossy_narrowing_or_use_of_hc_alignment_lanes():
    w = torch.ones((272, 8192), dtype=torch.bfloat16)
    w[260:] = float("nan")
    with pytest.raises(ValueError, match="CPU FP16"):
        pack(w)
    with pytest.raises(ValueError, match="finite"):
        pack(w.half())
    out = exact_hc_weight(w)
    assert torch.equal(out[:260].float(), w[:260].float()) and not out[260:].count_nonzero()
    for val in (float("inf"), 2**-25, 2**17):
        w[259, -1] = val
        with pytest.raises(ValueError, match="exactly"):
            exact_hc_weight(w)
    with pytest.raises(ValueError, match="BF16"):
        exact_hc_weight(w.half())


def test_qsa_kv_replicas_and_gate_sharding():
    q = torch.arange(8).half().repeat_interleave(1024)[:, None].expand(-1, 2048)
    k = torch.arange(2).half().repeat_interleave(256)[:, None].expand(-1, 2048)
    for rank in range(8):
        parts = probe.shard_qkv(q, k, k + 10, rank).split((1024, 256, 256))
        assert [p.unique().item() for p in parts] == [rank, rank // 4, rank // 4 + 10]
    for rank in (-1, 8, True):
        with pytest.raises(ValueError, match="QSA"):
            probe.shard_qkv(q, k, k, rank)


def test_compare_to_original_rounding_and_repeatability_separately():
    w = torch.eye(16, 2048, dtype=torch.half)
    x = torch.ones(3, 2048, dtype=torch.half)

    def baseline(x):
        return x[:, :16].clone()

    result, raw = probe.measure(Tiled(w), x, w, baseline, 3, 1, observed=baseline(x))
    assert result["fp32_variants"] == 1 and result["cube"]["matches_live"] == 3
    assert result["max_abs_fp32"] == 0 and result["different_from_rounded_fp64"] == 0
    samples = raw.repeat(2, 1, 1)
    rounded = samples.half()
    controls = rounded.clone()
    controls[0, 1, 3] = 2
    assert probe.check_results(samples, rounded, controls, x, w)["baseline"]["variants"] == 2
    samples[0, 0, 1] += 1e-6
    with pytest.raises(AssertionError, match="Non-repeatable"):
        probe.check_results(samples, rounded, controls, x, w)
    samples[0, 0, 1] = 1
    with pytest.raises(AssertionError, match="rounding"):
        probe.check_results(samples, controls, rounded, x, w)
    samples[:, 0, 1] = 2
    with pytest.raises(AssertionError, match="numerical guard"):
        probe.check_results(samples, samples.half(), controls, x, w)
    samples[:, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        probe.check_results(samples, samples.half(), controls, x, w)
