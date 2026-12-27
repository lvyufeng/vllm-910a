"""Check tiled ordering independently of CANN and reject unsafe projection controls."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tools import probe as driver, probe_short_projection_910a as probe
from tools.qwen4_drift import PrefillWorker
from tools.short_projection_910a import banded_hc_weight, exact_hc_weight, pack, restore_hc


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


def test_normal_hc_scaling_preserves_bits_and_unscales_before_cast():
    w = torch.zeros((272, 8192), dtype=torch.bfloat16)
    w[260:] = float("nan")
    w[0, :3] = torch.tensor([1.0, 2**-26, -0.0])
    w[1, :2] = torch.tensor([0.5, -(2**-15)])
    w[2, 0] = 2**-14
    original = w.view(torch.int16).clone()
    scaled, inverse, shift = probe.scaled_hc_weight(w)
    assert torch.equal(original, w.view(torch.int16))
    assert shift[:4].tolist() == [12, 1, 0, 0]
    assert inverse.shape == (272,) and inverse.dtype == torch.float32
    assert inverse[260:].eq(1).all() and not scaled[260:].count_nonzero()
    assert scaled[scaled != 0].abs().min() == torch.finfo(torch.float16).tiny
    restored = scaled.float() * inverse[:, None]
    assert torch.equal(restored[:260].view(torch.int32), w[:260].float().view(torch.int32))
    x = torch.zeros(1, 8192, dtype=torch.half)
    x[0, 0] = 32  # The scaled accumulator would overflow if cast before restoration.
    expected = (x.float() @ restored.T).half()
    stats, scores = probe.measure(Tiled(scaled), x, scaled, lambda _: expected, 2, 1, width=260, inverse=inverse)
    assert scores[0, 0] == 32 and stats["max_abs_fp32"] == 0
    for bad in (inverse[:260], -inverse, inverse.half(), inverse * float("nan")):
        with pytest.raises(ValueError, match="inverse scales"):
            probe.measure(Tiled(scaled), x, scaled, lambda _: expected, 2, 1, width=260, inverse=bad)


@pytest.mark.parametrize("small", [float("inf"), float("nan"), 2**-40, 2**-33])
def test_normal_hc_scaling_does_not_clip_or_split_an_unsafe_row(small):
    w = torch.ones(272, 8192, dtype=torch.bfloat16)
    w[259, -1] = small
    with pytest.raises(ValueError, match="HC"):
        probe.scaled_hc_weight(w)


def test_spare_lane_matrix_product_combines_before_rounding():
    w = torch.zeros((272, 8192), dtype=torch.bfloat16)
    w[260:] = float("nan")
    w[69, :4] = torch.tensor([1, -1, 2**-33, 2**-15])
    w[259, :4] = torch.tensor([1, -1, -(2**-32), 2**-14])
    before = w.view(torch.int16).clone()
    encoded, inverse, shift, split = banded_hc_weight(w)
    assert split == (69, 259) and shift[260:262].tolist() == [19, 18]
    assert not encoded[262:].count_nonzero() and encoded[259, 3] != 0
    assert torch.equal(w.view(torch.int16), before)
    x = torch.zeros(2, 8192, dtype=torch.half)
    x[0, :4] = torch.tensor([1, 1, 4096, 2])
    x[1, :4] = torch.tensor([2048, 2048, 0, 8192])
    ref = (x.double() @ w[:260].double().T).float()
    op = Tiled(encoded)
    partial = op(x)
    assert partial[1, 260].half().isinf()
    result = restore_hc(partial.clone(), inverse, split)
    assert torch.equal(result[:, :260], ref) and not result[:, 260:].count_nonzero()
    stats, first = probe.measure(
        op, x, encoded, lambda _: ref.half(), 2, 1, width=260, inverse=inverse, split=split
    )
    assert torch.equal(first, ref) and stats["partial_max_abs"] == 0
    assert stats["merged_fp32_changes"] == stats["merged_fp16_changes"] == 3
    assert stats["auxiliary_nonzero"] == 3 and stats["split_rows"] == [69, 259]
    wrong = first.clone()
    wrong[:, 69] = 0
    with pytest.raises(AssertionError, match="merge"):
        probe._check_bands(partial, wrong, x, encoded, inverse, split)
    partial[:, 260] = 0
    with pytest.raises(AssertionError, match="partial products"):
        probe._check_bands(partial, first, x, encoded, inverse, split)


def test_spare_lane_capacity_and_rejections():
    w = torch.ones(272, 8192, dtype=torch.bfloat16)
    direct, inv, _, split = banded_hc_weight(w)
    assert split == () and not direct[260:].count_nonzero()
    w[:12, 1] = 2**-32
    assert banded_hc_weight(w)[3] == tuple(range(12))
    w[12, 1] = 2**-32
    with pytest.raises(ValueError, match="spare"):
        banded_hc_weight(w)
    w[:13, 1] = 1
    w[0, 0] = 2**17
    with pytest.raises(ValueError, match="losslessly"):
        banded_hc_weight(w)
    for mapping in [(260,), (-1,), (0, 0), (False,), tuple(range(13))]:
        with pytest.raises(ValueError, match="lane map"):
            restore_hc(torch.zeros(2, 272), inv, mapping)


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


def test_frozen_sites_use_first_chunk_and_skip_only_lossy_hc(monkeypatch):
    class Method:
        def apply(self, projection, x, bias=None):
            assert bias is None and x.shape == (2, projection.weight.shape[1])
            return x.new_full((2, len(projection.weight)), projection.tag)

    def layer(width, tag, hc=False):
        weight = torch.ones(width, 8192 if hc else 2048, dtype=torch.bfloat16 if hc else torch.half)
        return SimpleNamespace(
            weight=weight,
            quant_method=Method(),
            tag=tag,
            bias=None,
            custom_op=None,
            gather_output=False,
            tp_size=1 if hc else 8,
        )

    def data(n, tag):
        return torch.full((2, n), tag, dtype=torch.half)

    layers = [SimpleNamespace() for _ in range(4)]
    layers[0].linear_attn = SimpleNamespace(in_proj_qkvz=layer(1536, 10))
    layers[3].self_attn = SimpleNamespace(qkv_proj=layer(1536, 13))
    values = {
        "0.layer.0.attn.input": data(2048, 0),
        "0.layer.0.in_proj_qkvz": data(1536, 10),
        "0.layer.3.attn.input": data(2048, 3),
        "0.layer.3.qkv_proj": data(1536, 13),
        "0.layer.2.hc.attn.norm": data(8192, 2),
        "0.layer.2.hc.attn.down": data(256, 12),
        "0.layer.2.hc.attn.inject": data(4, 12),
        "1.layer.0.attn.input": data(2048, -5),
    }
    for i in (0, 1):
        layers[i].mlp = SimpleNamespace(shared_expert=SimpleNamespace(gate_up_proj=layer(128, 20 + i)))
        values[f"0.layer.{i}.shared.input"] = data(2048, 10 + i)
        values[f"0.layer.{i}.shared.gate_up"] = data(128, 20 + i)
    down = layer(272, 12, True)
    down.weight[260:] = float("nan")
    layers[2].attn_hyper_connection = SimpleNamespace(
        hc_lowrank=256, hc_count=4, pad_size=12, input_mix_weight_down_block_inject=down
    )
    calls = []

    def frozen(x, w, y, original, library, device, *, hc):
        assert library == "test.so" and device.type == "cpu"
        assert torch.equal(original(x)[:, : y.shape[1]], y)
        assert (w.dtype == torch.bfloat16) == hc and (y.shape[1] == 260) == hc
        calls.append(x[0, 0].item())
        return {"input": probe._digest(x)}

    monkeypatch.setattr(probe, "frozen", frozen)
    results = probe.frozen_sites(layers, values, Method, "test.so")
    assert len(results) == 5 and calls == [0, 3, 10, 11, 2]
    assert results["0.layer.3.qkv_proj"]["observed"] == probe._digest(data(1536, 13))
    calls.clear()
    down.weight[:2, 0] = 2**-25
    results = probe.frozen_sites(layers, values, Method, "test.so")
    assert results["0.layer.2.hc.attn.down_inject"]["rejected_lossy_values"] == 2
    assert calls == [0, 3, 10, 11]
    monkeypatch.setattr(probe, "ShortProjection", lambda w, lib, device: Tiled(w))
    result = probe.frozen_sites(layers, values, Method, "test.so", scale_hc=True)["0.layer.2.hc.attn.down_inject"]
    assert result["direct_loss"] == 2 and result["shift_range"] == [0, 11]
    assert result["source_dtype"] == "torch.bfloat16" and result["live_columns"] == 260
    assert result["source_weight"] == results["0.layer.2.hc.attn.down_inject"]["source_weight"]
    assert result["fp32_variants"] == result["cube"]["variants"] == 1
    other = layer(272, 13, True)
    layers[3].mlp_hyper_connection = SimpleNamespace(
        hc_lowrank=256, hc_count=4, pad_size=12, input_mix_weight_down_block_inject=other
    )
    for name, n in [("norm", 8192), ("down", 256), ("inject", 4)]:
        values["0.layer.3.hc.mlp." + name] = data(n, 1 if name == "norm" else 13)
    with pytest.raises(ValueError, match="outlier"):
        probe.frozen_sites(layers, values, Method, "test.so", scale_hc=True, band_hc=True)
    other.weight[69, :2] = torch.tensor([2**-33, 2**-15])
    reports = probe.frozen_sites(layers, values, Method, "test.so", scale_hc=True, band_hc=True)
    assert len(reports) == 6 and reports["0.layer.3.hc.mlp.down_inject"]["split_rows"] == [69]
    layers[0].linear_attn.in_proj_qkvz.quant_method.apply = object()
    with pytest.raises(ValueError, match="in_proj_qkvz"):
        probe.frozen_sites(layers, values, Method, "test.so")


def test_short_probe_requires_removed_hooks_and_completed_baseline():
    worker = PrefillWorker()
    with pytest.raises(RuntimeError, match="completed baseline"):
        worker.check_short_cube("unused.so")
    worker._prefill_hooks, worker._prefill_baseline = object(), {"saved": True}
    with pytest.raises(RuntimeError, match="active hooks"):
        worker.check_short_cube("unused.so")


@pytest.mark.parametrize(
    "extra",
    [
        ["--pad-qkvz"],
        ["--check-projections"],
        ["--tp-size", "4"],
        ["--repeat", "5"],
        ["--interleave-ids", "42"],
        ["--max-num-batched-tokens", "17"],
        ["--kv-cache-mib", "64"],
    ],
)
@pytest.mark.parametrize("control", ["--check-short-cube", "--cube-prefill"])
def test_short_probe_rejects_mixed_controls_before_startup(tmp_path, monkeypatch, capsys, extra, control):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    trace = tmp_path / "unused"
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--model",
            str(tmp_path),
            "--real",
            "--trace-prefill",
            str(trace),
            control,
            str(config),
            "--repeat",
            "2",
            "--max-tokens",
            "1",
            "--kv-cache-mib",
            "256",
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        driver.main()
    assert exc.value.code == 2 and f"{control} needs" in capsys.readouterr().err
    assert not trace.exists()
