"""Controls for local GEMMs after a real prefill trace, without weights on disk."""

from types import SimpleNamespace as NS

import pytest
import torch

from tools import probe_projection_910a as controls, qwen4_drift as drift


class Fixed:
    def __init__(self, corrupt=None):
        self.sizes = []
        self.corrupt = corrupt

    def apply(self, layer, x, bias=None):
        self.sizes.append(len(x))
        assert not x[3:].count_nonzero() and bias is None
        if self.corrupt == "input":
            x[0, 0].add_(1)
        elif self.corrupt == "weight":
            layer.weight[0, 0].add_(1)
        return torch.nn.functional.linear(x, layer.weight)


def projection(corrupt=None):
    return NS(
        weight=torch.eye(4).half(), bias=None, quant_method=Fixed(corrupt), custom_op=None, gather_output=False
    )


def test_keeps_inputs_and_ignores_unused_columns():
    x = torch.arange(12).view(3, 4).half()
    layer = projection()
    layer.weight[-1].fill_(float("nan"))
    observed = x[:, :3].contiguous()
    stats = controls.frozen_projection(layer, Fixed, x, observed, padding=1, split=2, repeats=3)
    assert layer.quant_method.sizes == [3] * 3 + [64] * 3 + [128] * 3
    assert stats["input"] == drift._digest(x) and stats["observed"] == drift._digest(observed)
    assert stats["original"] == stats["pad64"] == stats["pad128"]
    assert stats["original"]["variants"] == 1 and stats["original"]["matches_live"] == 3
    assert stats["original"]["max_abs_to_fp64"] == 0
    for key in ("down", "inject"):
        assert stats["original"][key]["matches_live"] == 3
    for args in ((x, x), (x.float(), observed), (x[:0], observed[:0])):
        with pytest.raises(ValueError, match="unmodified"):
            controls.frozen_projection(layer, Fixed, *args, padding=1)
    layer.quant_method.apply = lambda *args: None
    with pytest.raises(ValueError, match="unmodified"):
        controls.frozen_projection(layer, Fixed, x, observed, padding=1)


@pytest.mark.parametrize("corrupt", ["input", "weight"])
def test_reject_mutation(corrupt):
    x = torch.arange(12).view(3, 4).half()
    before = x.clone()
    with pytest.raises(ValueError, match=corrupt + " changed"):
        controls.frozen_projection(projection(corrupt), Fixed, x, x, repeats=2)
    assert torch.equal(x, before)


def test_replicated_hc_keeps_bf16_storage_only_on_the_exact_layout():
    class Mixed:
        def apply(self, layer, x, bias=None):
            assert layer.weight.dtype == torch.bfloat16 and x.dtype == torch.float16
            # Fake the dispatch; the actual NPU operator is tested on the device.
            return x[:, :272].clone()

    w = torch.eye(272, 8192, dtype=torch.bfloat16)
    x = torch.arange(8192, dtype=torch.float16).view(1, 8192)
    layer = NS(weight=w, quant_method=Mixed(), custom_op=None, gather_output=False, bias=None)
    stats = controls.frozen_projection(layer, Mixed, x, x[:, :260], padding=12, split=256, repeats=2)
    assert stats["weight_dtype"] == "torch.bfloat16" and stats["weight"] == drift._digest(w)
    assert stats["original"]["max_abs_to_fp64"] == 0
    with pytest.raises(ValueError, match="unmodified"):
        controls.frozen_projection(layer, Mixed, x, x[:, :260], padding=12, split=255, repeats=2)


def test_parts_count_different_matches():
    y = torch.ones(2, 5).half()
    changed = y.clone()
    changed[0, 1] = 2
    outputs = iter((y, changed, y))
    stats = controls.measure(lambda: next(outputs), y.double(), 3, observed=changed, split=4)
    assert stats["variants"] == stats["down"]["variants"] == 2
    assert stats["matches_live"] == stats["down"]["matches_live"] == 1
    assert stats["inject"]["variants"] == 1 and stats["inject"]["matches_live"] == 3


@pytest.mark.parametrize("fixed_k", [False, True])
def test_live_sites_and_only_first_chunk(monkeypatch, fixed_k):
    expected_flag = fixed_k

    def frozen(layer, method_type, inputs, observed, *, padding=0, split=None, fixed_k=None):
        assert fixed_k is expected_flag
        return inputs.item(), observed.flatten().tolist(), padding, split

    monkeypatch.setattr(controls, "frozen_projection", frozen)
    layers, values = [], {}
    for i in (0, 1):
        pre = f"0.layer.{i}.shared."
        values[pre + "input"] = torch.tensor([i])
        values[pre + "gate_up"] = torch.tensor([i + 1])
        proj = NS(weight=torch.empty((128, 2048), device="meta"), tp_size=8)
        layers.append(NS(mlp=NS(shared_expert=NS(gate_up_proj=proj))))
    h = "0.layer.2.hc.attn."
    for i, key in enumerate(("norm", "down", "inject"), 3):
        values[h + key] = torch.tensor([[i]])
    down = NS(weight=torch.empty((272, 8192), device="meta"), tp_size=1)
    hc = NS(input_mix_weight_down_block_inject=down, hc_count=4, hc_lowrank=256, pad_size=12)
    layers.append(NS(attn_hyper_connection=hc))
    assert drift._frozen_sites(layers, values, object, fixed_k=fixed_k) == {
        "0.layer.0.shared.gate_up": (0, [1], 0, None),
        "0.layer.1.shared.gate_up": (1, [2], 0, None),
        "0.layer.2.hc.attn.down_inject": (3, [4, 5], 12, 256),
    }
    hc.pad_size = 0
    with pytest.raises(ValueError, match="replicated HC"):
        drift._frozen_sites(layers, values, object, fixed_k=fixed_k)


@pytest.mark.parametrize("n", [1, 4, 5, 16])
def test_fixed_tree_preserves_row_order_and_uses_separate_adds(n):
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(n, 2048, generator=rng).half().float()
    w = torch.randn(128, 2048, generator=rng).half().float()
    before_x, before_w = x.clone(), w.clone()
    y = controls._tree_dot(x.T.contiguous(), w.T.contiguous())
    assert y.shape == (n, 128) and y.dtype == torch.float32
    assert torch.equal(y.view(torch.int32), controls._host_tree(x, w).view(torch.int32))
    torch.testing.assert_close(y.double(), x.double() @ w.double().T, atol=4e-5, rtol=1e-6)
    assert torch.equal(x, before_x) and torch.equal(w, before_w)


def test_fixed_k_excludes_unused_hc_weights_and_distinguishes_cast():
    x = torch.ones(1, 8192, dtype=torch.float16)
    w = torch.zeros(272, 8192, dtype=torch.bfloat16)
    w[260:].fill_(float("nan"))
    # 1 + 2^-12 is exact in FP32, but not in the final FP16 cast.
    w[:260, 0], w[:260, 4096] = 1, 2**-12
    observed = torch.ones(1, 260, dtype=torch.float16)
    observed[0, 259] = 0
    result = controls.fixed_k_control(x, w, observed, "cpu", 2, 256)
    assert result["fp32_variants"] == result["variants"] == 1
    assert result["fp32_matches_cpu"] == 2 and result["fp32_max_abs_to_cpu"] == 0
    assert result["fp32_max_abs_to_fp64"] == 0 and result["max_abs_to_fp64"] == 2**-12
    assert result["down"]["matches_live"] == 2 and result["inject"]["matches_live"] == 0
    assert result["cast_mismatches"] == result["rounded_reference_mismatches"] == 0


def test_device_tree_variation_hidden_by_fp16_is_reported(monkeypatch):
    x = torch.ones(1, 2048, dtype=torch.float16)
    w = torch.zeros(128, 2048, dtype=torch.float16)
    w[:, 0] = 1
    outputs = iter([torch.ones(1, 128), torch.full((1, 128), 1 + 2**-15)])
    monkeypatch.setattr(controls, "_tree_dot", lambda x, w: next(outputs))
    result = controls.fixed_k_control(x, w, x[:, :128], "cpu", 2)
    assert result["variants"] == 1 and result["fp32_variants"] == 2
    assert result["fp32_matches_cpu"] == 1 and result["fp32_max_abs_to_cpu"] == 2**-15


def test_bad_fixed_tree_operands_fail_before_device_execution():
    x = torch.zeros(2048, 4)
    w = torch.zeros(2048, 128)
    for inputs, weights in [(x.half(), w), (x[:1024], w[:1024]), (x, w[:, :64]), (x, w[:-1])]:
        with pytest.raises(ValueError, match="K-major"):
            controls._tree_dot(inputs, weights)
    observed = torch.zeros(4, 128).half()
    for repeat in (False, 0, 1, 65):
        with pytest.raises(ValueError, match="frozen TP8"):
            controls.fixed_k_control(x.T.half(), w.T.half(), observed, "meta", repeat)
    w[0, 0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        controls.fixed_k_control(x.T.half(), w.T.half(), observed, "meta", 2)
