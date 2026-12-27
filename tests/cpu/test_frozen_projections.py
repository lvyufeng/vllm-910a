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


def test_live_sites_and_only_first_chunk(monkeypatch):
    def frozen(layer, method_type, inputs, observed, *, padding=0, split=None):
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
    assert drift._frozen_sites(layers, values, object) == {
        "0.layer.0.shared.gate_up": (0, [1], 0, None),
        "0.layer.1.shared.gate_up": (1, [2], 0, None),
        "0.layer.2.hc.attn.down_inject": (3, [4, 5], 12, 256),
    }
    hc.pad_size = 0
    with pytest.raises(ValueError, match="replicated HC"):
        drift._frozen_sites(layers, values, object)
