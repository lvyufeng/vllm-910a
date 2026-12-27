"""Bounded prefill intervention; never alter model parameters or shared classes."""

from contextlib import ExitStack
import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from tools import probe, qwen4_drift as drift
from tools.probe_projection_910a import _host_tree


class Method:
    def apply(self, layer, x, bias=None):
        raise AssertionError("unexpected original call")


def projection(hc):
    shape = (272, 8192) if hc else (128, 2048)
    weight = torch.zeros(shape, dtype=torch.bfloat16 if hc else torch.float16)
    weight[:, 0] = 1
    weight[:, shape[1] // 2] = -0.25
    if hc:
        weight[260:].fill_(float("nan"))
    return NS(
        weight=weight, tp_size=1 if hc else 8, custom_op=None, bias=None, gather_output=False, quant_method=Method()
    )


@pytest.mark.parametrize("hc", [False, True])
def test_exact_expansion_padding_and_uninstall(hc):
    p = projection(hc)
    weight = p.weight
    width = 260 if hc else 128
    before = drift._digest(weight)
    sizes = []
    with ExitStack() as stack:
        drift._tree_projection(stack, p, Method, sizes, hc=hc)
        for n in [4, 1]:
            x = torch.randn(n, weight.shape[1], generator=torch.Generator().manual_seed(4)).half()
            y = p.quant_method.apply(p, x)
            assert y.shape == (n, len(weight)) and y.dtype == x.dtype
            assert torch.equal(y[:, :width], _host_tree(x.float(), weight[:width].float()).half())
            assert not y[:, width:].count_nonzero()
        for bad in (x.float(), x[:0], x[:, :-1], x.expand(17, -1)):
            with pytest.raises(ValueError, match="1..16"):
                p.quant_method.apply(p, bad)
        with pytest.raises(ValueError, match="owner"):
            p.quant_method.apply(object(), x)
        with pytest.raises(ValueError, match="bias"):
            p.quant_method.apply(p, x, x)
        assert sizes == [4, 1]
    assert p.weight is weight and before == drift._digest(weight)
    assert "apply" not in vars(p.quant_method)


def blocks():
    def group():
        return NS(hc_lowrank=256, hc_count=4, pad_size=12, input_mix_weight_down_block_inject=projection(True))

    return [
        NS(
            mlp=NS(shared_expert=NS(gate_up_proj=projection(False))),
            attn_hyper_connection=group(),
            mlp_hyper_connection=group(),
        )
        for _ in range(4)
    ]


def attached(layers):
    active = set()
    for i, block in enumerate(layers):
        for name, layer in [
            ("shared", block.mlp.shared_expert.gate_up_proj),
            ("attn", block.attn_hyper_connection.input_mix_weight_down_block_inject),
            ("mlp", block.mlp_hyper_connection.input_mix_weight_down_block_inject),
        ]:
            if "apply" in vars(layer.quant_method):
                active.add(f"{i}.{name}")
    return active


@pytest.mark.parametrize("mode,names", [("shared", ["shared"]), ("shared-hc", ["shared", "attn", "mlp"])])
def test_exact_scope_and_early_failure_cleanup(mode, names):
    layers = blocks()
    expected = {f"{i}.{name}" for i in range(3) for name in names}
    with ExitStack() as stack:
        calls = drift._install_tree(stack, layers, Method, mode)
        assert set(calls) == attached(layers) == expected
        assert len({id(v) for v in calls.values()}) == len(calls)
    assert not attached(layers)
    layers[2].mlp.shared_expert.gate_up_proj.tp_size = 4
    with pytest.raises(ValueError, match="TP8"), ExitStack() as stack:
        drift._install_tree(stack, layers, Method, mode)
    assert not attached(layers)


def test_shared_method_override_is_never_overwritten():
    layers = blocks()
    method = layers[1].mlp.shared_expert.gate_up_proj.quant_method
    old = method.apply = object()
    with pytest.raises(ValueError, match="override"), ExitStack() as stack:
        drift._install_tree(stack, layers, Method, "shared")
    assert attached(layers) == {"1.shared"} and method.apply is old


def test_every_rank_must_run_every_intervention_for_every_chunk(tmp_path):
    chunks = [4, 1]
    padded = {str(i): chunks for i in range(40) if i % 4 != 3}
    sites = {f"{i}.{name}": chunks for i in range(3) for name in ["shared", "attn", "mlp"]}
    for rank in range(8):
        rows = [{"name": "0.input_ids", "digest": "same"}]
        if not rank:
            rows.append({"name": "1.head.logits"})
        report = dict(rank=rank, chunks=chunks, rows=rows, padded_qkvz=padded, tree_calls=sites)
        path = tmp_path / f"rank-{rank}.json"
        path.write_text(json.dumps(report))
    summary = drift.summarize_ranks(tmp_path, 8, baseline=True, pad_qkvz=True, tree="shared-hc")
    assert summary["tree_sites"] == 9 and summary["tree"] == "shared-hc"
    for wrong in (None, "shared"):
        with pytest.raises(ValueError, match="tree projection coverage"):
            drift.summarize_ranks(tmp_path, 8, baseline=True, pad_qkvz=True, tree=wrong)
    sites["2.attn"] = [4]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="tree projection coverage"):
        drift.summarize_ranks(tmp_path, 8, baseline=True, pad_qkvz=True, tree="shared-hc")
    recorder = drift._Recorder([1, 2, 3, 4, 5], 0)
    recorder.tree_calls, recorder.chunks, recorder.complete = sites, chunks, True
    with pytest.raises(ValueError, match="tree projection coverage"):
        recorder.collect(40)


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--check-projections"],
        ["--repeat", "5"],
        ["--kv-cache-mib", "512"],
        ["--interleave-ids", "4", "5"],
        ["--max-num-batched-tokens", "17"],
    ],
)
def test_reject_unbounded_prefill_before_engine(monkeypatch, tmp_path, capsys, extra):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    dest = tmp_path / "trace"
    args = [
        "probe",
        "--model",
        str(tmp_path),
        "--real",
        "--tree-prefill",
        "shared-hc",
        "--trace-prefill",
        str(dest),
        "--repeat",
        "2",
        "--max-tokens",
        "1",
        "--kv-cache-mib",
        "256",
    ]
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(sys, "argv", args + (["--pad-qkvz", *extra] if extra else []))
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and "--tree-prefill requires" in capsys.readouterr().err
    assert not dest.exists()
