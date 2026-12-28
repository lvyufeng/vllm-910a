"""Check scoped forward overrides and evidence from every TP rank and chunk."""

from contextlib import ExitStack
import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from tools import probe, qwen4_drift as drift, short_projection_910a as short


class Method:
    def apply(self, layer, x, bias=None):
        raise AssertionError("unexpected original method call")


def projection(n, k):
    hc = n == 272
    w = torch.zeros(n, k, dtype=torch.bfloat16 if hc else torch.float16)
    w[:, 0] = 1
    if hc:
        w[260:] = float("nan")
    return NS(
        weight=w, bias=None, quant_method=Method(), tp_size=1 if hc else 8, gather_output=False, custom_op=None
    )


def blocks(*, ba=False):
    def hc():
        return NS(hc_count=4, hc_lowrank=256, pad_size=12, input_mix_weight_down_block_inject=projection(272, 8192))

    result = []
    for i in range(4):
        block = NS(
            mlp=NS(shared_expert=NS(gate_up_proj=projection(128, 2048))),
            attn_hyper_connection=hc(),
            mlp_hyper_connection=hc(),
        )
        if i == 3:
            block.self_attn = NS(qkv_proj=projection(1536, 2048))
            block.mlp_hyper_connection.input_mix_weight_down_block_inject.weight[69, 1] = 2**-33
        else:
            block.linear_attn = NS(in_proj_qkvz=projection(1536, 2048))
            if ba:
                block.linear_attn.in_proj_ba = projection(8, 2048)
        result.append(block)
    return result


class CPU:
    def __init__(self, w, library, device):
        assert library == "fake" and device.type == "cpu"
        self.w = w.float()

    def __call__(self, x):
        return x.float() @ self.w.T


@pytest.mark.parametrize("ba", [False, True])
def test_live_calls_verify_captured_activations_after_uninstall(monkeypatch, ba):
    monkeypatch.setattr(short, "ShortProjection", CPU)
    layers, records, chunks = blocks(ba=ba), {}, [4, 1]
    with ExitStack() as stack:
        controls = drift._install_cube(stack, layers, Method, "fake", cube_ba=ba)
        assert len(controls) == (19 if ba else 16) and all(c.op is None for c in controls.values())
        for j, rows in enumerate(chunks):
            for name, ctrl in controls.items():
                p = ctrl.layer
                x = torch.zeros(rows, p.weight.shape[1], dtype=torch.half)
                x[:, 0] = 0.25 if j == 0 else -1
                x[:, 1] = 4096
                y = p.quant_method.apply(p, x)
                assert y.dtype == torch.half and y.shape == (rows, len(p.weight))
                idx, branch = name.split(".")
                tag = f"{j}.layer.{idx}."
                if ctrl.hc:
                    assert not y[:, 260:].count_nonzero()
                    tag += f"hc.{branch}."
                    records[tag + "norm"] = x
                    records[tag + "down"], records[tag + "inject"] = y[:, :256], y[:, 256:260]
                elif branch == "qkv":
                    records[tag + "attn.input"] = x
                    records[tag + ("qkv_proj" if idx == "3" else "in_proj_qkvz")] = y
                elif branch == "ba":
                    assert ctrl.encoded.shape == (16, 2048) and not ctrl.encoded[8:].count_nonzero()
                    assert y.shape == (rows, 8) and y.is_contiguous()
                    records[tag + "in_proj_ba"] = y
                else:
                    records[tag + "shared.input"], records[tag + "shared.gate_up"] = x, y
        with pytest.raises(ValueError, match="unrestored"):
            controls["0.qkv"].verify(records, chunks)
    for key, ctrl in controls.items():
        assert "apply" not in vars(ctrl.method)
        report = ctrl.verify(records, chunks)
        assert report["calls"] == chunks and report["split"] == ([69] if key == "3.mlp" else [])
        assert len(report["max_abs_to_fp64"]) == 2
    if ba:
        c = controls["2.ba"]
        c.ba_padding[1][0, 0] = float("nan")
        with pytest.raises(ValueError, match="BA padding"):
            c.verify(records, chunks)
        c.ba_padding[1].zero_()
        records["1.layer.2.in_proj_ba"][0, 7] += 1
        with pytest.raises(AssertionError, match="numerical guard"):
            c.verify(records, chunks)
    records["1.layer.0.hc.mlp.inject"][0, 1] += 1
    with pytest.raises(AssertionError, match="numerical guard"):
        controls["0.mlp"].verify(records, chunks)
    with pytest.raises(ValueError, match="Incomplete"):
        controls["1.qkv"].verify(records, [4])
    controls["0.shared"].weight[0, 0] += 1
    with pytest.raises(ValueError, match="unrestored"):
        controls["0.shared"].verify(records, chunks)


def test_control_rejects_bad_inputs_and_late_install_error():
    layers = blocks()
    p = layers[0].mlp.shared_expert.gate_up_proj
    with ExitStack() as stack:
        drift._CubeControl(stack, "0.shared", p, Method, "fake")
        x = torch.ones(1, 2048, dtype=torch.half)
        with pytest.raises(ValueError, match="owner"):
            p.quant_method.apply(object(), x)
        with pytest.raises(ValueError, match="bias"):
            p.quant_method.apply(p, x, x)
        for bad in (x[:0], x[:, :2], x.expand(17, -1), x.float()):
            with pytest.raises(ValueError, match="1..16"):
                p.quant_method.apply(p, bad)
    late = layers[3].mlp.shared_expert.gate_up_proj
    late.quant_method.apply = old = object()
    with pytest.raises(ValueError, match="existing instance"), ExitStack() as stack:
        drift._install_cube(stack, layers, Method, "fake")
    assert "apply" not in vars(p.quant_method) and late.quant_method.apply is old
    del late.quant_method.apply
    layers[3].mlp_hyper_connection.input_mix_weight_down_block_inject.weight[69, 1] = 0
    with pytest.raises(ValueError, match="split map"), ExitStack() as stack:
        drift._install_cube(stack, layers, Method, "fake")
    assert "apply" not in vars(p.quant_method)


@pytest.mark.parametrize("layers,ba,count", [(4, False, 16), (4, True, 19), (40, False, 160), (40, True, 190)])
def test_cube_selection_keeps_all_qsa_and_gdn_projections_distinct(monkeypatch, layers, ba, count):
    # Exercise the full map without allocating real weights for all 40 layers.
    targets = []
    for i in range(40):
        block = NS(mlp=NS(shared_expert=NS(gate_up_proj=f"{i}.shared")))
        for side in ("attn", "mlp"):
            hc = NS(hc_lowrank=256, hc_count=4, pad_size=12, input_mix_weight_down_block_inject=f"{i}.{side}")
            setattr(block, side + "_hyper_connection", hc)
        if i % 4 == 3:
            block.self_attn = NS(qkv_proj=f"{i}.qkv")
        else:
            block.linear_attn = NS(in_proj_qkvz=f"{i}.qkv", in_proj_ba=f"{i}.ba")
        targets.append(block)
    monkeypatch.setattr(drift, "_CubeControl", lambda stack, key, projection, method, library: projection)
    with ExitStack() as stack:
        controls = drift._install_cube(stack, targets, Method, "fake", cube_layers=layers, cube_ba=ba)
        assert len(controls) == count and all(k == v for k, v in controls.items())
        assert all(int(k.split(".")[0]) < layers for k in controls)
        assert {k for k in controls if k.endswith(".ba")} == {f"{i}.ba" for i in range(layers) if ba and i % 4 != 3}
        with pytest.raises(ValueError, match="Too few"):
            drift._install_cube(stack, targets[:4], Method, "fake", cube_layers=40)


def test_last_qsa_uses_the_correct_record(monkeypatch):
    monkeypatch.setattr(short, "ShortProjection", CPU)
    p = projection(1536, 2048)
    x = torch.ones(3, 2048).half()
    with ExitStack() as stack:
        c = drift._CubeControl(stack, "39.qkv", p, Method, "fake")
        y = p.quant_method.apply(p, x)
        with pytest.raises(ValueError, match="GDN layers only"):
            drift._CubeControl(stack, "39.ba", p, Method, "fake")
    result = c.verify({"0.layer.39.attn.input": x, "0.layer.39.qkv_proj": y}, [3])
    assert result["max_abs_to_fp64"] == [0.0]


def test_rank_summary_rejects_mixed_or_incomplete_coverage(tmp_path):
    cube = {
        k: dict(calls=[4, 1], source="same", split=[69] if k == "3.mlp" else [], max_abs_to_fp64=[0, 0])
        for k in drift._cube_sites()
    }
    for rank in range(8):
        rows = [dict(name="0.input_ids", digest="same")]
        if not rank:
            rows.append(dict(name="1.head.logits"))
        report = dict(rank=rank, chunks=[4, 1], rows=rows, cube=cube)
        path = tmp_path / f"rank-{rank}.json"
        path.write_text(json.dumps(report))
    assert drift.summarize_ranks(tmp_path, 8, baseline=True, cube=True)["cube_sites"] == 16
    with pytest.raises(ValueError, match="coverage"):
        drift.summarize_ranks(tmp_path, 8, baseline=True)
    for opts in ({"cube_layers": 40}, {"cube_ba": True}):
        with pytest.raises(ValueError, match="coverage"):
            drift.summarize_ranks(tmp_path, 8, baseline=True, cube=True, **opts)
        with pytest.raises(ValueError, match="requires Cube"):
            drift.summarize_ranks(tmp_path, 8, baseline=True, **opts)
    with pytest.raises(ValueError, match="4 or 40"):
        drift.summarize_ranks(tmp_path, 8, baseline=True, cube=True, cube_layers=39)
    for field, bad in [("calls", [4]), ("source", "different"), ("max_abs_to_fp64", [-1, 0]), ("split", [])]:
        old = cube["3.mlp"][field]
        cube["3.mlp"][field] = bad
        path.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="Cube"):
            drift.summarize_ranks(tmp_path, 8, baseline=True, cube=True)
        cube["3.mlp"][field] = old
    del cube["0.shared"]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="coverage"):
        drift.summarize_ranks(tmp_path, 8, baseline=True, cube=True)


def test_cannot_mix_posthoc_and_live_projections(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    dest = tmp_path / "unused"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--model",
            str(tmp_path),
            "--real",
            "--trace-prefill",
            str(dest),
            "--cube-prefill",
            str(config),
            "--check-short-cube",
            str(config),
            "--repeat",
            "3",
            "--max-tokens",
            "1",
            "--kv-cache-mib",
            "256",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and "--cube-prefill needs" in capsys.readouterr().err
    assert not dest.exists()


@pytest.mark.parametrize("flags", [["--cube-layers", "4"], ["--cube-layers", "40"], ["--cube-ba"]])
def test_cube_scope_requires_live_controls(tmp_path, monkeypatch, capsys, flags):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(sys, "argv", ["probe", "--model", str(tmp_path), "--real", *flags])
    with pytest.raises(SystemExit) as exc:
        probe.main()
    assert exc.value.code == 2 and "require --cube-prefill" in capsys.readouterr().err
