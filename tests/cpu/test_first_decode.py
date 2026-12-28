"""Two scored forwards, real eager GDN slots and the routed weight conversion."""

import json
import sys
from contextlib import ExitStack
from types import SimpleNamespace as NS

import pytest
import torch
from helpers import load_overlay
from test_gdn_replay import Layer
from test_verify_cube_prefill import reports

from tools import probe, qwen4_drift as drift, qwen4_first_decode as decode, verify_cube_prefill as verify


C = [760, 6511, 314, 9338, 369]


def test_consumed_token_and_both_greedy_rows_are_checked():
    r = drift._Recorder(C, 0, first_decode=True)
    for i, ids in enumerate((C, [2])):
        assert not r.complete
        positions = torch.arange(len(ids)) + 5 * i
        r._begin(None, (), dict(input_ids=torch.tensor(ids), positions=positions.expand(3, -1)))
        scores = torch.zeros(1, 4)
        scores[0, 2 + i] = 1
        r._end(None, [None, torch.ones(1, 2)], scores)
        scores.zero_()
    assert r.complete
    records = r.collect(0, [2, 3])
    assert records["0.head.logits"][0, 2] == records["1.head.logits"][0, 3] == 1
    for wrong in [[2, 2], [1, 3]]:
        with pytest.raises(ValueError, match="Greedy"):
            r.collect(0, wrong)
    r.records["1.input_ids"].add_(1)
    with pytest.raises(ValueError, match="history"):
        r.collect(0, [2, 3])
    bad = drift._Recorder(C, 0, first_decode=True)
    with pytest.raises(ValueError, match="whole prompt"):
        bad._begin(None, (), dict(input_ids=torch.arange(4)))


def test_actual_expert_conversion_and_unmodified_gate():
    moe = load_overlay("ops/fused_moe/moe_910a.py")

    class Method:
        def apply(self, layer, x, bias):
            assert bias is None
            return x[:, :256].clone()

    gate = NS(
        weight=torch.ones(256, 2048).half(),
        bias=None,
        quant_method=Method(),
        out_dtype=torch.float32,
        is_unquantized=True,
    )
    layer = NS(
        w13_weight=torch.ones(8, 4, 2).half(),
        w2_weight=torch.ones(8, 2, 2).half(),
        moe_config=NS(num_experts=8, has_bias=False),
        router=NS(eplb_state=None),
        apply_router_weight_on_input=False,
    )
    records = {}
    with ExitStack() as stack:

        def save(field, value):
            assert tag + field not in records
            records[tag + field] = value.clone()

        check = decode.observe_gate(stack, gate, save, drift._override, drift._digest)
        for i, n in enumerate([5, 1]):
            tag = f"{i}.layer.3."
            states = torch.randn(n, 2048).half()
            result = gate.quant_method.apply(gate, states)
            assert torch.equal(result, states[:, :256])
            save("router.logits", result.float())
            weights = torch.rand(n, 8)
            save("experts.weights", weights)
            ids = torch.arange(8).expand(n, -1).int()
            expected = moe.apply_unquantized_moe_910a(layer, states[:, :2], weights, ids)
            with decode.WeightCast(weights, lambda value: save("experts.cast", value)):
                weights.clone().to(dtype=torch.half)
                actual = moe.apply_unquantized_moe_910a(layer, states[:, :2], weights, ids)
            assert torch.equal(expected, actual)
        with pytest.raises(ValueError, match="Unrestored"):
            check()
    assert check() == drift._digest(gate.weight)
    decode.check_layer(records, 3, [5, 1], drift._digest)
    records["0.layer.3.experts.cast"][0, 0] += 1
    with pytest.raises(ValueError, match="cast"):
        decode.check_layer(records, 3, [5, 1], drift._digest)
    gate.weight[0, 0] = 0
    with pytest.raises(ValueError, match="changed gate"):
        check()
    gate.weight_fp32 = gate.weight.float()
    with ExitStack() as stack, pytest.raises(ValueError, match="FP16 gate"):
        decode.observe_gate(stack, gate, save, drift._override, drift._digest)


@pytest.mark.parametrize("transposed", [True, False])
def test_live_cache_handoff_only_reads_active_history(transposed):
    gdn = load_overlay("attention/gdn_910a.py")
    layer = Layer(gdn, False, transposed=transposed)
    records = {}

    def save(field, value):
        records[tag + field] = value.clone().contiguous()

    with ExitStack() as stack:
        decode.observe_state(stack, layer, save, drift._override, gdn, lambda: layer.md)
        for i, n in enumerate([5, 1]):
            tag = f"{i}.layer.0."
            layer.call(n, (4,), decode=bool(i))
            for name, k in [("gate.input", 2048), ("gate.raw", 256), ("experts.cast", 8)]:
                save(name, torch.zeros(n, k).half())
            save("router.logits", torch.zeros(n, 256))
            save("experts.weights", torch.zeros(n, 8))
        with pytest.raises(ValueError, match="schedule"):
            layer.call(1, (4,), decode=True)
    assert "_forward_core" not in vars(layer)
    assert all(t[0].isnan().all() for t in layer.kv_cache)
    assert all(t.isfinite().all() for t in records.values())
    assert "0.layer.0.gdn.state_in" not in records
    decode.check_layer(records, 0, [5, 1], drift._digest)
    records["1.layer.0.gdn.state_in"].add_(1)
    with pytest.raises(ValueError, match="discontinuity"):
        decode.check_layer(records, 0, [5, 1], drift._digest)


def _decode_reports(tmp_path):
    reports(tmp_path, layers=40, ba=True, chunks=(5, 1))
    for t in [1, 2]:
        for rank in range(8):
            p = tmp_path / f"run-{t:03d}/rank-{rank}.json"
            report = json.loads(p.read_text())
            report["decode"] = dict(tokens=[11751, 13], gate_sources={str(i): f"{i:032x}" for i in range(40)})
            old = report["rows"]
            rows = []

            def add(name, shape, dtype="float16", value="a" * 32):
                rows.append(dict(name=name, shape=shape, dtype="torch." + dtype, digest=value))

            for i, ids in enumerate([C, [11751]]):
                n = len(ids)
                add(f"{i}.input_ids", [n], "int32", drift._digest(torch.tensor(ids, dtype=torch.int32)))
                add(f"{i}.positions", [3, n], "int64", drift._digest(torch.arange(5 * i, 5 * i + n).repeat(3, 1)))
                rows.extend(r for r in old if r["name"].startswith(f"{i}.layer."))
                ple = f"{i}.layer.1.ple."
                for field in ("input", "gate", "conv_input", "output"):
                    add(ple + field, [n, 8192])
                for field in ("embedding", "kv_input"):
                    add(ple + field, [n, 2048])
                add(ple + "kv", [n, 10240])
                if i:
                    add(ple + "state_in", [9, 8192])
                add(ple + "state_out", [9, 8192], value="b" * 32 if i else "a" * 32)
                for j in range(40):
                    tag = f"{i}.layer.{j}."
                    for name, k, dtype in [
                        ("gate.input", 2048, "float16"),
                        ("gate.raw", 256, "float16"),
                        ("router.logits", 256, "float32"),
                        ("experts.cast", 8, "float16"),
                        ("experts.weights", 8, "float32"),
                    ]:
                        add(tag + name, [n, k], dtype)
                    if j % 4 != 3:
                        for field, shape, dtype in (
                            ("conv", [3, 1024], "float16"),
                            ("state", [4, 128, 128], "float32"),
                        ):
                            add(tag + "gdn." + field + "_out", shape, dtype, f"{rank + i:032x}")
                            if i:
                                add(tag + "gdn." + field + "_in", shape, dtype, f"{rank:032x}")
                add(f"{i}.head.input", [1, 2048])
                if rank == 0:
                    add(f"{i}.head.logits", [1, 248320])
            if t == 2:
                for row in rows:
                    row["baseline_digest"] = row["digest"]
                    if rank == 0 and row["name"].endswith(".head.logits"):
                        row.update(digest="b" * 32, changed=1, max_abs=0.125)
                    if rank == 1 and row["name"] == "1.layer.15.gate.raw":
                        row.update(digest="c" * 32, changed=1, max_abs=0.00390625)
            report["rows"] = rows
            p.write_text(json.dumps(report))


def test_rank_summaries_count_both_logits_and_validate_gate_sources(tmp_path):
    _decode_reports(tmp_path)
    with pytest.raises(ValueError, match="Unexpected first decode"):
        verify.audit(tmp_path, 40, True)
    out = verify.audit(tmp_path, 40, True, True)
    assert out["calls"] == 6080 and out["gate_conditions"] == 80
    assert out["gate_variations"] == [dict(site="1.layer.15.", input_digest="a" * 32, outputs=2)]
    second = out["runs"][1]
    assert second["changed_sites"] == 3 and second["first"]["name"] == "0.head.logits"
    assert second["prefill_logits_max_abs"] == second["logits_max_abs"] == 0.125
    assert second["first_decode"]["name"] == "1.layer.15.gate.raw"
    assert second["first_rank_disagreement"] == "1.layer.15.gate.raw"
    p = tmp_path / "run-002/rank-7.json"
    report = json.loads(p.read_text())
    for row in report["rows"]:
        if row["name"] == "1.layer.2.gdn.conv_in":
            row.update(digest="d" * 32, changed=1, max_abs=1)
    p.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Discontinuous"):
        verify.audit(tmp_path, 40, True, True)


@pytest.mark.parametrize(
    "field,update,reason",
    [
        ("1.layer.1.ple.state_in", {"digest": "f" * 32}, "Discontinuous"),
        ("1.layer.1.ple.state_out", {"shape": [8, 8192]}, "layout"),
        ("1.layer.1.ple.kv", {"dtype": "torch.float32"}, "layout"),
        ("1.layer.1.gdn.state_out", {"dtype": "torch.float16"}, "layout"),
        ("0.layer.38.gdn.conv_out", {"shape": [1024, 3]}, "layout"),
        ("1.input_ids", {"dtype": "torch.float32"}, "layout"),
        ("1.layer.1.experts.ids", {"dtype": "torch.float32"}, "layout"),
    ],
)
def test_decode_rejects_consistently_invalid_evidence(tmp_path, field, update, reason):
    # All reports have the same faulty metadata. Comparing only between
    # ranks or with the initial request would silently accept this case.
    _decode_reports(tmp_path)
    for path in tmp_path.glob("run-*/rank-*.json"):
        report = json.loads(path.read_text())
        row = next(r for r in report["rows"] if r["name"] == field)
        row.update(update)
        if "baseline_digest" in row:
            row["baseline_digest"] = row["digest"]
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=reason):
        verify.audit(tmp_path, 40, True, True)


@pytest.mark.parametrize(
    "flags",
    [
        ["--max-tokens", "1"],
        ["--cube-layers", "4"],
        ["--check-qsa"],
        ["--logprobs", "2"],
        ["--max-num-batched-tokens", "4"],
    ],
)
def test_incompatible_control_rejected_before_engine(monkeypatch, tmp_path, capsys, flags):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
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
            str(tmp_path / "dest"),
            "--first-decode",
            "--cube-prefill",
            str(config),
            "--cube-layers",
            "40",
            "--cube-ba",
            "--repeat",
            "3",
            "--max-num-batched-tokens",
            "8",
            "--prompt-ids",
            *map(str, C),
            "--kv-cache-mib",
            "256",
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and "--first-decode requires" in capsys.readouterr().err
    assert not (tmp_path / "dest").exists()


def test_ple_gate_replay_is_posthoc_and_frozen():
    ops = load_overlay("models/qwen4_exp/ple_ops_910a.py")
    rng = torch.Generator().manual_seed(910)
    kv, x = [torch.randn(1, n, generator=rng).half() for n in (10240, 8192)]
    weights = torch.randn(3, 8192, generator=rng).half()
    layers = [NS(weight=w, eps=1e-6) for w in weights]
    ple = NS(norm_key=layers[0], norm_query=layers[1], norm_conv=layers[2])
    gate, conv = ops.ple_gate_910a(*kv.split([8192, 2048], -1), x, *weights, 1e-6)
    values = dict(input=x, kv=kv, gate=gate, conv_input=conv)
    records = {"1.layer.1.ple." + name: t for name, t in values.items()}
    fingerprints = {name: drift._digest(t) for name, t in values.items()}
    result = decode.replay_ple(ple, records, ops, drift._digest, 3)
    assert result["inputs"] == fingerprints == {name: drift._digest(t) for name, t in values.items()}
    cases = result["results"]
    assert cases["module"]["conv_input"]["matches_live"] == 3
    assert cases["module"]["gate"] == cases["both"]["gate"]
    assert cases["both"] == cases["frozen_tree"]
    assert cases["norm_only"] == cases["frozen_sum"]
    assert cases["dot_only"]["products"] == cases["original"]["products"]
    assert all(stage["variants"] == 1 for case in cases.values() for stage in case.values())
    with pytest.raises(RuntimeError, match="no active hooks"):
        drift.PrefillWorker().check_frozen_ple()
    kv[0, 0] = float("nan")
    with pytest.raises(ValueError, match="operand"):
        decode.replay_ple(ple, records, ops, drift._digest, 3)
