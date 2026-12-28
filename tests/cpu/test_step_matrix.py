"""Exercise the four-mode CPU audit on small, real checked_trace artifacts."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tools import probe, verify_step_matrix as matrix
from tools.qwen4_steps import checked_trace


def sample(prompt, mtp, budget, *, flip=False, drift=False):
    tokens = [1, 2, 3, 4, 5, 9 if flip else 6, 7, 8]
    scores = torch.arange(12).float().repeat(9, 1)
    scores[range(9), tokens + [10]] = 20
    if drift:
        scores[0, 0] = -1  # changes a nonwinning score, not top-5
    if flip:
        scores[6:] += 1000  # must be excluded after the first different prediction
    records = []
    computed = emitted = 0
    resume = 1

    def add(ids, *, partial=False, draft=0, reject=0):
        nonlocal computed, emitted, resume
        size = len(ids)
        winners = [] if partial else (tokens + [10])[emitted : emitted + 1 + draft - reject]
        event = dict(
            ids=ids,
            drafts=draft,
            rejected=reject,
            sampled=winners,
            indices=list(range(size - 1 - draft, size)),
            positions=list(range(computed, computed + size)),
            before=dict(computed=computed, total=len(prompt) + emitted, resume=resume),
        )
        records.append((event, scores[emitted : emitted + 1 + draft]))
        computed += size - reject
        emitted += len(winners)
        resume = max(1, len(winners))
        event["after"] = dict(computed=computed, total=len(prompt) + emitted, resume=resume)

    for i in range(0, len(prompt), budget):
        add(prompt[i : i + budget], partial=i + budget < len(prompt))
    metrics = None
    if mtp:
        for reject in (0, 1, 0, 1, 0):
            add([tokens[emitted - 1], 0 if reject else tokens[emitted]], draft=1, reject=reject)
        metrics = dict(draft_tokens=5, verified_tokens=5, accepted_tokens=3, rejected_tokens=2)
    else:
        for token in tokens[:-1]:
            add([token])
    return checked_trace(records, prompt, tokens, metrics)


def arguments(root, name):
    mtp, budget = matrix.MEMBERS[name]
    return SimpleNamespace(
        model=root,
        trace_steps=root / name,
        mtp=mtp,
        max_num_batched_tokens=budget,
        real=True,
        init_only=False,
        tp_size=8,
        kv_cache_mib=256,
        max_tokens=8,
        repeat=3,
        prompt_ids=matrix.C,
        interleave_ids=matrix.A,
        pd_dir=None,
        pd_role=None,
        int8_moe=None,
        int8_head=None,
        verify_ri_gdn=False,
        verify_ri_moe=False,
        logprobs=None,
        pair_head=False,
        pair_moe=False,
        pad_qkvz=False,
        check_projections=False,
        check_fixed_k=False,
        check_short_cube=None,
        cube_prefill=None,
        cube_steps=None,
        cube_layers=None,
        cube_ba=False,
        first_decode=False,
        check_ple=False,
        check_qsa=False,
        scale_short_hc=False,
        band_short_hc=False,
        tree_prefill=None,
    )


def prepare(root, monkeypatch, *, change=None):
    monkeypatch.setattr(matrix, "VOCAB", 12)
    monkeypatch.setenv("VLLM_910A_RUNTIME", str(root))
    for filename in ("runtime-910a.json", "config.json", "model.safetensors.index.json"):
        (root / filename).write_text("{}")
    for name, (mtp, budget) in matrix.MEMBERS.items():
        args = arguments(root, name)
        args.trace_steps.mkdir()
        for i, prompt in enumerate(matrix.PROMPTS, 1):
            alter = name == "mtp4" and i == 4
            report, data = sample(
                prompt, mtp, budget, flip=alter and change == "flip", drift=alter and change == "score"
            )
            score_path = args.trace_steps / f"run-{i:03d}.safetensors"
            save_file(data, score_path)
            score_path.with_suffix(".json").write_text(json.dumps(report))
        matrix.seal(args)
    for tag, prompt in (("c", matrix.C), ("a", matrix.A)):
        save_file(sample(prompt, False, 8)[1], root / tag)
    out = root / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", str(root), "--cpu-c", str(root / "c"), "--cpu-a", str(root / "a"), "--output", str(out)],
    )
    return out


def test_complete_matrix_and_no_overwrite(tmp_path, monkeypatch):
    out = prepare(tmp_path, monkeypatch)
    matrix.main()
    original = out.read_bytes()
    result = json.loads(original)
    assert not out.stat().st_mode & 0o077
    assert len(result["requests"]) == 16
    assert result["requests"]["mtp4/1"]["chunks"] == [4, 1] and result["requests"]["ar4/3"]["chunks"] == [3]
    assert {key: value["pairs"] for key, value in result["summary"].items()} == {
        "repeat": 12,
        "mode": 8,
        "budget": 8,
        "cpu": 16,
    }
    assert len({(p["left"], p["right"]) for p in result["pairs"]}) == 44
    assert all(p["compared_steps"] == 8 and p["max_abs"] == 0 for p in result["pairs"])
    with pytest.raises(SystemExit) as error:
        matrix.main()
    assert error.value.code == 2 and out.read_bytes() == original


@pytest.mark.parametrize("change", ["flip", "score"])
def test_failure_report_is_retained_and_stops_at_flip(tmp_path, monkeypatch, change):
    out = prepare(tmp_path, monkeypatch, change=change)
    with pytest.raises(SystemExit) as error:
        matrix.main()
    assert error.value.code == 1
    result = json.loads(out.read_text())
    summary = result["summary"]
    assert summary["repeat"]["changed_pairs"] == 2
    assert summary["repeat"]["flips"] == (2 if change == "flip" else 0)
    assert summary["repeat"]["rows"] == (92 if change == "flip" else 96)
    changed = [p for p in result["pairs"] if p["max_abs"]]
    assert len(changed) == 5 and all(p["right"] == "mtp4/4" for p in changed)
    for pair in changed:
        assert pair["first_different_token_index"] == (5 if change == "flip" else None)
        assert len(pair["steps"]) == (6 if change == "flip" else 8)
        assert pair["max_abs"] < 1000


@pytest.mark.parametrize("fault", ["sidecar", "mode", "runtime", "extra", "swapped-cpu"])
def test_incomplete_or_foreign_matrix_never_produces_a_report(tmp_path, monkeypatch, fault):
    out = prepare(tmp_path, monkeypatch)
    path = tmp_path / "mtp8" / "matrix.json"
    manifest = json.loads(path.read_text())
    if fault == "sidecar":
        path.with_name("run-003.json").write_text("{}")
    elif fault == "mode":
        manifest["member"] = "ar8"
    elif fault == "runtime":
        manifest["sources"]["runtime"] = "0" * 64
    elif fault == "extra":
        path.with_name("run-005.json").touch()
    else:
        monkeypatch.setattr(sys, "argv", [*sys.argv[:3], str(tmp_path / "a"), *sys.argv[4:]])
    path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as error:
        matrix.main()
    assert error.value.code == 2 and not out.exists()


@pytest.mark.parametrize("field", ["cached", "chunk", "visible", "after", "before", "metrics", "draft", "scores"])
def test_cross_check_step_evidence(monkeypatch, field):
    monkeypatch.setattr(matrix, "VOCAB", 12)
    report, run = sample(matrix.C, True, 4)
    steps = report["steps"]
    assert steps[-1]["visible"] == 1 and len(steps[-1]["sampled"]) == 2
    if field == "cached":
        report[field] = 1
    elif field == "chunk":
        steps[0]["ids"].pop()
    elif field == "visible":
        steps[-1][field] = 2
    elif field in ("before", "after"):
        steps[3][field]["resume"] = 99
    elif field == "metrics":
        report["metrics"]["rejected_tokens"] += 1
    elif field == "draft":
        steps[2]["ids"][1] = 0
    elif field == "scores":
        steps[2]["top_logits"][0][0] += 1
    with pytest.raises(ValueError):
        matrix._check_steps(report, run, True, 4)


@pytest.mark.parametrize(
    "flag",
    [
        ["--logprobs", "5"],
        ["--repeat", "2"],
        ["--int8-moe", "dummy.so"],
        ["--verify-ri-gdn"],
        ["--check-short-cube", "dummy.so"],
        ["--cube-prefill", "dummy.so"],
        ["--cube-steps", "dummy.so"],
        ["--first-decode"],
        ["--check-ple"],
        ["--cube-layers", "40"],
        ["--cube-ba"],
        ["--check-qsa"],
        ["--scale-short-hc"],
        ["--band-short-hc"],
    ],
)
def test_matrix_member_rejects_contaminated_runs_before_engine(tmp_path, monkeypatch, capsys, flag):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForCausalLM"]}))
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--model",
            str(tmp_path),
            "--real",
            "--trace-steps",
            str(tmp_path / "trial"),
            "--matrix-member",
            "--max-num-batched-tokens",
            "8",
            "--max-tokens",
            "8",
            "--kv-cache-mib",
            "256",
            "--repeat",
            "3",
            "--prompt-ids",
            *map(str, matrix.C),
            "--interleave-ids",
            *map(str, matrix.A),
            *flag,
        ],
    )
    with pytest.raises(SystemExit) as error:
        probe.main()
    assert error.value.code == 2 and "--matrix-member requires" in capsys.readouterr().err
    assert not (tmp_path / "trial").exists()
