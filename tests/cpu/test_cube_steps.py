"""Isolation and coverage of the 190-site multi-step control."""

import json
import sys
from types import SimpleNamespace as NS

import pytest
from safetensors.torch import save_file
from test_step_matrix import arguments, prepare, sample
from test_steps import PROMPT, Worker, step

from tools import qwen4_steps, verify_cube_steps as cube, verify_step_matrix as matrix
from tools.qwen4_drift import _cube_sites


def member(root, monkeypatch, name, change=None):
    monkeypatch.setattr(matrix, "VOCAB", 12)
    monkeypatch.setenv("VLLM_910A_RUNTIME", str(root))
    for filename in ("runtime-910a.json", "config.json", "model.safetensors.index.json"):
        (root / filename).write_text("{}")
    args = arguments(root, name)
    args.matrix_member = False
    args.cube_steps = root / "test.so"
    args.cube_steps.write_bytes(b"not executable")
    sources = cube.prepare(args)
    args.trace_steps.mkdir()
    reports = []
    for i, prompt in enumerate(matrix.PROMPTS, 1):
        trace, data = sample(
            prompt,
            args.mtp,
            args.max_num_batched_tokens,
            flip=change == "flip" and i == 4,
            drift=change == "score" and i == 4,
        )
        sizes = [len(e["ids"]) for e in trace["steps"]]
        if args.mtp:
            trace["extra_worker_steps"] = 1
            sizes.append(2)
        ranks = [dict(sites=190, spans=sizes, hc="a" * 64, weights=f"{r:064x}") for r in range(8)]
        trace["cube_steps"] = ranks[0]
        f = args.trace_steps / f"run-{i:03d}.safetensors"
        save_file(data, f)
        f = f.with_suffix(".json")
        f.write_text(json.dumps(trace))
        reports.append(cube.check_replies(list(reversed(list(enumerate(ranks)))), f))
    for tag, prompt in (("c", matrix.C), ("a", matrix.A)):
        save_file(sample(prompt, False, 8)[1], root / tag)
    if change == "lib":
        args.cube_steps.write_bytes(b"different")
    cube.seal(args, sources, reports)
    return args.trace_steps


def test_partial_and_complete_matrices(tmp_path, monkeypatch):
    paths = [member(tmp_path, monkeypatch, name) for name in matrix.MEMBERS]
    for n, expected in [(1, 7), (2, 18), (4, 44)]:
        result = cube.audit(paths[:n], tmp_path / "c", tmp_path / "a")
        assert result["diagnostic"] == "cube-190" and len(result["pairs"]) == expected
        assert result["summary"]["repeat"]["pairs"] == n * 3
        assert not any(r["max_abs"] for r in result["pairs"])
        if n == 1:
            assert result["projection_calls"] == 4 * 8 * 190 * 8
    with pytest.raises(ValueError, match="Repeated"):
        cube.audit(paths[:1] * 2, tmp_path / "c", tmp_path / "a")
    with pytest.raises(ValueError, match="four trace pairs"):
        matrix.audit(tmp_path, tmp_path / "c", tmp_path / "a")
    assert result["requests"]["mtp4/1"]["spans"][:2] == [4, 1]
    assert result["requests"]["mtp4/1"]["extra_worker_steps"] == 1


@pytest.mark.parametrize("fault", ["lib", "sites", "spans", "rank", "hc", "shard", "foreign", "modified"])
def test_incomplete_coverage(tmp_path, monkeypatch, fault):
    if fault == "lib":
        with pytest.raises(ValueError, match="sources"):
            member(tmp_path, monkeypatch, "ar8", fault)
        assert not (tmp_path / "ar8" / cube.MANIFEST).exists()
        return
    paths = [member(tmp_path, monkeypatch, name) for name in ("ar8", "mtp4")]
    manifest = paths[1] / cube.MANIFEST
    doc = json.loads(manifest.read_text())
    worker = doc["reports"][1][6]
    if fault == "sites":
        worker["sites"] = 189
    elif fault == "spans":
        worker["spans"].pop()
    elif fault == "rank":
        doc["reports"][0].pop()
    elif fault == "hc":
        worker["hc"] = "b" * 64
    elif fault == "shard":
        worker["weights"] = "b" * 64
    elif fault == "foreign":
        doc["sources"]["library"] = "b" * 64
    else:
        (paths[1] / "run-001.json").write_text("{}")
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        cube.audit(paths, tmp_path / "c", tmp_path / "a")


@pytest.mark.parametrize("change", ["flip", "score"])
def test_failure_report_keeps_only_common_history(tmp_path, monkeypatch, change):
    path = member(tmp_path, monkeypatch, "ar8", change)
    output = tmp_path / "audit.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            str(path),
            "--cpu-c",
            str(tmp_path / "c"),
            "--cpu-a",
            str(tmp_path / "a"),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cube.main()
    assert exc.value.code == 1
    data = json.loads(output.read_text())
    assert data["summary"]["repeat"]["changed_pairs"] == 2
    assert data["summary"]["repeat"]["flips"] == (2 if change == "flip" else 0)
    assert all(r["max_abs"] < 1000 for r in data["pairs"])
    with pytest.raises(SystemExit) as exc:
        cube.main()
    assert exc.value.code == 2


def test_clean_member_rejects_diagnostic_marker_even_if_file_digests_match(tmp_path, monkeypatch):
    prepare(tmp_path, monkeypatch)
    path = tmp_path / "ar8"
    trace = path / "run-001.json"
    trace.write_text(json.dumps(dict(json.loads(trace.read_text()), cube_steps={})))
    manifest = path / "matrix.json"
    data = json.loads(manifest.read_text())
    data["files"][trace.name] = matrix._sha(trace)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Diagnostic"):
        matrix.audit(tmp_path, tmp_path / "c", tmp_path / "a")


@pytest.mark.parametrize("key", ["matrix_member", "verify_ri_gdn", "cube_ba", "int8_moe", "check_qsa", "init_only"])
def test_workload_forbids_other_controls(tmp_path, key):
    args = arguments(tmp_path, "ar8")
    args.cube_steps = tmp_path / "local.so"
    args.cube_steps.write_text("unused")
    args.matrix_member = False
    setattr(args, key, True)
    with pytest.raises(ValueError, match="--cube-steps requires"):
        cube.prepare(args)


@pytest.mark.parametrize("rank", [0, 7])
def test_cleanup_and_sampler_coverage(tmp_path, monkeypatch, rank):
    worker = Worker()
    worker.rank = rank
    runner = worker.model_runner
    sizes = [3, 1, 1]
    controls = {}

    def attach(stack, model, library):
        assert library == "test.so" and model is runner.model
        model.active = True
        stack.callback(delattr, model, "active")

        def verify(expected):
            assert not hasattr(model, "active") and expected == sizes
            return "a" * 32

        for key in _cube_sites(40, True):
            controls[key] = NS(sizes=sizes, verify_calls=verify)
        return controls

    monkeypatch.setattr(qwen4_steps, "_attach_cube", attach)
    worker.start_qwen4_steps(cube="test.so")
    assert runner.model.active
    if rank == 0:
        step(runner, PROMPT, [3])
        step(runner, [3], [4])
        step(runner, [4], [5])
    f = tmp_path / "run.safetensors"
    actual, report = worker.finish_qwen4_steps(str(f), PROMPT, [3, 4])
    assert actual == rank and report["sites"] == 190 and report["spans"] == sizes
    assert f.exists() == (rank == 0)
    if rank == 0:
        trace = json.loads(f.with_suffix(".json").read_text())
        assert trace["cube_steps"] == report and trace["extra_worker_steps"] == 1
    assert worker._step_cube is None and not hasattr(runner.model, "active")
    assert "sample" not in vars(runner) and "postprocess_sampled" not in vars(runner)
    worker.start_qwen4_steps(cube="test.so")
    worker.destroy_worker_extension()
    assert not hasattr(runner.model, "active") and worker._step_cube is None
    with pytest.raises(ValueError, match="sampler"):
        qwen4_steps._cube_stats(controls, [], 0)
    del controls["0.ba"]
    with pytest.raises(ValueError, match="sites"):
        qwen4_steps._cube_stats(controls, [], 7)


def test_partial_install_is_restored(monkeypatch):
    worker = Worker()
    model = worker.model_runner.model

    def fail(stack, model, library):
        model.flag = True
        stack.callback(delattr, model, "flag")
        raise ValueError("unsupported projection")

    monkeypatch.setattr(qwen4_steps, "_attach_cube", fail)
    with pytest.raises(ValueError, match="unsupported projection"):
        worker.start_qwen4_steps(cube="test.so")
    assert not hasattr(model, "flag") and worker.finish_qwen4_steps() is None
    with pytest.raises(ValueError, match="isolated"):
        worker.start_qwen4_steps(verify_gdn=True, cube="test.so")
