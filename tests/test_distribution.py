"""Offline release guards. No device or external checkout required."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import build, install


def test_locked_inputs_and_patch_inventory():
    cfg = build.release()
    queue, baseline, new = build.recipe()
    assert cfg["SOC_VERSION"] == "ascend910a"
    assert cfg["VLLM_WHEEL_URL"].endswith(f"vllm-{cfg['VLLM_VERSION']}-cp311-abi3-manylinux_2_28_aarch64.whl")
    assert {p.parent.name for p in queue} == {"vllm", "vllm-ascend"}
    assert any(p.startswith("vllm/") for p in baseline)
    assert "vllm_ascend/patch/worker/patch_910a.py" in new
    assert all(name.endswith("_910a.py") for name in new)


@pytest.mark.parametrize("name", ["../outside", "/not-local", "a/../../outside"])
def test_artifact_paths_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError, match="outside tree"):
        build.child(tmp_path, name)


def test_offline_never_falls_back_to_network_and_hash_check_is_strict(tmp_path, monkeypatch):
    monkeypatch.setattr(build.urllib.request, "urlopen", lambda *_a, **_kw: pytest.fail("Network access"))
    args = (tmp_path, "artifact", "https://example.invalid", hashlib.sha256(b"original").hexdigest(), True)
    with pytest.raises(ValueError, match="Missing offline input"):
        build.artifact(*args)
    path = tmp_path / "artifact"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build.artifact(*args)
    assert path.read_bytes() == b"changed"
    path.write_bytes(b"original")
    assert build.artifact(*args) == path


def test_existing_build_refused_even_if_empty(tmp_path):
    out = tmp_path / "live"
    out.mkdir()
    p = subprocess.run(
        [sys.executable, "-I", build.ROOT / "scripts/build.py", "--output", out, "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode != 0 and "Refusing to overwrite" in p.stderr
    assert not list(out.iterdir())


def test_series_rejects_missing_duplicate_and_unlisted_changes(tmp_path, monkeypatch):
    root = tmp_path / "patches"
    shutil.copytree(build.PATCHES, root)
    monkeypatch.setattr(build, "PATCHES", root)
    path = root / "series"
    lines = path.read_text().splitlines(keepends=True)
    for changed in (lines[1:], lines + lines[:1], ["../outside.patch\n"]):
        path.write_text("".join(changed))
        with pytest.raises(ValueError):
            build.recipe()
    path.write_text("".join(lines))
    (root / "upstream.sha256").write_text("")
    with pytest.raises(ValueError, match="targets differ"):
        build.recipe()


def test_modified_input_never_reaches_patch(tmp_path):
    file = tmp_path / "source.py"
    file.write_text("local edits")
    with pytest.raises(ValueError, match="Incompatible upstream"):
        build.apply(tmp_path, [Path("never.patch")], {file.name: "0" * 64}, [])
    assert file.read_text() == "local edits"


def test_stale_overlay_or_corrupted_bundle_rejected_before_install(tmp_path, monkeypatch):
    root = tmp_path / "src"
    shutil.copytree(build.SOURCE, root)
    monkeypatch.setattr(build, "SOURCE", root)
    runtime = tmp_path / "artifacts"
    runtime.mkdir()
    manifest = {"files": {}, "recipe": build.recipe_hash(), "release": build.release()}
    (runtime / build.MANIFEST).write_text(json.dumps(manifest))
    (runtime / "untracked.py").write_text("pass")
    with pytest.raises(ValueError, match="Runtime files changed"):
        install.install(runtime, tmp_path / "output")
    assert not (tmp_path / "output").exists()
    next(root.rglob("*.py")).write_text("pass\n")
    with pytest.raises(ValueError, match="overlay changed"):
        build.verify(runtime, manifest["release"])


def test_unpinned_container_base_rejected_before_install(tmp_path, monkeypatch):
    monkeypatch.setenv("BASE_IMAGE", "vendor/ascend:latest")
    p = subprocess.run(
        [build.ROOT / "docker/ascend910a/build-image.sh"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 2 and "@sha256" in p.stderr


def test_package_discovery_cannot_fall_back_to_system_packages(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_910A_RUNTIME", str(tmp_path))
    p = subprocess.run(
        [build.ROOT / "run.sh", "tools/check_environment.py", "--metadata-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode and "No assembled runtime" in p.stderr


def test_launch_refuses_stale_release_before_running_user_code(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON", sys.executable)
    monkeypatch.setenv("VLLM_910A_RUNTIME", str(tmp_path))
    manifest = tmp_path / build.MANIFEST
    cfg = build.release()
    run = [build.ROOT / "run.sh", "-c", "print('entered probe')"]
    for key in ("VLLM_VERSION", "VLLM_ASCEND_COMMIT", "VLLM_WHEEL_SHA256"):
        manifest.write_text(json.dumps({"release": {**cfg, key: "stale"}}))
        result = subprocess.run(run, capture_output=True, text=True)
        assert result.returncode and "release mismatch" in result.stderr and not result.stdout
    manifest.write_text(json.dumps({"release": cfg}))
    result = subprocess.run(run, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "entered probe"


@pytest.mark.parametrize(
    "args", [["--bad"], ["--assembled", ""], ["--assembled", "--bad"], ["--assembled", "x", "y"]]
)
def test_release_check_rejects_unknown_selection(args, monkeypatch):
    monkeypatch.setenv("PYTHON", "/bin/false")
    result = subprocess.run([build.ROOT / "scripts/check-release.sh", *args], capture_output=True, text=True)
    assert result.returncode == 2 and "Usage:" in result.stderr


@pytest.mark.parametrize("candidate", [None, "build/runtime", "build/second runtime"])
def test_release_check_keeps_explicit_runtime_consistent(tmp_path, monkeypatch, candidate):
    # Never call pytest recursively, even if the release check unexpectedly falls through.
    root = tmp_path / "source"
    script = root / "scripts/check-release.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(build.ROOT / "scripts/check-release.sh", script)
    for rel in (
        "build.sh",
        "run.sh",
        "install.sh",
        "launcher.sh",
        "update.sh",
        "docker/ascend910a/build-image.sh",
        "python",
    ):
        exe = root / rel
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text('#!/bin/bash\necho "${0##*/}|$*|${VLLM_910A_RUNTIME:-}|${LATEST_ASCEND_ROOT:-}"\n')
        exe.chmod(0o755)
    monkeypatch.setenv("PYTHON", str(root / "python"))
    monkeypatch.setenv("VLLM_910A_RUNTIME", "ignore")
    monkeypatch.setenv("LATEST_ASCEND_ROOT", "ignore")
    args = []
    if candidate:
        (root / candidate).mkdir(parents=True)
        args = ["--assembled"] if candidate == "build/runtime" else ["--assembled", candidate]
    result = subprocess.run([script, *args], cwd=tmp_path, capture_output=True, text=True, check=True)
    lines = result.stdout.splitlines()
    assert "ignore" not in result.stdout and "python|-m pytest -q tests||" in lines
    if candidate:
        runtime = root / candidate
        assert f"build.sh|--verify --output {runtime}||" in lines
        assert f"run.sh|tools/check_environment.py --metadata-only|{runtime}|" in lines
        assert f"python|-m pytest -q tests/cpu||{runtime}" in lines
    else:
        assert "--verify" not in result.stdout and "tests/cpu" not in result.stdout
