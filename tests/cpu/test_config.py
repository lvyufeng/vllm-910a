"""The vllm-910a config helper only emits the upstream Qwen4Exp layout."""

import json
import subprocess
import sys
from pathlib import Path


def test_upstream_config_is_default_and_legacy_is_rejected(tmp_path):
    script = Path(__file__).resolve().parents[2] / "tools/prepare_qwen4_text_config.py"
    src = tmp_path / "model"
    src.mkdir()
    rope = {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_theta": 1e7}
    outer = {"text_config": {"rope_parameters": rope, "mtp_num_hidden_layers": 1}}
    (src / "config.json").write_text(json.dumps(outer))
    (src / "weights.safetensors").touch()
    cmd = [sys.executable, str(script), "--src", str(src)]

    # No --upstream is needed: the only supported target is Qwen4ExpForCausalLM.
    subprocess.run(cmd, check=True)
    current_path = tmp_path / "model-vllm36" / "config.json"
    assert not (tmp_path / "model-vllm35").exists()
    assert not (tmp_path / "model-text").exists()
    current = json.loads(current_path.read_text())
    assert current["architectures"] == ["Qwen4ExpForCausalLM"]
    assert current["rope_parameters"] == rope and current["mtp_num_hidden_layers"] == 1
    assert current["torch_dtype"] == "float16" and current["model_type"] == "qwen4_exp_text"
    assert (current_path.parent / "weights.safetensors").samefile(src / "weights.safetensors")

    # --upstream stays accepted for compatibility.
    explicit = tmp_path / "explicit"
    subprocess.run([*cmd, "--upstream", "--dst", str(explicit)], check=True)
    assert json.loads((explicit / "config.json").read_text()) == current

    # A legacy model directory must not be rewritten by either spelling.
    legacy = tmp_path / "legacy-text"
    legacy.mkdir()
    legacy_config = legacy / "config.json"
    legacy_bytes = json.dumps(
        {"architectures": ["Qwen4AscendForCausalLM"], "rope_parameters": {"rope_theta": 1e7}}
    ).encode()
    legacy_config.write_bytes(legacy_bytes)
    for command in ([*cmd, "--dst", str(legacy)], [*cmd, "--upstream", "--dst", str(legacy)]):
        assert subprocess.run(command, check=False).returncode != 0
        assert legacy_config.read_bytes() == legacy_bytes

    # Symlinked configs are replaced, never followed into another stack.
    legacy_link = current_path
    before = legacy_config.read_bytes()
    legacy_link.unlink()
    legacy_link.symlink_to(legacy_config)
    subprocess.run([*cmd, "--upstream"], check=True)
    assert not legacy_link.is_symlink()
    assert legacy_config.read_bytes() == before
    assert json.loads(legacy_link.read_text())["architectures"] == ["Qwen4ExpForCausalLM"]

    assert subprocess.run([*cmd, "--dst", str(src)], check=False).returncode != 0
    assert json.loads((src / "config.json").read_text()) == outer
    alias = tmp_path / "alias"
    alias.symlink_to(legacy, target_is_directory=True)
    for target in (legacy, alias):
        assert subprocess.run([*cmd, "--upstream", "--dst", str(target)], check=False).returncode != 0
        assert legacy_config.read_bytes() == before
    local = tmp_path / "local"
    local.mkdir()
    (local / "weights.safetensors").write_bytes(b"keep")
    assert subprocess.run([*cmd, "--dst", str(local)], check=False).returncode != 0
    assert not (local / "config.json").exists()
    assert (local / "weights.safetensors").read_bytes() == b"keep"
