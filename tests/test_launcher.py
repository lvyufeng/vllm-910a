import importlib.util
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "launcher.sh"
AR4 = "experimental/4x910a/qwen4-35b-a3b/fp16/ar.env"
AR = "experimental/8x910a/qwen4-35b-a3b/fp16/ar.env"
MTP = "experimental/8x910a/qwen4-35b-a3b/fp16/mtp1.env"


def load_launch():
    spec = importlib.util.spec_from_file_location("launch_under_test", ROOT / "tools/launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch = load_launch()


def run_launcher(*args):
    return subprocess.run([str(LAUNCHER), *args], cwd=ROOT, capture_output=True, text=True)


def config_fields(result):
    assert result.returncode == 0, result.stderr
    fields = {}
    for line in result.stdout.splitlines():
        key, value = line.split("=", 1)
        fields[key] = value
    return fields


def command_args(fields):
    return shlex.split(fields["COMMAND"])


def test_validate_profiles_and_exclusivity():
    result = run_launcher("--validate-profiles")
    assert result.returncode == 0, result.stderr
    assert f"VALID {AR4}" in result.stdout
    assert f"VALID {AR}" in result.stdout
    assert f"VALID {MTP}" in result.stdout
    assert run_launcher("--validate-profiles", "--print-config").returncode != 0


def test_print_config_real_ar_and_dummy_mtp():
    ar = config_fields(run_launcher("--print-config", "--profile", AR, "--model", "/tmp/qwen4", "--real"))
    assert ar["MODE"] == "real"
    assert ar["TP_SIZE"] == "8" and ar["MAX_MODEL_LEN"] == "128" and ar["MAX_NUM_SEQS"] == "1"
    assert ar["KV_CACHE_MIB"] == "256" and ar["MAX_BATCHED_TOKENS"] == "8"
    assert ar["MAX_TOKENS"] == "8" and ar["LOGPROBS"] == "5"
    assert command_args(ar) == [
        "./run.sh",
        "tools/probe.py",
        "--real",
        "--model",
        "/tmp/qwen4",
        "--tp-size",
        "8",
        "--logprobs",
        "5",
        "--max-num-batched-tokens",
        "8",
        "--max-tokens",
        "8",
        "--kv-cache-mib",
        "256",
    ]
    mtp = config_fields(
        run_launcher(
            "--print-config",
            "--profile",
            MTP,
            "--model",
            "/tmp/qwen4",
            "--dummy",
            "--prompt-ids",
            "1",
            "2",
            "--repeat",
            "2",
            "--interleave-ids",
            "3",
            "4",
            "--max-tokens",
            "4",
        )
    )
    assert mtp["MODE"] == "dummy" and mtp["MAX_TOKENS"] == "4"
    args = command_args(mtp)
    assert "--real" not in args and "--mtp" in args
    assert args[args.index("--prompt-ids") :][:3] == ["--prompt-ids", "1", "2"]
    assert args[args.index("--repeat") :][:2] == ["--repeat", "2"]
    assert args[args.index("--interleave-ids") :][:3] == ["--interleave-ids", "3", "4"]
    trace = config_fields(
        run_launcher(
            "--print-config",
            "--profile",
            AR,
            "--model",
            "/tmp/qwen4",
            "--real",
            "--trace",
            "/tmp/new-trace.safetensors",
            "--prompt-ids",
            "7",
        )
    )
    assert "--trace" in command_args(trace)
    assert config_fields(run_launcher("--print-config", "--profile", AR, "--model", "/tmp/qwen4"))["MODE"] == "real"


def test_tp4_preview_and_device_isolation(monkeypatch):
    args = ["--profile", AR4, "--model", "/tmp/qwen4", "--real"]
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    preview = config_fields(run_launcher("--print-config", *args))
    assert preview["TP_SIZE"] == "4" and "--mtp" not in command_args(preview)
    command = command_args(preview)
    assert command[command.index("--tp-size") + 1] == "4"
    launched = []

    def fake_run(command, **kwargs):
        launched.append((os.environ["ASCEND_RT_VISIBLE_DEVICES"], command))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    assert launch.main(args) == 2
    for devices in ("0,1,2", "0,1,2,02", "0,1,2,x", "0,1,2,3,4,5,6,7"):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", devices)
        assert launch.main(args) == 2
    assert not launched
    for devices in ("0,1,2,3", "4,5,6,7"):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", devices)
        assert launch.main(args) == 0
        assert launched[-1] == (devices, command)


def test_execution_requires_explicit_real_or_dummy(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    assert launch.main(["--profile", AR, "--model", "/tmp/qwen4", "--real"]) == 0
    assert calls[-1][0][:3] == ["./run.sh", "tools/probe.py", "--real"]
    assert calls[-1][1]["cwd"] == str(ROOT)
    assert launch.main(["--profile", MTP, "--model", "/tmp/qwen4", "--dummy"]) == 0
    assert "--real" not in calls[-1][0] and "--mtp" in calls[-1][0]
    count = len(calls)
    assert launch.main(["--profile", AR, "--model", "/tmp/qwen4"]) == 2
    assert len(calls) == count


@pytest.mark.parametrize(
    "args",
    [
        ["--profile", AR, "--model", "/tmp/qwen4", "--bogus"],
        ["--profile", AR, "--profile", AR, "--model", "/tmp/qwen4", "--dummy"],
        ["--profile", AR, "--model", "", "--dummy"],
        ["--profile", AR, "--model", "/tmp/qwen4", "--dummy", "--max-tokens", "x"],
        ["--profile", "/etc/passwd", "--model", "/tmp/qwen4", "--dummy"],
        ["--profile", "../launcher.sh", "--model", "/tmp/qwen4", "--dummy"],
        ["--profile", "missing.env", "--model", "/tmp/qwen4", "--dummy"],
        ["--profile", AR, "--model", "/tmp/qwen4", "--dummy", "--real"],
        ["--profile", AR, "--model", "/tmp/qwen4", "--dummy", "--interleave-ids", "1", "2"],
        [
            "--profile",
            AR,
            "--model",
            "/tmp/qwen4",
            "--real",
            "--repeat",
            "2",
            "--interleave-ids",
            "100",
            "200",
            "300",
        ],
        ["--profile", AR, "--model", "/tmp/qwen4", "--dummy", "--trace", "/tmp/out.safetensors"],
        ["--profile", MTP, "--model", "/tmp/qwen4", "--real", "--trace", "/tmp/out.safetensors"],
        ["--profile", AR, "--model", "/tmp/qwen4", "--real", "--init-only", "--trace", "/tmp/out.safetensors"],
        ["--profile", AR, "--model", "/tmp/qwen4", "--real", "--max-tokens", "126"],
    ],
)
def test_cli_rejects_invalid_arguments(args):
    assert run_launcher("--print-config", *args).returncode != 0


BASE_PROFILE = """\
TP_SIZE=8
KV_CACHE_MIB=256
MAX_BATCHED_TOKENS=8
MAX_TOKENS=8
LOGPROBS=5
"""


@pytest.mark.parametrize(
    "content",
    [
        BASE_PROFILE + "MODEL_PATH=/tmp/model\n",
        BASE_PROFILE + "DEVICE=910A\n",
        BASE_PROFILE.replace("TP_SIZE=8", "TP_SIZE=6"),
        BASE_PROFILE.replace("TP_SIZE=8", "TP_SIZE=4") + "SPECULATIVE_METHOD=mtp\nSPECULATIVE_TOKENS=1\n",
        BASE_PROFILE + "SHELL=/bin/sh\n",
        BASE_PROFILE + "TP_SIZE=\n",
        BASE_PROFILE + "TP_SIZE=8\n",
        BASE_PROFILE + "KV_CACHE_MIB=abc\n",
        BASE_PROFILE + "MAX_MODEL_LEN=256\n",
        BASE_PROFILE + "ENABLE_PREFIX_CACHING=1\n",
        BASE_PROFILE + "SPECULATIVE_METHOD=mtp\n",
        BASE_PROFILE + "SPECULATIVE_METHOD=mtp\nSPECULATIVE_TOKENS=2\n",
        BASE_PROFILE.replace("MAX_BATCHED_TOKENS=8", "MAX_BATCHED_TOKENS=1")
        + "SPECULATIVE_METHOD=mtp\nSPECULATIVE_TOKENS=1\n",
        BASE_PROFILE.replace("LOGPROBS=5\n", ""),
        BASE_PROFILE + "TP_SIZE = 8\n",
        BASE_PROFILE + "MAX_TOKENS=$(touch /tmp/x)\n",
    ],
)
def test_profile_rejects_invalid_content(tmp_path, content):
    path = tmp_path / "bad.env"
    path.write_text(content)
    with pytest.raises(launch.LauncherError):
        launch.parse_profile(path)


def test_profile_defaults_for_omitted_hardcoded_fields(tmp_path):
    path = tmp_path / "minimal.env"
    path.write_text(BASE_PROFILE)
    profile = launch.parse_profile(path)
    assert profile["MAX_MODEL_LEN"] == 128
    assert profile["MAX_NUM_SEQS"] == 1
    assert profile["ENABLE_PREFIX_CACHING"] is False
    assert profile["SPECULATIVE_METHOD"] == "none" and profile["SPECULATIVE_TOKENS"] == 0


def test_print_config_does_not_import_torch(tmp_path):
    (tmp_path / "torch.py").write_text("raise RuntimeError('torch imported')\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [str(LAUNCHER), "--print-config", "--profile", AR, "--model", "/tmp/qwen4", "--real"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("profile", [AR, MTP])
def test_step_trace_is_exclusive_and_explicit(profile, tmp_path):
    dest = tmp_path / "new trace"
    common = ["--print-config", "--profile", profile, "--model", "/tmp/qwen4", "--trace-steps", str(dest)]
    args = command_args(config_fields(run_launcher(*common, "--real")))
    assert args[args.index("--trace-steps") + 1] == str(dest) and not dest.exists()
    for extra in (["--dummy"], ["--real", "--init-only"], ["--real", "--trace", "other.safetensors"]):
        assert run_launcher(*common, *extra).returncode != 0
