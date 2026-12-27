"""Guard the offline PD handoff before importing vLLM."""

import json
import sys
from types import SimpleNamespace as NS

import pytest

from tools import probe


def test_same_full_prompt_but_only_p_uses_shortened_request(tmp_path):
    args = NS(
        pd_role="producer",
        pd_dir=tmp_path,
        real=True,
        init_only=False,
        mtp=False,
        trace=None,
        repeat=1,
        interleave_ids=None,
        prompt_ids=[10, 20, 30],
        max_num_batched_tokens=3,
        max_tokens=8,
        kv_cache_mib=256,
    )
    assert probe.pd_request(args) == ([10, 20], 1)
    args.pd_role = "consumer"
    assert probe.pd_request(args) == ([10, 20, 30], 8)
    probe.check_pd_hit(NS(num_cached_tokens=2), 2)
    for count in [None, 0, 1, 3]:
        with pytest.raises(RuntimeError, match="Expected 2 external tokens"):
            probe.check_pd_hit(NS(num_cached_tokens=count), 2)


@pytest.mark.parametrize(
    "options,reason",
    [
        ("--pd-role producer", "used together"),
        ("--pd-dir private", "used together"),
        ("--pd-role producer --pd-dir x --real --mtp", "one real AR"),
        ("--pd-role producer --pd-dir x --real --init-only", "one real AR"),
        ("--pd-role producer --pd-dir x --real --trace x.safetensors", "one real AR"),
        ("--pd-role consumer --pd-dir x --real --repeat 2", "one real AR"),
        ("--pd-role consumer --pd-dir x", "one real AR"),
        ("--pd-role consumer --pd-dir x --real", "kv-cache-mib"),
        ("--pd-role consumer --pd-dir x --real --kv-cache-mib 256 --prompt-ids 1", "complete prompt"),
        ("--pd-role producer --pd-dir x --real --kv-cache-mib 256 --max-num-batched-tokens 2", "complete prompt"),
    ],
)
def test_bad_handoff_cli_fails_before_loading_runtime(options, reason, tmp_path, monkeypatch, capsys):
    config = {"architectures": ["Qwen4ExpForCausalLM"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setenv("VLLM_ASCEND_910A", "1")
    monkeypatch.setattr(sys, "argv", ["probe", "--model", str(tmp_path), *options.split()])
    with pytest.raises(SystemExit) as err:
        probe.main()
    assert err.value.code == 2 and reason in capsys.readouterr().err
