"""Install the verified native distribution or produce a minimal offline Docker context."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from . import build
else:
    # -I deliberately omits both the working directory and the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build


def copy_bundle(stage, runtime, cfg):
    src = build.ROOT
    for rel in ("VERSION", "PROJECT_RELEASE.env", "LICENSE", "NOTICE", "launcher.sh", "run.sh"):
        shutil.copy(src / rel, stage / rel)
    (stage / "tools").mkdir()
    for name in (
        "launch",
        "probe",
        "fast_worker_910a",
        "ri_decode_910a",
        "ri_pages_910a",
        "ri_gdn_tail_910a",
        "ri_fused_tail_910a",
        "ri_gdn_attention_910a",
        "probe_ri_pages_910a",
        "probe_ri_fused_tail_tp8_910a",
        "ri_segment_910a",
        "ri_pair_cuts_910a",
        "ri_pair_int8_910a",
        "ri_ordered_pair_910a",
        "ri_pair_gdn_910a",
        "ri_pair_hc_910a",
        "ri_native_pair_910a",
        "ri_order_910a",
        "ri_draft_910a",
        "ri_draft_int8_910a",
        "ri_mtp_handoff_910a",
        "ri_bridge_910a",
        "ri_fused_bridge_910a",
        "ri_joined_bridge_910a",
        "ri_attention_bridge_910a",
        "ri_qsa_bridge_910a",
        "ri_warm_910a",
        "ri_prompt_910a",
        "ri_prefill_910a",
        "ri_projection_910a",
        "ri_qsa_910a",
        "probe_ri_qsa_910a",
        "tbe_fa_910a",
        "ri_tbe_fa_910a",
        "ri_experts_910a",
        "probe_ri_experts_910a",
        "probe_live_gdn_910a",
        "probe_fused_hc_910a",
        "probe_fused_moe_910a",
        "probe_fused_gdn_910a",
        "bench_completions_910a",
        "probe_service_910a",
        "check_environment",
        "prepare_qwen4_text_config",
        "qwen4_trace",
        "qwen4_steps",
        "qwen4_gdn_replay",
        "qwen4_drift",
        "qwen4_first_decode",
        "qsa_control_910a",
        "pd_connector_910a",
        "probe_pd_pair_910a",
        "int8_head_910a",
        "ri_int8_910a",
        "ri_int8_prompt_910a",
        "ri_int8_tp4_910a",
        "probe_ri_int8_910a",
        "probe_ri_int8_prompt_910a",
        "probe_ri_joined_tp8_910a",
        "bench_ri_joined_910a",
        "probe_ri_draft_tp8_910a",
        "probe_ri_pair_tp8_910a",
        "probe_int8_head",
        "int8_experts_910a",
        "probe_int8_moe",
        "probe_graph_910a",
        "probe_hc_910a",
        "probe_projection_910a",
        "short_projection_910a",
        "audit_hc_weights_910a",
        "probe_short_projection_910a",
        "probe_gdn_910a",
        "probe_gdn_graph_910a",
        "probe_conv_pages_910a",
        "probe_banked_gdn_910a",
        "compare_qwen4_logits",
        "verify_cube_prefill",
        "verify_cube_steps",
        "verify_step_matrix",
    ):
        shutil.copy(src / "tools" / f"{name}.py", stage / "tools")
    for profile in (src / "profiles").rglob("*.env"):
        rel = profile.relative_to(src)
        if rel.parts[1] == "local":
            continue
        if profile.resolve() != profile.absolute():
            raise ValueError(f"Refusing a symlinked profile: {rel}")
        (stage / rel.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy(profile, stage / rel)
    dest = stage / "build/runtime"
    shutil.copytree(runtime, dest, ignore=shutil.ignore_patterns("__pycache__"))
    for path in stage.rglob("*"):
        if path.is_file():
            path.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)
    build.verify(dest, cfg)
    env = {**os.environ, "PYTHON": sys.executable, "VLLM_910A_RUNTIME": str(dest)}
    env.pop("PROFILE_DIR", None)
    subprocess.run([stage / "launcher.sh", "--validate-profiles"], env=env, check=True)
    subprocess.run([stage / "run.sh", "tools/check_environment.py", "--metadata-only"], env=env, check=True)


def install(runtime, prefix):
    cfg = build.release()
    build.verify(runtime, cfg)
    if prefix.is_symlink() or prefix.exists():
        raise ValueError(f"Refusing to overwrite {prefix}; use a fresh versioned prefix")
    if prefix.resolve().is_relative_to(runtime.resolve()):
        raise ValueError("The installation must be outside the build/runtime source")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=prefix.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        copy_bundle(stage, runtime, cfg)
        stage.rename(prefix)
    print(f"Installed {cfg['FORK_RELEASE']} at {prefix}. Use its launcher.sh with a matching CANN environment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefix", required=True, type=Path, help="New destination; existing directories are refused"
    )
    parser.add_argument("--runtime", type=Path, default=build.ROOT / "build/runtime")
    args = parser.parse_args()
    try:
        install(args.runtime.resolve(), args.prefix.absolute())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Install failed: {exc}\n")
