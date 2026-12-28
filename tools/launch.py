"""Validate a 910A profile or run a trusted local Qwen4Exp checkpoint offline."""

from __future__ import annotations
import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = REPO_ROOT / "profiles"
DEFAULT_PROMPT_IDS = [100, 200, 300]
_KEY_RE = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")
_UINT_RE = re.compile(r"^[0-9]+$")


class LauncherError(Exception):
    """User-facing launcher error."""


_PROFILE_INTS = {
    "MAX_MODEL_LEN": (128, 128),
    "MAX_NUM_SEQS": (1, 1),
    "KV_CACHE_MIB": (1, 1048576),
    "MAX_BATCHED_TOKENS": (1, 4096),
    "MAX_TOKENS": (1, 128),
    "LOGPROBS": (1, 20),
    "SPECULATIVE_TOKENS": (0, 1),
}
_PROFILE_ENUMS = {"SPECULATIVE_METHOD": ("none", "mtp"), "ENABLE_PREFIX_CACHING": ("0", "false")}
_REQUIRED_KEYS = {"TP_SIZE", "KV_CACHE_MIB", "MAX_BATCHED_TOKENS", "MAX_TOKENS", "LOGPROBS"}


def parse_profile(path: Path) -> dict[str, object]:
    """Parse a profile as data using an allow-list; never evaluate shell syntax."""
    values: dict[str, object] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise LauncherError(f"{path}: cannot read profile: {exc}") from exc
    for lineno, raw in enumerate(lines, 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        match = _KEY_RE.fullmatch(raw) if raw == raw.strip() else None
        if match is None:
            raise LauncherError(f"{path}:{lineno}: expected KEY=VALUE without outer whitespace")
        key, value = match.groups()
        if key in values:
            raise LauncherError(f"{path}:{lineno}: duplicate profile key {key}")
        if value == "":
            raise LauncherError(f"{path}:{lineno}: {key} must not be empty")
        if key == "TP_SIZE":
            if value not in ("4", "8"):
                raise LauncherError(f"{path}:{lineno}: TP_SIZE must be 4 or 8")
            values[key] = int(value)
        elif key in _PROFILE_INTS:
            low, high = _PROFILE_INTS[key]
            if not _UINT_RE.fullmatch(value) or not low <= int(value) <= high:
                raise LauncherError(f"{path}:{lineno}: {key} must be in {low}..{high}, got {value!r}")
            values[key] = int(value)
        elif key in _PROFILE_ENUMS:
            if value not in _PROFILE_ENUMS[key]:
                raise LauncherError(f"{path}:{lineno}: unsupported {key} {value!r}")
            values[key] = value
        else:
            raise LauncherError(f"{path}:{lineno}: unsupported profile key {key}")
    missing = sorted(_REQUIRED_KEYS - values.keys())
    if missing:
        raise LauncherError(f"{path}: missing required profile keys: {', '.join(missing)}")
    for key, default in (("MAX_MODEL_LEN", 128), ("MAX_NUM_SEQS", 1)):
        values.setdefault(key, default)
    values["ENABLE_PREFIX_CACHING"] = False
    if ("SPECULATIVE_METHOD" in values) != ("SPECULATIVE_TOKENS" in values):
        raise LauncherError(f"{path}: SPECULATIVE_METHOD and SPECULATIVE_TOKENS must be set together")
    method = values.setdefault("SPECULATIVE_METHOD", "none")
    tokens = values.setdefault("SPECULATIVE_TOKENS", 0)
    if (method, tokens) not in (("none", 0), ("mtp", 1)):
        raise LauncherError(f"{path}: only none/0 or mtp/1 speculative settings are supported")
    if values["TP_SIZE"] == 4 and method != "none":
        raise LauncherError(f"{path}: TP4 profiles currently support AR only")
    if method == "mtp" and min(values["MAX_TOKENS"], values["MAX_BATCHED_TOKENS"]) < 2:
        raise LauncherError(f"{path}: MTP requires at least two output tokens and batch slots")
    return values


def resolve_profile(profile: str, root: Path = PROFILES_DIR) -> tuple[Path, str]:
    candidate = Path(profile)
    if candidate.is_absolute() or ".." in candidate.parts or candidate.suffix != ".env":
        raise LauncherError("--profile must be a relative .env path under profiles/ without '..'")
    try:
        resolved = (root / candidate).resolve(strict=True)
        relative = resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise LauncherError(f"profile not found inside profiles/: {profile}") from exc
    if not resolved.is_file():
        raise LauncherError(f"not a regular profile: {profile}")
    return resolved, relative.as_posix()


def validate_all_profiles(root: Path = PROFILES_DIR) -> tuple[list[str], list[str]]:
    root = root.resolve()
    paths = sorted(root.rglob("*.env")) if root.is_dir() else []
    valid: list[str] = []
    errors: list[str] = []
    for path in paths:
        try:
            relative = path.resolve().relative_to(root)
            parse_profile(path)
        except (OSError, ValueError, LauncherError) as exc:
            errors.append(str(exc))
        else:
            valid.append(relative.as_posix())
    if not paths:
        errors.append(f"no .env profiles found under {root}")
    return valid, errors


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, f"duplicate option: {option_string}")
        setattr(namespace, self.dest, True if values in (None, []) else values)


def _uint(value: str, minimum: int = 0) -> int:
    if not _UINT_RE.fullmatch(value) or int(value) < minimum:
        raise argparse.ArgumentTypeError(f"expected an integer >= {minimum}, got {value!r}")
    return int(value)


def _nonempty(value: str) -> str:
    if not value or not value.strip() or "\x00" in value:
        raise argparse.ArgumentTypeError("must be a non-empty string")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for flag in ("--validate-profiles", "--print-config", "--init-only"):
        parser.add_argument(flag, action=_Once, nargs=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--real", action=_Once, nargs=0)
    mode.add_argument("--dummy", action=_Once, nargs=0)
    parser.add_argument("--profile", type=_nonempty, action=_Once)
    parser.add_argument("--model", type=_nonempty, action=_Once)
    parser.add_argument("--prompt-ids", type=_uint, nargs="+", action=_Once)
    parser.add_argument("--repeat", type=lambda value: _uint(value, 1), action=_Once)
    parser.add_argument("--interleave-ids", type=_uint, nargs="+", action=_Once)
    traces = parser.add_mutually_exclusive_group()
    traces.add_argument("--trace", type=_nonempty, action=_Once)
    traces.add_argument(
        "--trace-steps", type=_nonempty, action=_Once, help="New directory for AR/k=1 target scores and decisions"
    )
    parser.add_argument("--max-tokens", type=lambda value: _uint(value, 1), action=_Once)
    return parser


def compose_config(args: argparse.Namespace) -> dict[str, object]:
    if not args.profile or not args.model:
        raise LauncherError("--profile and --model are required")
    profile_path, profile_rel = resolve_profile(args.profile)
    profile = parse_profile(profile_path)
    max_tokens = args.max_tokens if args.max_tokens is not None else profile["MAX_TOKENS"]
    repeat = args.repeat if args.repeat is not None else 1
    prompt_ids = args.prompt_ids if args.prompt_ids is not None else list(DEFAULT_PROMPT_IDS)
    interleave_ids = args.interleave_ids
    if max(len(prompt_ids), len(interleave_ids or [])) + max_tokens > profile["MAX_MODEL_LEN"]:
        raise LauncherError("prompt plus max_tokens exceeds MAX_MODEL_LEN")
    if interleave_ids is not None and (repeat < 2 or interleave_ids == prompt_ids or args.init_only):
        raise LauncherError("--interleave-ids requires --repeat >= 2, a distinct prompt and no --init-only")
    if args.trace_steps and (args.dummy or args.init_only):
        raise LauncherError("--trace-steps requires --real generation")
    if args.trace is not None:
        if not args.trace.endswith(".safetensors") or args.dummy or args.init_only:
            raise LauncherError("--trace requires --real, no --init-only and a .safetensors path")
        if len(prompt_ids) > profile["MAX_BATCHED_TOKENS"] or profile["SPECULATIVE_METHOD"] == "mtp":
            raise LauncherError("--trace requires one unchunked prompt and is not supported with MTP")
    if profile["SPECULATIVE_METHOD"] == "mtp" and (max_tokens < 2 or profile["MAX_BATCHED_TOKENS"] < 2):
        raise LauncherError("MTP profiles require max tokens and MAX_BATCHED_TOKENS of at least 2")

    model = os.path.abspath(args.model)
    trace = os.path.abspath(args.trace) if args.trace is not None else None
    probe_args = ([] if args.dummy else ["--real"]) + ["--model", model, "--tp-size", str(profile["TP_SIZE"])]
    probe_args += ["--mtp"] if profile["SPECULATIVE_METHOD"] == "mtp" else []
    probe_args += [
        "--logprobs",
        str(profile["LOGPROBS"]),
        "--max-num-batched-tokens",
        str(profile["MAX_BATCHED_TOKENS"]),
        "--max-tokens",
        str(max_tokens),
        "--kv-cache-mib",
        str(profile["KV_CACHE_MIB"]),
    ]
    optional = {
        "--prompt-ids": None if args.prompt_ids is None else list(map(str, prompt_ids)),
        "--repeat": None if args.repeat is None else [str(repeat)],
        "--interleave-ids": None if interleave_ids is None else list(map(str, interleave_ids)),
        "--trace": None if trace is None else [trace],
        "--trace-steps": [os.path.abspath(args.trace_steps)] if args.trace_steps else None,
        "--init-only": [] if args.init_only else None,
    }
    for flag, values in optional.items():
        if values is not None:
            probe_args += [flag, *values]
    return {
        "profile_rel": profile_rel,
        "profile": profile,
        "model": model,
        "max_tokens": max_tokens,
        "repeat": repeat,
        "prompt_ids": prompt_ids,
        "interleave_ids": interleave_ids,
        "trace": trace,
        "init_only": bool(args.init_only),
        "dummy": bool(args.dummy),
        "command": ["./run.sh", "tools/probe.py", *probe_args],
    }


def format_config(config: dict[str, object]) -> str:
    profile = config["profile"]
    fields = [
        ("PROFILE", config["profile_rel"]),
        ("MODEL", config["model"]),
        ("MODE", "dummy" if config["dummy"] else "real"),
    ]
    fields += [
        (key, int(profile[key]) if key == "ENABLE_PREFIX_CACHING" else profile[key])
        for key in (
            "TP_SIZE",
            "MAX_MODEL_LEN",
            "MAX_NUM_SEQS",
            "ENABLE_PREFIX_CACHING",
            "KV_CACHE_MIB",
            "MAX_BATCHED_TOKENS",
        )
    ]
    fields += [
        ("MAX_TOKENS", config["max_tokens"]),
        ("LOGPROBS", profile["LOGPROBS"]),
        ("SPECULATIVE_METHOD", profile["SPECULATIVE_METHOD"]),
        ("SPECULATIVE_TOKENS", profile["SPECULATIVE_TOKENS"]),
        ("PROMPT_IDS", " ".join(map(str, config["prompt_ids"]))),
        ("REPEAT", config["repeat"]),
        ("INIT_ONLY", int(config["init_only"])),
    ]
    if config["interleave_ids"] is not None:
        fields.append(("INTERLEAVE_IDS", " ".join(map(str, config["interleave_ids"]))))
    if config["trace"] is not None:
        fields.append(("TRACE", config["trace"]))
    fields.append(("COMMAND", shlex.join(config["command"])))
    return "\n".join(f"{key}={value}" for key, value in fields)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.validate_profiles:
        if any(value is not None for key, value in vars(args).items() if key != "validate_profiles"):
            parser.error("--validate-profiles cannot be combined with other options")
        valid, errors = validate_all_profiles()
        for item in valid:
            print(f"VALID {item}")
        for error in errors:
            print(f"ERROR {error}", file=sys.stderr)
        return 1 if errors else 0
    try:
        config = compose_config(args)
        if not args.print_config and not (args.real or args.dummy):
            raise LauncherError("specify --real or --dummy to execute")
        if args.print_config:
            print(format_config(config))
            return 0
        if config["profile"]["TP_SIZE"] == 4:
            # Never guess which half of an eight-card host belongs to this engine.
            cards = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
            if len(cards) != 4 or not all(_UINT_RE.fullmatch(c) for c in cards) or len(set(map(int, cards))) != 4:
                raise LauncherError("TP4 requires four distinct device IDs in ASCEND_RT_VISIBLE_DEVICES")
        return subprocess.run(config["command"], cwd=str(REPO_ROOT), check=False).returncode
    except (LauncherError, OSError) as exc:
        print(f"launcher: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
