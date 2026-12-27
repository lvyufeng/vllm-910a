"""Assemble an isolated 910A import root. No pip, torch, device or sudo required."""

import argparse
import ast
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime/ascend910a"
MANIFEST = "runtime-910a.json"


def release():
    settings = {}
    for line in (ROOT / "PROJECT_RELEASE.env").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key in settings or not re.fullmatch(r"[A-Z0-9_]+", key) or not value:
            raise ValueError(f"Invalid release setting: {key!r}")
        settings[key] = value
    if settings["FORK_RELEASE"] != (ROOT / "VERSION").read_text().strip():
        raise ValueError("VERSION disagrees with PROJECT_RELEASE.env")
    if not re.fullmatch(r"[a-f0-9]{40}", settings["VLLM_ASCEND_COMMIT"]):
        raise ValueError("Expected a full Ascend source commit")
    for key in ("VLLM_WHEEL_SHA256", "VLLM_ASCEND_SHA256"):
        if not re.fullmatch(r"[a-f0-9]{64}", settings[key]):
            raise ValueError(f"Expected a SHA-256 digest in {key}")
    if not settings["VLLM_WHEEL_URL"].startswith("https://files.pythonhosted.org/"):
        raise ValueError("Use an official PyPI wheel URL")
    return settings


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def artifact(cache, filename, url, expected, offline):
    path = cache / filename
    if not path.exists():
        if offline:
            raise ValueError(f"Missing offline input: {path}")
        print(f"Fetching {filename}", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            partial = Path(tmp) / filename
            with urllib.request.urlopen(url, timeout=90) as response, partial.open("xb") as dst:
                shutil.copyfileobj(response, dst)
            if digest(partial) != expected:
                raise ValueError(f"Download SHA-256 mismatch: {filename}")
            partial.replace(path)
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Cached SHA-256 mismatch: {path}; supply a clean cache")
    return path


def inputs(cfg, cache, offline):
    cache.mkdir(parents=True, exist_ok=True)
    url = cfg["VLLM_WHEEL_URL"]
    wheel = artifact(cache, url.rsplit("/", 1)[-1], url, cfg["VLLM_WHEEL_SHA256"], offline)
    commit = cfg["VLLM_ASCEND_COMMIT"]
    plugin = artifact(
        cache,
        f"vllm-ascend-{commit}.tar.gz",
        f"https://codeload.github.com/vllm-project/vllm-ascend/tar.gz/{commit}",
        cfg["VLLM_ASCEND_SHA256"],
        offline,
    )
    return wheel, plugin


def child(root, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path outside tree: {name}")
    return path


def unpack(wheel, plugin, stage, cfg):
    # The pinned wheel has no .data relocations. Preserve executable bits
    # for vllm-rs and the NUMA wrapper, without installing console scripts.
    with zipfile.ZipFile(wheel) as z:
        for m in z.infolist():
            if m.is_dir():
                continue
            if not m.filename.startswith(("vllm/", f"vllm-{cfg['VLLM_VERSION']}.dist-info/")):
                raise ValueError(f"Unsupported wheel layout: {m.filename}")
            out = child(stage, m.filename)
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if (m.external_attr >> 16) & 0o111:
                out.chmod(0o755)
    # Extract only the importable plugin and its license. Never execute
    # setup.py or resolve its upstream A2/Triton build dependencies.
    with tarfile.open(plugin) as tar:
        if tar.pax_headers.get("comment") != cfg["VLLM_ASCEND_COMMIT"]:
            raise ValueError("Ascend archive commit mismatch")
        for m in tar:
            rel = m.name.partition("/")[2]
            if m.isdir() or not rel.startswith("vllm_ascend/"):
                continue
            if not m.isfile():
                raise ValueError(f"Unexpected archive member: {m.name}")
            out = child(stage, rel)
            out.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        prefix = f"vllm-ascend-{cfg['VLLM_ASCEND_COMMIT']}/"
        setup = tar.extractfile(prefix + "setup.py").read()
        license_text = tar.extractfile(prefix + "LICENSE").read()
    return setup, license_text


def recipe():
    """The series is explicit: a forgotten or duplicated patch is a build error."""
    patches = RUNTIME / "patches"
    queue = [child(patches, name) for name in (RUNTIME / "series").read_text().splitlines()]
    if not queue or len(set(queue)) != len(queue) or set(queue) != set(patches.rglob("*.patch")):
        raise ValueError("series must list every patch exactly once")
    baseline = {}
    for row in (RUNTIME / "upstream.sha256").read_text().splitlines():
        checksum, name = row.split()
        if name in baseline or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError(f"Invalid upstream checksum entry: {name}")
        baseline[name] = checksum
    targets = set()
    for patch in queue:
        data = patch.read_text()
        removed = re.findall(r"^--- a/(.+)$", data, re.MULTILINE)
        added = re.findall(r"^\+\+\+ b/(.+)$", data, re.MULTILINE)
        if not added or removed != added or len(added) != data.count("diff --git "):
            raise ValueError(f"Only edits of existing upstream files belong in {patch.name}")
        if any(not re.fullmatch(r"vllm(?:_ascend)?/(?:\w+/)*\w+\.py", p) for p in added):
            raise ValueError(f"Unexpected target in {patch.name}")
        targets.update(added)
    if targets != baseline.keys():
        raise ValueError(f"Patch targets differ from upstream.sha256: {sorted(targets ^ baseline.keys())}")
    overlay = RUNTIME / "overlay"
    new = sorted(p.relative_to(overlay).as_posix() for p in overlay.rglob("*.py"))
    if not new or targets.intersection(new):
        raise ValueError("Overlay must add new modules, not replace patched sources")
    return queue, baseline, new


def recipe_hash():
    queue, _, new = recipe()
    files = [RUNTIME / "series", RUNTIME / "upstream.sha256", *queue, *(RUNTIME / "overlay" / p for p in new)]
    h = hashlib.sha256()
    for path in files:
        h.update(f"{path.relative_to(RUNTIME)}:{digest(path)}\n".encode())
    return h.hexdigest()


def apply(stage, queue, baseline, new):
    for rel, expected in baseline.items():
        if digest(child(stage, rel)) != expected:
            raise ValueError(f"Incompatible upstream source: {rel}")
    for patch in queue:
        result = subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
            check=False,
            cwd=stage,
            env={**os.environ, "LC_ALL": "C"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode or "offset" in result.stdout:
            raise ValueError(f"Cannot apply {patch.name} exactly:\n{result.stdout}")
    for rel in new:
        dst = child(stage, rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with child(RUNTIME / "overlay", rel).open("rb") as src, dst.open("xb") as target:
            shutil.copyfileobj(src, target)
    for rel in [*baseline, *new]:
        ast.parse((stage / rel).read_bytes(), filename=rel)


def plugin_metadata(stage, cfg, setup, license_text):
    """Mirror the plugin's pure-Python build_info and discovery entry points."""
    hardware = runpy.run_path(str(stage / "vllm_ascend/device/hardware.py"))
    device = hardware["device_type_from_soc_version"](cfg["SOC_VERSION"])
    if device.name != "_910A" or hardware["device_type_from_runtime_soc"](102) != device:
        raise ValueError("Plugin does not map build and runtime to 910A")
    with (stage / "vllm_ascend/_build_info.py").open("x") as f:
        f.write(f"# Auto-generated file\n__device_type__ = '{device.name}'\n")
    # Extract the static declaration from the locked upstream setup() call.
    calls = [
        node
        for node in ast.walk(ast.parse(setup))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup"
    ]
    (call,) = calls
    groups = ast.literal_eval(next(arg.value for arg in call.keywords if arg.arg == "entry_points"))
    if groups["vllm.platform_plugins"] != ["ascend = vllm_ascend:register"]:
        raise ValueError("Unexpected platform plugin entry point")
    version = "0.0.0+g" + cfg["VLLM_ASCEND_COMMIT"][:12]
    info = stage / f"vllm_ascend-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: vllm-ascend\nVersion: {version}\n")
    (info / "LICENSE").write_bytes(license_text)
    with (info / "entry_points.txt").open("w") as f:
        for group, lines in groups.items():
            print(f"[{group}]", *lines, "", sep="\n", file=f)
    # This is a private import root, not a pip installation. Do not keep
    # the original wheel's now-stale hashes or permit pip uninstall here.
    original_record = stage / f"vllm-{cfg['VLLM_VERSION']}.dist-info/RECORD"
    original_record.unlink()


def inventory(stage):
    return {
        p.relative_to(stage).as_posix(): digest(p)
        for p in sorted(stage.rglob("*"))
        if p.is_file() and p.name != MANIFEST and "__pycache__" not in p.parts
    }


def verify(stage, cfg):
    manifest = json.loads((stage / MANIFEST).read_text())
    if manifest["release"] != cfg:
        raise ValueError("The assembled runtime was built for a different release")
    if manifest.get("recipe") != recipe_hash():
        raise ValueError("Patches or overlay changed since this build; rebuild into a new directory")
    actual = inventory(stage)
    expected = manifest["files"]
    changed = [n for n in actual.keys() | expected.keys() if actual.get(n) != expected.get(n)]
    if changed:
        raise ValueError(f"Runtime files changed: {sorted(changed)[:5]}")
    installed = {d.name: d for d in distributions(path=[str(stage)])}
    if installed["vllm"].version != cfg["VLLM_VERSION"] or not any(
        ep.name == "ascend" and ep.group == "vllm.platform_plugins" for ep in installed["vllm-ascend"].entry_points
    ):
        raise ValueError("Missing or incorrect distribution metadata")
    print(f"Verified {len(actual)} runtime files, vLLM {cfg['VLLM_VERSION']}, Ascend {cfg['VLLM_ASCEND_COMMIT']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/upstream")
    parser.add_argument("--output", type=Path, default=ROOT / "build/runtime")
    parser.add_argument("--offline", action="store_true", help="Never download inputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fetch-only", action="store_true")
    modes.add_argument("--check", action="store_true", help="Validate recipe without downloads")
    modes.add_argument("--verify", action="store_true", help="Check an existing runtime, without imports")
    args = parser.parse_args()
    cfg = release()
    queue, baseline, new = recipe()
    print(f"{cfg['FORK_RELEASE']}: {len(queue)} patches / {len(baseline)} originals / {len(new)} new modules")
    if args.check:
        return
    out = args.output.absolute()
    if args.verify:
        verify(out, cfg)
        return
    if not args.fetch_only and (out.is_symlink() or out.exists()):
        parser.error(f"Refusing to overwrite {out}; use --verify or choose a fresh --output")
    wheel, plugin = inputs(cfg, args.cache, args.offline)
    if args.fetch_only:
        print(f"Verified {wheel} and {plugin}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "runtime"
        stage.mkdir()
        setup, license_text = unpack(wheel, plugin, stage, cfg)
        apply(stage, queue, baseline, new)
        plugin_metadata(stage, cfg, setup, license_text)
        manifest = {"release": cfg, "recipe": recipe_hash(), "files": inventory(stage)}
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        verify(stage, cfg)
        stage.rename(out)
    print(f"Assembled {out}. Device validation is a separate step.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, tarfile.TarError, zipfile.BadZipFile) as exc:
        sys.exit(f"Build failed: {exc}")
