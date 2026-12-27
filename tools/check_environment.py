"""Validate package discovery without imports, or check the real 910A runtime."""

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path


def check(*, metadata_only=False, device=False):
    if not os.environ.get("VLLM_910A_RUNTIME") or os.getenv("VLLM_ASCEND_910A") != "1":
        raise RuntimeError("Use ./run.sh tools/check_environment.py with an assembled 910A runtime")
    root = Path(os.environ["VLLM_910A_RUNTIME"]).resolve()
    cfg = json.loads((root / "runtime-910a.json").read_text())["release"]
    versions = {"vllm": cfg["VLLM_VERSION"], "vllm_ascend": "0.0.0+g" + cfg["VLLM_ASCEND_COMMIT"][:12]}
    for name, version in versions.items():
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin or Path(spec.origin).resolve() != root / name / "__init__.py":
            raise RuntimeError(f"{name} is not loaded from {root}")
        dist = metadata.distribution(name)
        if dist.version != version or Path(dist.locate_file("")).resolve() != root:
            raise RuntimeError(f"Wrong {name} distribution: {dist.version} at {dist.locate_file('')}")
    plugins = list(metadata.entry_points(group="vllm.platform_plugins", name="ascend"))
    if len(plugins) != 1 or plugins[0].value != "vllm_ascend:register":
        raise RuntimeError(f"Unexpected Ascend plugin discovery: {plugins}")
    print(f"RUNTIME_OK release={cfg['FORK_RELEASE']} packages={versions} path={root}", flush=True)
    if metadata_only:
        return
    if platform.machine() not in {"arm64", "aarch64"} or sys.platform != "linux":
        raise RuntimeError("Device runtime requires a Linux aarch64 host")
    if f"{sys.version_info.major}.{sys.version_info.minor}" != cfg["PYTHON_VERSION"]:
        raise RuntimeError(f"Use Python {cfg['PYTHON_VERSION']}")
    for package, expected in (("torch", cfg["TORCH_VERSION"]), ("torch-npu", cfg["TORCH_NPU_VERSION"])):
        got = metadata.version(package)
        if got != expected:
            raise RuntimeError(f"Expected {package} {expected}, found {got}")
    if not os.getenv("ASCEND_HOME_PATH"):
        raise RuntimeError(f"Source the CANN {cfg['CANN_VERSION']} environment first")
    import vllm
    from vllm_ascend.device.device_config import check_ascend_device_type, get_ascend_device_type

    if get_ascend_device_type().name != "_910A" or vllm.__version__.split("+")[0] != cfg["VLLM_VERSION"]:
        raise RuntimeError("Unexpected vLLM or hardware profile")
    if plugins[0].load()() != "vllm_ascend.platform.NPUPlatform":
        raise RuntimeError("Ascend platform is not registered")
    print(f"IMPORT_OK profile=_910A CANN={os.environ['ASCEND_HOME_PATH']}", flush=True)
    if device:
        import torch_npu

        check_ascend_device_type()
        print(f"DEVICE_OK soc={torch_npu.npu.get_soc_version()} count={torch_npu.npu.device_count()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--metadata-only", action="store_true", help="Do not import torch or native modules")
    modes.add_argument("--device", action="store_true", help="Also query the NPU (requires an allocated device)")
    check(**vars(parser.parse_args()))
