"""Load an editable 910A overlay module without installing vLLM.

By default modules are read directly from the checkout's assembled overlay at
``runtime/ascend910a/overlay/vllm_ascend/``.  Set ``LATEST_ASCEND_ROOT`` to the
root containing an assembled ``vllm_ascend/`` tree to test another placement.
"""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "runtime/ascend910a/overlay"


def load_overlay(relative):
    root = Path(os.environ.get("LATEST_ASCEND_ROOT", _DEFAULT_ROOT)).expanduser()
    path = root / "vllm_ascend" / relative
    if not path.is_file():
        raise FileNotFoundError(
            f"910A overlay module not found: {path}; set LATEST_ASCEND_ROOT to the assembled root"
        )
    # Allow sibling imports without running vllm_ascend plugin initializers.
    # Different test roots must not import each other's overlay modules.
    directory = str(path.parent.resolve())
    package = "_overlay_" + directory.encode().hex()
    if package not in sys.modules:
        parent = ModuleType(package)
        parent.__path__ = [directory]
        sys.modules[package] = parent
    name = f"{package}.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
