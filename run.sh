#!/usr/bin/env bash
# Run against private packages only, leaving the selected Python environment intact.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python=${PYTHON:-python3}
runtime=${VLLM_910A_RUNTIME:-"$root/build/runtime"}
if [[ $# -lt 1 ]]; then
    echo 'Usage: ./run.sh {tools/check_environment.py|tools/probe.py|-m module|...} [args...]' >&2
    exit 2
fi
if [[ ! -f "$runtime/runtime-910a.json" ]]; then
    echo "No assembled runtime at $runtime. Run ./build.sh first." >&2
    exit 1
fi
runtime=$(cd -- "$runtime" && pwd -P)
export VLLM_910A_RUNTIME="$runtime" VLLM_ASCEND_910A=1 SOC_VERSION=ascend910a
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
# Keep the interpreter's own libraries before supplemental, independently
# verified dependencies. Never inherit a stub or previous vLLM via PYTHONPATH.
# A source update must not silently run new probes against a previous build.
# Installed prefixes carry the same input lock, even without the build scripts.
site=$("$python" -I - "$root/PROJECT_RELEASE.env" "$runtime/runtime-910a.json" <<'PY'
import json
import sys
import sysconfig
from pathlib import Path

lock, manifest = map(Path, sys.argv[1:])
settings = dict(line.split("=", 1) for line in lock.read_text().splitlines() if line and not line.startswith("#"))
if json.loads(manifest.read_text()).get("release") != settings:
    sys.exit("Runtime release mismatch. Select a matching prefix or rebuild in a new directory.")
print(sysconfig.get_path("purelib"))
PY
)
paths=("$runtime" "$root/tools" "$site")
if [[ -n "${VLLM_910A_DEPS:-}" ]]; then
    deps=$(cd -- "$VLLM_910A_DEPS" && pwd -P)
    paths+=("$deps")
fi
if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    paths+=("$ASCEND_HOME_PATH/python/site-packages" "$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe")
fi
PYTHONPATH=$(IFS=:; printf '%s' "${paths[*]}")
export PYTHONPATH
case "$1" in
    tools/check_environment.py|tools/probe.py) set -- "$root/$1" "${@:2}" ;;
esac
exec "$python" -sP "$@"
