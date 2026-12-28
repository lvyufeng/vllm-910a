#!/usr/bin/env bash
# CPU and metadata only. --assembled [path] also checks a completed native build.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
if [[ $# -gt 2 || ( $# -gt 0 && $1 != --assembled ) || ( $# -eq 2 && ( -z $2 || $2 == -* ) ) ]]; then
    echo 'Usage: scripts/check-release.sh [--assembled [runtime-directory]]' >&2
    exit 2
fi
export OMP_NUM_THREADS=1 PYTHON=${PYTHON:-python3}
unset LATEST_ASCEND_ROOT VLLM_910A_RUNTIME VLLM_910A_DEPS
if [[ $# -gt 0 ]]; then
    runtime=$(cd -- "${2:-build/runtime}" && pwd -P)
    ./build.sh --verify --output "$runtime"
    VLLM_910A_RUNTIME="$runtime" ./run.sh tools/check_environment.py --metadata-only
fi
for f in build.sh run.sh install.sh launcher.sh update.sh docker/ascend910a/build-image.sh scripts/check-release.sh; do
    bash -n "$f"
done
./build.sh --check
./launcher.sh --validate-profiles
"$PYTHON" -m pytest -q tests
if [[ $# -gt 0 ]]; then
    LATEST_ASCEND_ROOT="$runtime" "$PYTHON" -m pytest -q tests/cpu
fi
