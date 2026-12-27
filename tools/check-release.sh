#!/usr/bin/env bash
# CPU and metadata only. --assembled additionally checks a completed native build.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$root"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --assembled ) ]]; then
    echo 'Usage: tools/check-release.sh [--assembled]' >&2
    exit 2
fi
export OMP_NUM_THREADS=1 PYTHON=${PYTHON:-python3}
unset LATEST_ASCEND_ROOT VLLM_910A_RUNTIME VLLM_910A_DEPS
for f in build.sh run.sh install.sh launcher.sh update.sh docker/ascend910a/build-image.sh tools/check-release.sh; do
    bash -n "$f"
done
./build.sh --check
./launcher.sh --validate-profiles
"$PYTHON" -m pytest -q tests
if [[ ${1:-} == --assembled ]]; then
    ./build.sh --verify
    ./run.sh tools/check_environment.py --metadata-only
    LATEST_ASCEND_ROOT="$root/build/runtime" "$PYTHON" -m pytest -q tests/cpu
fi
