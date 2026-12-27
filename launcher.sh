#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Strict profile entry point; actual Python/runtime selection lives in run.sh.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "${PYTHON:-python3}" -I "$root/tools/launch.py" "$@"
