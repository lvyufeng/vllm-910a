#!/usr/bin/env bash
# Copy a verified, ready-to-run package into a fresh prefix, never site-packages.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec "${PYTHON:-python3}" -I "$root/scripts/install.py" "$@"
