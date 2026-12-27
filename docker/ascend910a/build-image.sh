#!/usr/bin/env bash
# Never send a checkout, local profiles, logs, caches or model files to Docker.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
base=${BASE_IMAGE:-}
if [[ ! $base =~ ^[a-zA-Z0-9._:/-]+@sha256:[0-9a-f]{64}$ ]]; then
    echo 'Set BASE_IMAGE to your compatible linux/arm64 Ascend image pinned by @sha256:<64 hex digits>.' >&2
    exit 2
fi
version=$(<"$root/VERSION")
tag=${IMAGE_TAG:-vllm-910a:$version}
exec "${PYTHON:-python3}" -I - "$root" "$base" "$version" "$tag" <<'PY'
from pathlib import Path
import subprocess, sys, tempfile

root, base, version, tag = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    bundle = Path(tmp) / 'runtime'
    subprocess.run([f'{root}/install.sh', '--prefix', bundle], check=True)
    subprocess.run(['docker', 'build', '--network=none', '--platform=linux/arm64',
                    '-f', f'{root}/docker/ascend910a/Dockerfile',
                    '--build-arg', f'BASE_IMAGE={base}', '--build-arg', f'FORK_RELEASE={version}',
                    '--tag', tag, bundle], check=True)
PY
