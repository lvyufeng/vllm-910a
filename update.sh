#!/usr/bin/env bash
# Update only the source checkout, never the installed runtime.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$root"
fail() { printf '%s\n' "$1" >&2; exit 2; }
[[ $# -eq 0 ]] || fail 'Usage: ./update.sh (uses the configured upstream branch only)'
[[ $(git rev-parse --show-toplevel) == "$root" ]] || fail 'Run from a vllm-910a Git checkout.'
branch=$(git symbolic-ref -q --short HEAD) || fail 'Refusing to update a detached HEAD.'
upstream=$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null) ||
    fail 'No tracking branch configured. Not guessing a remote.'
changes=$(git status --porcelain --untracked-files=normal)
[[ -z $changes ]] || fail 'Refusing to update a dirty worktree.'
printf 'Updating %s from %s (fast-forward only).\n' "$branch" "$upstream"
git pull --no-rebase --ff-only
printf 'Source only. Build and verify a fresh candidate before switching prefixes.\n'
