#!/usr/bin/env bash
# Merge the latest main into your agent branch. Run from your worktree.
set -euo pipefail
BR="$(git rev-parse --abbrev-ref HEAD)"
[ "$BR" != "main" ] || { echo "No sync needed on main"; exit 1; }
git merge --no-edit main
echo "OK: $BR <- main"
