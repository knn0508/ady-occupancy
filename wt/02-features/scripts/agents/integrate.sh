#!/usr/bin/env bash
# Usage: scripts/agents/integrate.sh agent/01-data     (Agent 00 / human only)
# Merges an agent branch into main (--no-ff) from any worktree.
set -euo pipefail
BR="${1:?Usage: integrate.sh agent/NN-name}"
MAIN="$(git worktree list --porcelain | awk 'NR==1{print $2}')"
[ "$(git -C "$MAIN" rev-parse --abbrev-ref HEAD)" = "main" ] || { echo "$MAIN is not on main"; exit 1; }
git -C "$MAIN" diff --quiet && git -C "$MAIN" diff --cached --quiet || { echo "main has uncommitted changes"; exit 1; }
git -C "$MAIN" merge --no-ff "$BR" -m "integrate: $BR"
echo "OK: $BR -> main. Other agents: run scripts/agents/sync.sh"
