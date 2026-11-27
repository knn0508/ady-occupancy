#!/usr/bin/env bash
# Show all agents in ONE terminal as a tiled grid (nested tmux, outer prefix = Ctrl+a).
# Run while the agents session is up. Leave with Ctrl+a d (agents keep running).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="$(cat "$ROOT/shared/comms/SESSION")"
GRID=grid

tmux has-session -t "$SESSION" 2>/dev/null || { echo "Run start-agents.sh (or resume-agents.sh) first."; exit 1; }
tmux kill-session -t "$GRID" 2>/dev/null || true
tmux list-sessions -F '#{session_name}' | grep -E '^g-' | xargs -r -n1 tmux kill-session -t || true

mapfile -t NAMES < <(tmux list-windows -t "$SESSION" -F '#{window_name}' | grep -E '^0[0-5]-' | sort)
[ "${#NAMES[@]}" -gt 0 ] || { echo "No agent windows found."; exit 1; }

cmd() { echo "env -u TMUX tmux new-session -t $SESSION -s g-${1%%-*}-$$ \; select-window -t $1"; }

tmux new-session -d -s "$GRID" -x 240 -y 60 "$(cmd "${NAMES[0]}")"
for n in "${NAMES[@]:1}"; do
  tmux split-window -t "$GRID" "$(cmd "$n")"
  tmux select-layout -t "$GRID" tiled >/dev/null
done

tmux set-option -t "$GRID" prefix C-a
tmux set-option -t "$GRID" mouse on
tmux set-option -t "$GRID" pane-border-status top
tmux set-option -t "$GRID" pane-border-format ' #{pane_title} '
i=0
for n in "${NAMES[@]}"; do tmux select-pane -t "$GRID.$i" -T "$n"; i=$((i+1)); done
tmux select-pane -t "$GRID.0"

[ -n "${NO_ATTACH:-}" ] || tmux attach -t "$GRID"
