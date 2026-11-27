#!/usr/bin/env bash
# Rebuild the tmux session after it was closed (reboot, wsl --shutdown, kill-session) and continue
# each agent's last conversation (`claude --continue`); starts fresh if there is none.
#   AGENTS="00" bash resume-agents.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="$(cat "$ROOT/shared/comms/SESSION")"
AGENTS="${AGENTS:-00 01 02 03 04 05}"
CLAUDE_CMD="${CLAUDE_CMD:-claude}"
CLAUDE_FLAGS="${CLAUDE_FLAGS:-}"

slug() { case "$1" in
  00) echo 00-orchestrator;; 01) echo 01-data;; 02) echo 02-features;;
  03) echo 03-gbm;; 04) echo 04-alt;; 05) echo 05-ensemble;;
  *) echo "unknown agent $1" >&2; exit 1;; esac; }

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session is still running. Attach: tmux attach -t $SESSION"; exit 0
fi

tmux new-session -d -s "$SESSION" -n ctl -c "$ROOT/repo"
tmux set-option -t "$SESSION" mouse on
tmux set-option -t "$SESSION" history-limit 50000
tmux split-window -h -t "$SESSION:ctl" -c "$ROOT/repo" \
  "bash -c 'while true; do clear; git worktree list; echo; tail -n 20 \"$ROOT/shared/comms/log.md\"; sleep 5; done'"
tmux select-pane -t "$SESSION:ctl.0"

for n in $AGENTS; do
  name="$(slug "$n")"
  tmux new-window -t "$SESSION" -n "$name" -c "$ROOT/wt/$name"
  PROMPT="You are Agent $n. First read CLAUDE.md and docs/agents/$name.md, then .agents/TASKS.md and .agents/inbox-$n.md, and start the first task of your role."
  tmux send-keys -t "$SESSION:$name" "export OMP_NUM_THREADS=2 PYTHONHASHSEED=0; source ../../.venv/bin/activate 2>/dev/null; $CLAUDE_CMD --continue $CLAUDE_FLAGS || $CLAUDE_CMD $CLAUDE_FLAGS \"$PROMPT\"" Enter
done

tmux select-window -t "$SESSION:ctl"
[ -n "${NO_ATTACH:-}" ] || tmux attach -t "$SESSION"
