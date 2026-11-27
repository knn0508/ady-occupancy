#!/usr/bin/env bash
# Usage: scripts/agents/msg.sh <from: 00-05 or me> <to: 00-05> "message"
set -euo pipefail
[ $# -ge 3 ] || { echo "Usage: $0 <from> <to> \"message\""; exit 1; }
FROM="$1"; TO="$2"; shift 2; MSG="$*"
TOP="$(git rev-parse --show-toplevel)"
COMMS="$TOP/.agents"
SESSION="$(cat "$COMMS/SESSION" 2>/dev/null || echo ady)"
TS="$(date '+%F %H:%M')"
[ -f "$COMMS/inbox-$TO.md" ] || { echo "Unknown agent: $TO"; exit 1; }

printf '\n## [%s] %s -> %s\n%s\n' "$TS" "$FROM" "$TO" "$MSG" >> "$COMMS/inbox-$TO.md"
printf '[%s] %s -> %s: %s\n' "$TS" "$FROM" "$TO" "$MSG" >> "$COMMS/log.md"

WIN="$(tmux list-windows -t "$SESSION" -F '#{window_name}' 2>/dev/null | grep "^$TO-" | head -1 || true)"
if [ -n "$WIN" ]; then
  tmux send-keys -t "$SESSION:$WIN" -l "New message from agent $FROM: read .agents/inbox-$TO.md and act on it."
  sleep 0.5
  tmux send-keys -t "$SESSION:$WIN" Enter
  echo "Sent: $FROM -> $TO (window $WIN)"
else
  echo "Written to the inbox, but no tmux window found (agent not running?)."
fi
