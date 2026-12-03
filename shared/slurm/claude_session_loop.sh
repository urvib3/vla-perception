#!/bin/bash
# Run inside tmux by claude_session_job.sh: Claude in repo $1 (Remote Control name $2). First start ever: fresh conversation with
# the briefing; every later start (crash restart, next job in the chain): --continue the same conversation.
REPO=$1; N=${2:-$(basename $1)}
cd "$REPO" || exit 1
MSG="You are the persistent Claude session for the repo $REPO ('$N'). Read shared/COMMON_RULES.md, then docs/CLAUDE.md, docs/STATUS.md and docs/PLAN*.md. The idea in docs/CLAUDE.md is in the user's own words: keep it exactly. Report status to the user in a short checklist, then continue the next step in docs/STATUS.md. Show any SLURM script to the user before submitting it. Commit and push code changes in this repo after each piece of work. Keep docs/STATUS.md current."
# Resume only if this folder already has a saved conversation (Claude keeps them in ~/.claude/projects/<path with / -> ->).
has_conv() { ls "$HOME/.claude/projects/$(echo "$REPO" | sed 's#[/.]#-#g')"/*.jsonl >/dev/null 2>&1; }
while true; do
  if has_conv; then claude --remote-control "$N" --continue; else claude --remote-control "$N" "$MSG"; fi
  echo "claude exited $(date); restarting in 20 s"
  sleep 20
done
