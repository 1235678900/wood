#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

MESSAGE="${1:-chore: checkpoint $(date '+%Y-%m-%d %H:%M:%S')}"

git add -A
if git diff --cached --quiet; then
  echo "No staged changes. Nothing to commit."
  exit 0
fi

git commit -m "$MESSAGE"

if git remote get-url origin >/dev/null 2>&1; then
  current_branch="$(git branch --show-current)"
  git push origin "$current_branch"
  echo "Committed and pushed to origin/$current_branch"
else
  echo "Committed locally. No remote 'origin' configured yet."
fi

