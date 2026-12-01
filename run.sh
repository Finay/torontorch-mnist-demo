#!/usr/bin/env bash
# Usage: ./run.sh [train|test] [training flags...]
#   ./run.sh train --epochs 3 --lr 0.05
#   ./run.sh test
# Reads torontorch from GitHub Packages using your gh login (needs the read:packages
# scope: gh auth refresh -h github.com -s read:packages). The token is only passed to
# Maven through the environment; nothing is written to disk.
set -euo pipefail
cd "$(dirname "$0")"

export GITHUB_ACTOR="${GITHUB_ACTOR:-$(gh api user -q .login)}"
export GITHUB_TOKEN="${GITHUB_TOKEN:-$(gh auth token)}"

cmd="${1:-train}"
shift || true

case "$cmd" in
  train) mvn -q -s settings.xml compile exec:java -Dexec.args="$*" ;;
  test)  mvn -s settings.xml test ;;
  *) echo "usage: $0 [train|test] [flags...]" >&2; exit 1 ;;
esac
