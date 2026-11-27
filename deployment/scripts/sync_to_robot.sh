#!/usr/bin/env bash
# Rsync the WHOLE repo to the G1's onboard PC2 (Jetson Orin NX) and install deployment deps there.
# Default per Unitree docs: 192.168.123.164, user "unitree", password "123".
# Usage: scripts/sync_to_robot.sh [user@host]
set -euo pipefail
ROBOT="${1:-unitree@192.168.123.164}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="~/hackathon"

rsync -av --delete \
  --exclude .git --exclude '.venv' --exclude '*.rrd' --exclude __pycache__ --exclude '*.egg-info' \
  "$REPO/" "$ROBOT:$DEST/"

ssh "$ROBOT" "command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; \
  export PATH=\$HOME/.local/bin:\$PATH; cd $DEST/deployment && uv sync"

echo
echo "synced $REPO -> $ROBOT:$DEST"
echo "run:        ssh $ROBOT 'cd $DEST/deployment && uv run run_policy.py --policy hold --iface eth0'"
echo "pull logs:  rsync -av $ROBOT:$DEST/deployment/logs/ $REPO/deployment/logs/"
