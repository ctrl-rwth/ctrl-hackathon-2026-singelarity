#!/usr/bin/env bash
# Rsync this deployment folder to the G1's onboard PC2 (Jetson Orin NX) and install deps there.
# Default robot address per Unitree docs: 192.168.123.164, user "unitree", password "123".
# Usage: scripts/sync_to_robot.sh [user@host]
set -euo pipefail
ROBOT="${1:-unitree@192.168.123.164}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="~/hackathon/deployment"

rsync -av --delete \
  --exclude .venv --exclude logs/'*.rrd' --exclude __pycache__ \
  "$HERE/" "$ROBOT:$DEST/"

ssh "$ROBOT" "command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; \
  cd $DEST && ~/.local/bin/uv sync"

echo "done. on robot:  ssh $ROBOT 'cd $DEST && uv run scripts/log_rerun.py --iface eth0 --save logs/run.rrd'"
echo "pull logs back: rsync -av $ROBOT:$DEST/logs/ $HERE/logs/"
