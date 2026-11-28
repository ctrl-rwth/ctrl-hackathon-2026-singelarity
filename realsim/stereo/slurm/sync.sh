#!/usr/bin/env bash
# Move pairs to the cluster and FoundationStereo results back.
#     bash stereo/slurm/sync.sh up      # code + out/pairs (without local sgbm/fs outputs)
#     bash stereo/slurm/sync.sh down    # <rec>/fs_*/ results back into out/pairs
# Run from the project root (the folder holding stereo/ and out/).
set -euo pipefail

HOST="${HOST:-PLACEHOLDER_USER@PLACEHOLDER_LOGIN_HOST}"   # e.g. an ssh alias from ~/.ssh/config
REMOTE="${REMOTE:-realsim}"                              # relative to the remote $HOME
cd "$(dirname "$0")/../.."

case "${1:-}" in
  up)
    ssh "$HOST" "mkdir -p $REMOTE/out $REMOTE/logs"
    rsync -av --exclude __pycache__ stereo pyproject.toml README.md "$HOST:$REMOTE/"
    rsync -av --exclude 'sgbm/' --exclude 'fs_*/' out/pairs "$HOST:$REMOTE/out/"
    ;;
  down)
    # everything except the inputs we already have (works with macOS openrsync, no ** filters)
    rsync -av --exclude 'left/' --exclude 'right/' --exclude 'rgb/' --exclude 'sgbm/' \
      "$HOST:$REMOTE/out/pairs/" out/pairs/
    rsync -av "$HOST:$REMOTE/logs/" out/cluster_logs/ || true
    ;;
  *) echo "usage: $0 up|down"; exit 1 ;;
esac
