#!/usr/bin/env bash
# FoundationStereo over all exported recordings, one recording per array task.
#     cd ~/realsim && mkdir -p logs && sbatch stereo/slurm/fs_array.sbatch
# Resumable: finished frames are skipped, so failed tasks can be resubmitted with --array=<ids>.
#
# ---- PLACEHOLDERS: fill in for the IVI cluster (sinfo -s / sacctmgr show assoc user=$USER) ----
#SBATCH --partition=PLACEHOLDER_PARTITION
#SBATCH --account=PLACEHOLDER_ACCOUNT
# -----------------------------------------------------------------------------------------------
#SBATCH --job-name=fs_stereo
#SBATCH --array=0-31%8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/fs_%A_%a.out
set -eo pipefail   # no -u: conda activate scripts reference unset vars

REPO="${REPO:-$HOME/realsim}"                 # this project (synced by sync.sh)
PAIRS="${PAIRS:-$REPO/out/pairs}"
FS_DIR="${FS_DIR:-$HOME/FoundationStereo}"
CKPT="${CKPT:-$FS_DIR/pretrained_models/23-51-11/model_best_bp2.pth}"   # 11-33-40 = ViT-S, faster
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"                   # warmed by setup_env.sh
# export XFORMERS_DISABLED=1   # uncomment if xformers fails to import on this GPU/driver

module load Anaconda3 2>/dev/null || module load miniconda 2>/dev/null || true   # PLACEHOLDER
eval "$(conda shell.bash hook)"
conda activate foundation_stereo

echo "task $SLURM_ARRAY_TASK_ID on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
python "$REPO/stereo/run_stereo.py" "$PAIRS" --backend fs --hiera 1 \
  --fs-repo "$FS_DIR" --ckpt "$CKPT" --task-id "$SLURM_ARRAY_TASK_ID"
