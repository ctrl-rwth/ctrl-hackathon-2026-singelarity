#!/usr/bin/env bash
# One-time FoundationStereo setup on the cluster. Run on a LOGIN node (needs internet):
#     bash ~/realsim/stereo/slurm/setup_env.sh
# Idempotent: re-running skips finished steps.
set -eo pipefail   # no -u: conda activate scripts reference unset vars

FS_DIR="${FS_DIR:-$HOME/FoundationStereo}"
ENV_NAME="${ENV_NAME:-foundation_stereo}"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"   # fs_array.sbatch uses the same value

# PLACEHOLDER: how conda is provided on this cluster (module name differs per site).
module load Anaconda3 2>/dev/null || module load miniconda 2>/dev/null || true
command -v conda >/dev/null || { echo "conda not found: load the cluster's conda module or install Miniconda"; exit 1; }
eval "$(conda shell.bash hook)"

# 1. code
if [ ! -d "$FS_DIR/.git" ]; then
  git clone https://github.com/NVlabs/FoundationStereo.git "$FS_DIR"
fi
cd "$FS_DIR"

# 2. conda env (python 3.11, torch 2.4.1, xformers 0.0.28.post1 from environment.yml)
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env create -f environment.yml -n "$ENV_NAME"
fi
conda activate "$ENV_NAME"

# 3. flash-attn: installed separately per the README. Allowed to fail: the current repo's attention
#    (core/submodule.py) uses torch scaled_dot_product_attention, and DINOv2 falls back from xformers
#    to plain attention if you export XFORMERS_DISABLED=1. Building flash-attn needs nvcc; on a login
#    node without CUDA it usually fails, which is fine.
pip install flash-attn --no-build-isolation || echo "WARN: flash-attn not installed (OK, see comment above)"

# 4. weights: whole Drive folder (23-51-11 = ViT-L best, 11-33-40 = ViT-S faster) into pretrained_models/
mkdir -p pretrained_models
if [ ! -f pretrained_models/23-51-11/model_best_bp2.pth ]; then
  pip install -q gdown
  gdown --folder https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf -O pretrained_models
  # gdown may nest the folder under its Drive name; flatten if so
  for d in pretrained_models/*/23-51-11 pretrained_models/*/11-33-40; do
    [ -d "$d" ] && mv "$d" pretrained_models/
  done
fi
ls -la pretrained_models/23-51-11

# 5. DINOv2 is built via torch.hub.load('facebookresearch/dinov2', ...) at model construction.
#    Compute nodes often have no internet, so warm the hub cache here (code only, pretrained=False).
python - <<'EOF'
import torch
torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14', pretrained=False)
torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', pretrained=False)
print("torch hub cache:", torch.hub.get_dir())
EOF

# 6. demo test (needs a GPU). --get_pc 0 avoids the Open3D viewer window (headless).
DEMO="python scripts/run_demo.py --left_file ./assets/left.png --right_file ./assets/right.png \
  --ckpt_dir ./pretrained_models/23-51-11/model_best_bp2.pth --out_dir ./test_outputs/ --get_pc 0"
if nvidia-smi >/dev/null 2>&1; then
  eval "$DEMO" && echo "demo OK: $FS_DIR/test_outputs/vis.png"
else
  echo "No GPU on this node. Test the demo on a GPU node, e.g.:"
  echo "  srun -p <PARTITION> --gres=gpu:1 --time=00:15:00 bash -lc 'cd $FS_DIR && conda activate $ENV_NAME && $DEMO'"
fi
