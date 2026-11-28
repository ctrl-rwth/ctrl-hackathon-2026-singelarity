"""Batch stereo depth for exported GM461 pairs: FoundationStereo (GPU) or SGBM (CPU baseline).

The model is loaded once and every pair under the given recordings is processed.
Finished frames are skipped, so a killed job can simply be resubmitted.

    # cluster, FoundationStereo (run from anywhere; --fs-repo points at the NVlabs checkout)
    python stereo/run_stereo.py pairs/ --fs-repo ~/FoundationStereo \
        --ckpt ~/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth --hiera 1

    # one recording per Slurm array task
    python stereo/run_stereo.py pairs/ --task-id $SLURM_ARRAY_TASK_ID ...

    # local sanity check without a GPU
    python stereo/run_stereo.py out/pairs --backend sgbm --only booth_02

Output per recording, next to the pairs (or under --out):
    <rec>/<method>/disp/<frame>.npy    float32 disparity in rectified-left pixels (inf/0 = invalid)
    <rec>/<method>/vis/<frame>.jpg     left image | colour depth, every --vis-every frames
    <rec>/<method>/run.json            settings, timing, per-frame valid fraction and depth percentiles
Depth: Z = fx * baseline / disp (K.txt). Use stereo/depth_io.py to load.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def read_K(path: Path) -> tuple[np.ndarray, float]:
    lines = path.read_text().split("\n")
    return np.array(lines[0].split(), dtype=np.float64).reshape(3, 3), float(lines[1])


def depth_vis(left8: np.ndarray, depth: np.ndarray, zmin=0.5, zmax=3.0) -> np.ndarray:
    valid = depth > 0
    z = np.clip((depth - zmin) / (zmax - zmin), 0, 1)
    col = cv2.applyColorMap((255 - z * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[~valid] = 0
    return np.hstack([cv2.cvtColor(left8, cv2.COLOR_GRAY2BGR), col])


class SGBM:
    name = "sgbm"

    def __init__(self, num_disp: int = 256):
        self.m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=5, P1=8 * 25, P2=32 * 25,
                                       uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
                                       mode=cv2.STEREO_SGBM_MODE_HH)

    def __call__(self, l8: np.ndarray, r8: np.ndarray) -> np.ndarray:
        d = self.m.compute(l8, r8).astype(np.float32) / 16
        d[d <= 0] = np.inf
        return d


class FoundationStereoRunner:
    def __init__(self, repo: Path, ckpt: Path, scale: float, hiera: int, iters: int):
        import torch
        from omegaconf import OmegaConf

        # The repo resolves its own files via __file__ (no chdir needed). DINOv2 is built with
        # torch.hub.load('facebookresearch/dinov2', ..., pretrained=False): that needs GitHub access
        # or a warm $TORCH_HOME/hub cache (setup_env.sh pre-warms it on the login node).
        # xformers is optional for DINOv2; set XFORMERS_DISABLED=1 if it fails to import.
        sys.path.insert(0, str(repo))
        # The repo's Utils.py imports open3d/trimesh at module level but inference never uses them;
        # stub them if missing or unloadable (open3d needs libGL, absent on headless nodes).
        import types
        for mod in ("open3d", "trimesh"):
            try:
                __import__(mod)
            except (ImportError, OSError):
                sys.modules[mod] = types.ModuleType(mod)
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder

        self.torch, self.Padder = torch, InputPadder
        # same cfg handling as scripts/run_demo.py: cfg.yaml next to the ckpt + CLI args merged in
        cfg = OmegaConf.load(ckpt.parent / "cfg.yaml")
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        for k, v in {"valid_iters": iters, "scale": scale, "hiera": hiera}.items():
            cfg[k] = v
        self.model = FoundationStereo(cfg)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model.load_state_dict(sd["model"])
        self.model.cuda().eval()
        torch.autograd.set_grad_enabled(False)
        self.scale, self.hiera, self.iters = scale, hiera, iters
        self.name = f"fs_{ckpt.parent.name}" + (f"_s{scale:g}" if scale != 1 else "") + ("_hiera" if hiera else "")

    def __call__(self, l8: np.ndarray, r8: np.ndarray) -> np.ndarray:
        torch = self.torch
        H0, W0 = l8.shape
        if self.scale != 1:
            l8 = cv2.resize(l8, None, fx=self.scale, fy=self.scale)
            r8 = cv2.resize(r8, None, fx=self.scale, fy=self.scale)
        # FoundationStereo expects 3-channel 0..255 input; IR is replicated across channels.
        t = [torch.as_tensor(np.repeat(x[..., None], 3, 2)).cuda().float()[None].permute(0, 3, 1, 2) for x in (l8, r8)]
        padder = self.Padder(t[0].shape, divis_by=32, force_square=False)
        a, b = padder.pad(*t)
        with torch.autocast("cuda", enabled=True):
            if self.hiera:
                d = self.model.run_hierachical(a, b, iters=self.iters, test_mode=True, small_ratio=0.5)
            else:
                d = self.model.forward(a, b, iters=self.iters, test_mode=True)
        d = padder.unpad(d.float()).cpu().numpy().reshape(l8.shape)
        if self.scale != 1:  # back to full-res pixel units so K.txt stays valid
            d = cv2.resize(d, (W0, H0), interpolation=cv2.INTER_NEAREST) / self.scale
        # pixels whose match falls outside the right image are not observable
        xx = np.arange(d.shape[1])[None, :]
        d[(xx - d) < 0] = np.inf
        return d.astype(np.float32)


def process(rec: Path, out: Path, model, vis_every: int) -> dict:
    K, B = read_K(rec / "K.txt")
    fx = K[0, 0]
    odir = out / model.name
    (odir / "disp").mkdir(parents=True, exist_ok=True)
    (odir / "vis").mkdir(parents=True, exist_ok=True)
    runp = odir / "run.json"
    stats = json.loads(runp.read_text())["frames"] if runp.exists() else {}
    lefts = sorted((rec / "left").glob("*.png"))
    t0, n_new = time.time(), 0
    for i, lp in enumerate(lefts):
        dp = odir / "disp" / f"{lp.stem}.npy"
        if dp.exists():
            continue
        l8 = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
        r8 = cv2.imread(str(rec / "right" / lp.name), cv2.IMREAD_GRAYSCALE)
        d = model(l8, r8)
        np.save(dp, d)
        ok = np.isfinite(d) & (d > 0.5)
        z = np.where(ok, fx * B / np.where(ok, d, 1), 0)
        stats[lp.stem] = {"valid_frac": round(float(ok.mean()), 4),
                          "z_pct_5_50_95": [round(float(v), 3) for v in np.percentile(z[ok], [5, 50, 95])] if ok.any() else None}
        if vis_every and i % vis_every == 0:
            cv2.imwrite(str(odir / "vis" / f"{lp.stem}.jpg"), depth_vis(l8, z)[::2, ::2])
        n_new += 1
        if n_new % 10 == 0:
            print(f"  {rec.name}: {i + 1}/{len(lefts)}  {(time.time() - t0) / n_new:.2f} s/pair", flush=True)
    info = {"recording": rec.name, "method": model.name, "fx": fx, "baseline_m": B, "n_pairs": len(lefts),
            "s_per_pair_last_run": round((time.time() - t0) / max(n_new, 1), 3), "frames": stats}
    runp.write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", type=Path, help="output dir of export_pairs.py")
    ap.add_argument("--out", type=Path, help="default: write next to the pairs")
    ap.add_argument("--backend", choices=["fs", "sgbm"], default="fs")
    ap.add_argument("--only", nargs="*", help="substrings of recording names")
    ap.add_argument("--task-id", type=int, help="process only the N-th recording (Slurm array index)")
    ap.add_argument("--fs-repo", type=Path, default=Path("~/FoundationStereo"))
    ap.add_argument("--ckpt", type=Path, default=Path("~/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--hiera", type=int, default=1, help="hierarchical inference; recommended for 1280-wide input")
    ap.add_argument("--iters", type=int, default=32)
    ap.add_argument("--vis-every", type=int, default=5)
    a = ap.parse_args()

    pairs = a.pairs.expanduser().resolve()
    recs = sorted(p.parent for p in pairs.glob("*/K.txt"))
    if a.only:
        recs = [r for r in recs if any(s in r.name for s in a.only)]
    if a.task_id is not None:
        if a.task_id >= len(recs):
            print(f"task {a.task_id}: nothing to do ({len(recs)} recordings)")
            return
        recs = [recs[a.task_id]]
    out_root = (a.out.expanduser().resolve() if a.out else pairs)
    model = SGBM() if a.backend == "sgbm" else FoundationStereoRunner(
        a.fs_repo.expanduser().resolve(), a.ckpt.expanduser().resolve(), a.scale, a.hiera, a.iters)
    for rec in recs:
        info = process(rec, out_root / rec.name, model, a.vis_every)
        vf = [f["valid_frac"] for f in info["frames"].values()]
        print(f"{rec.name}: {info['n_pairs']} pairs, {info['s_per_pair_last_run']} s/pair, "
              f"valid {np.mean(vf):.2f}", flush=True)


if __name__ == "__main__":
    main()
