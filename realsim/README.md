# realsim: GM461 stereo -> FoundationStereo depth

Real-to-sim for the Unitree G1 "insulate the wall" task. The booth recordings from the Percipio
GM461 (IR stereo pair + RGB) are turned into dense metric depth with
[FoundationStereo](https://github.com/NVlabs/FoundationStereo) on a GPU cluster, then
used locally to measure the scene (box, insulation slabs, person) and register depth to RGB.

**Data handling:** the recordings are partner data. Keep them, and anything derived from them
(pairs, depth, RGB overlays), off public tools and services: no public uploads, no shared
notebooks, no web viewers. Only rsync to the university cluster.

## Layout

    stereo/gm461.py          calib.json loading, .rrd reader, shared-gain 10->8 bit, rectification
    stereo/export_pairs.py   .rrd -> rectified 8-bit PNG pairs + K.txt + export.json  (local)
    stereo/run_stereo.py     batched, resumable FoundationStereo (GPU) or SGBM (CPU) -> disparity .npy
    stereo/depth_io.py       disparity -> depth (m), point cloud, projection into RGB, frame list
    stereo/slurm/            setup_env.sh, fs_array.sbatch, sync.sh
    out/pairs/<rec>/         left/ right/ rgb/ K.txt calib.json frames.csv meta.json export.json
    out/pairs/<rec>/<method>/disp/*.npy, vis/*.jpg, run.json      (method = sgbm | fs_23-51-11_hiera)

## Steps

1. **Export locally** (needs rerun-sdk 0.44 + datafusion 54, see `pyproject.toml`; ~5 s per recording):

       python stereo/export_pairs.py ~/gm461_recordings out/pairs

   Optional CPU baseline / sanity check: `python stereo/run_stereo.py out/pairs --backend sgbm --only booth_29`

2. **Sync up** (set `HOST` first, e.g. an ssh alias): `HOST=me@login.cluster bash stereo/slurm/sync.sh up`
3. **Set up FoundationStereo once** on a login node (internet needed): `bash ~/realsim/stereo/slurm/setup_env.sh`
   Clones to `~/FoundationStereo`, creates the `foundation_stereo` conda env, tries flash-attn,
   downloads the weights (`23-51-11` ViT-L, `11-33-40` ViT-S) with gdown, warms the DINOv2
   torch-hub cache (compute nodes may be offline) and runs the demo if a GPU is present.
4. **Run the array** (edit the `PLACEHOLDER_PARTITION` / `PLACEHOLDER_ACCOUNT` lines first):

       cd ~/realsim && mkdir -p logs && sbatch stereo/slurm/fs_array.sbatch

   One recording per task (0-31). Reruns skip finished frames; resubmit failures with `--array=3,17`.
5. **Sync back**: `HOST=... bash stereo/slurm/sync.sh down` (brings `<rec>/fs_*/` and logs).
6. **Use the depth** locally:

       from stereo.depth_io import Recording
       rec = Recording("out/pairs/<rec>", method="fs_23-51-11_hiera")
       for f in rec.frames(): z = rec.depth(f["stem"])           # metres, 0 = invalid
       xyz = rec.points(stem)                                      # Nx3, rectified-left frame
       d_rgb = rec.depth_in_rgb(stem)                              # depth registered to the RGB jpg

   Self-test + RGB overlay: `python stereo/depth_io.py out/pairs/<rec> --method fs_23-51-11_hiera`

## Geometry

- Depth lives in the **rectified-left** IR frame: `Z = fx * baseline / disp`, from `K.txt`
  (fx 843.6 px, baseline 65.97 mm, 1280x800).
- Rectified-left = `R_left @ left_raw` (calib `Left.Rotation`). RGB (`Texture`, 1280x960) is
  unrectified with 12-coef OpenCV distortion; `p_rgb = T_left_to_rgb @ p_raw` with the translation in
  **mm** (~10.4 mm). `depth_io` handles all of this.

## Sizes and runtime

| | |
|---|---|
| recordings | 32 (demo1 + booth_01..31), 8-81 pairs each |
| pairs | 1475 (frame 0 skipped) |
| pairs on disk | left+right PNG 1.5 GB (~1.0 MB/pair), RGB jpg 160 MB; upload ~1.7 GB |
| FS output | float32 .npy 4 MB/frame -> ~5.9 GB to sync back (vis jpgs every 5th frame) |
| SGBM (CPU, M-series Mac) | 0.42 s/pair |
| FoundationStereo ViT-L, hiera, 1280x800 | expect ~1-3 s/pair on an A100-class GPU (estimate, not measured); ~0.5-1.5 GPU-h total, each task < 10 min incl. ~1 min model load. ViT-S (`11-33-40`) is faster |

## Notes

- **Frame 0 is overexposed** (auto-exposure settling) and is skipped by the exporter (`--skip-first 1`).
- Capture is **~4.1-4.2 fps** (median dt 0.237 s), not the configured 8 fps; timestamps are in `export.json`.
- The IR images contain the projector's **laser dot pattern**. FoundationStereo's README states it
  works well on monochrome/IR stereo (e.g. RealSense); IR is replicated to 3 channels.
- Rectification uses the device's own calibration; ORB check gives median |dy| = 0.0 px on all recordings.
- SGBM leaves the left ~256 px (numDisparities) invalid; FoundationStereo marks only pixels whose
  match falls outside the right image (`x - d < 0`).
- flash-attn is optional: the current FoundationStereo code uses `torch` SDPA; if xformers breaks,
  `export XFORMERS_DISABLED=1` in the sbatch file.
