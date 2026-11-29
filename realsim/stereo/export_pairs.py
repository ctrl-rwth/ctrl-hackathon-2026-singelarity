"""Export rectified 8-bit IR stereo pairs from GM461 recordings for FoundationStereo.

Run locally (needs rerun-sdk 0.44 + datafusion 54), then copy the output dir to the cluster.

    python stereo/export_pairs.py ~/gm461_recordings out/pairs                 # all recordings
    python stereo/export_pairs.py ~/gm461_recordings out/pairs --only booth_02 booth_29
    python stereo/export_pairs.py ~/gm461_recordings out/pairs --stride 2 --skip-first 1

Output per recording:
    <out>/<rec>/left/<frame:06d>.png   rectified, 8-bit, single channel
    <out>/<rec>/right/<frame:06d>.png
    <out>/<rec>/rgb/<frame:06d>.jpg    original device JPEG (unrectified, RGB intrinsics)
    <out>/<rec>/K.txt                  FoundationStereo intrinsics (rectified K + baseline m)
    <out>/<rec>/calib.json, frames.csv copies of the originals
    <out>/<rec>/export.json            frame list with timestamps, gains, rectification check
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gm461 import iter_frames, load_calib, rectification_error_px, rectify, to_8bit_pair  # noqa: E402


def export_recording(rec: Path, out: Path, stride: int, skip_first: int, check_every: int) -> dict:
    calib = load_calib(rec)
    for sub in ("left", "right", "rgb"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    calib.write_fs_intrinsics(out / "K.txt")
    for name in ("calib.json", "frames.csv", "meta.json"):
        if (rec / name).exists():
            shutil.copy2(rec / name, out / name)

    frames, checks = [], []
    for k, fr in enumerate(iter_frames(rec)):
        if k < skip_first or (k - skip_first) % stride:
            continue
        l8, r8 = to_8bit_pair(fr.left, fr.right)
        lr, rr = rectify(calib, l8, r8)
        stem = f"{fr.index:06d}"
        cv2.imwrite(str(out / "left" / f"{stem}.png"), lr)
        cv2.imwrite(str(out / "right" / f"{stem}.png"), rr)
        if fr.rgb_jpeg:
            (out / "rgb" / f"{stem}.jpg").write_bytes(fr.rgb_jpeg)
        if check_every and len(frames) % check_every == 0:
            n, dy = rectification_error_px(lr, rr)
            checks.append({"frame": fr.index, "orb_inliers": n, "median_abs_dy_px": round(dy, 3)})
        frames.append({"frame": fr.index, "stem": stem, "device_time_s": fr.device_time_s,
                       "host_time_s": fr.host_time_s})
    info = {"recording": rec.name, "n_frames": len(frames), "stride": stride, "skip_first": skip_first,
            "size": list(calib.size), "fx": calib.fx, "baseline_m": calib.baseline_m,
            "rectification_checks": checks, "frames": frames}
    (out / "export.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="folder holding <rec>/recording.rrd folders")
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", nargs="*", help="substrings of recording folder names to include")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--skip-first", type=int, default=1, help="frame 0 is overexposed (auto-exposure)")
    ap.add_argument("--check-every", type=int, default=10, help="ORB rectification check every N frames (0=off)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    recs = sorted(p.parent for p in a.root.expanduser().glob("*/recording.rrd"))
    if a.only:
        recs = [r for r in recs if any(s in r.name for s in a.only)]
    if not recs:
        sys.exit(f"no recordings found under {a.root}")
    for rec in recs:
        out = a.out / rec.name
        if (out / "export.json").exists() and not a.overwrite:
            print(f"skip {rec.name} (already exported)")
            continue
        info = export_recording(rec, out, a.stride, a.skip_first, a.check_every)
        dys = [c["median_abs_dy_px"] for c in info["rectification_checks"]]
        print(f"{rec.name}: {info['n_frames']} pairs, rectification median|dy| per check {dys}", flush=True)


if __name__ == "__main__":
    main()
