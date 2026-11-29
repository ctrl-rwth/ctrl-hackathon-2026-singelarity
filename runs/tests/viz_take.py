"""A human take in rerun, in the tray's coordinates (the sim's): the release's FoundationStereo depth as a
coloured point cloud, the recorded palm points and slab outline, optionally the sim replaying the palm paths
(runs/tests/replay_hands.py) with its slab surface and block hands, and recorded vs sim tracks over time.

Reads ~/gm461_recordings/_release/share_juell/<take>/ (release demo-depth-v1; confidential, local only) and
writes <take>_viz.rrd next to it, or streams to a viewer with --spawn.

    python runs/tests/viz_take.py booth_22 [--replay] [--spawn]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

sys.path.insert(0, str(Path(__file__).resolve().parent))
RELEASE = Path.home() / "gm461_recordings/_release/share_juell"
BOX = np.array([0.655, 0.30875])
SLAB = np.array([1.21, 0.5175]) / 2
INNER, RIM, CAVITY = np.array([1.21, 0.5175]) / 2, 0.05, 0.116


def tray_lines():
    boxes = []
    for (hx, hy), z in (((INNER[0] + RIM, INNER[1] + RIM), 0.0), ((INNER[0], INNER[1]), 0.0), ((INNER[0], INNER[1]), -CAVITY)):
        boxes.append([(-hx, -hy, z), (hx, -hy, z), (hx, hy, z), (-hx, hy, z), (-hx, -hy, z)])
    return boxes


def cloud(folder, frame, cal, step=3):
    """Points of one frame in tray coordinates, with colours from the RGB image."""
    import cv2
    depth = cv2.imread(str(folder / "depth_mm" / f"{frame:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    rgb_path = folder / "rgb" / f"{frame:06d}.jpg"
    rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB) if rgb_path.exists() else None
    fx, cx, fy, cy = cal["K"][0, 0], cal["K"][0, 2], cal["K"][1, 1], cal["K"][1, 2]
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[::step, ::step]
    ok = z > 0
    p = np.c_[(u[ok] - cx) * z[ok] / fx, (v[ok] - cy) * z[ok] / fy, z[ok]]
    box = p @ cal["T_box_rect"][:3, :3].T + cal["T_box_rect"][:3, 3]
    local = box - (BOX[0], BOX[1], 0.0)
    keep = (local[:, 0] > -1.0) & (local[:, 0] < 1.0) & (local[:, 1] > -1.1) & (local[:, 1] < 0.9) & (local[:, 2] > -0.8) & (local[:, 2] < 1.3)
    colours = np.full((keep.sum(), 3), 160, np.uint8)
    if rgb is not None:
        prgb = p[keep] @ cal["T_rgb_rect"][:3, :3].T + cal["T_rgb_rect"][:3, 3]
        uv, _ = cv2.projectPoints(prgb, np.zeros(3), np.zeros(3), cal["K_rgb"], cal["D_rgb"])
        uv = uv.reshape(-1, 2).round().astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < rgb.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < rgb.shape[0])
        colours[inside] = rgb[uv[inside, 1], uv[inside, 0]]
    return local[keep], colours


def calibration(folder):
    pose = json.loads((folder / "camera_pose.json").read_text())
    calib = json.loads((folder / "calib.json").read_text())
    arr = lambda x: np.array(x["values"] if isinstance(x, dict) else x, dtype=np.float64)
    tex = calib["sources"]["Texture"]
    K = np.array([float(v) for v in (folder / "K.txt").read_text().split("\n")[0].split()]).reshape(3, 3)
    dist = arr(tex["Distortion"]).ravel()
    return {"K": K, "T_box_rect": np.array(pose["T_box_rect"]), "T_rgb_rect": np.array(pose["T_rgb_rect_global"]),
            "K_rgb": arr(tex["Intrinsic"]).reshape(3, 3), "D_rgb": dist[:max(n for n in (4, 5, 8, 12, 14) if n <= len(dist))]}


def slab_outline(r):
    """The recorded slab as a quadrilateral tilted between its near and far edge heights."""
    x0, y0, yaw = (r.along_cm - 65.5) / 100, (r.across_cm - 30.9) / 100, np.radians(r.yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for ax, ay in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        lx, ly = ax * SLAB[0], ay * SLAB[1]
        z = (r.near_edge_cm if ay < 0 else r.far_edge_cm) / 100
        pts.append((x0 + c * lx - s * ly, y0 + s * lx + c * ly, z))
    return pts


def main():
    import pandas as pd
    parser = argparse.ArgumentParser()
    parser.add_argument("take")
    parser.add_argument("--replay", action="store_true", help="also run and show the sim replaying the palm paths")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()
    folder = RELEASE / args.take
    cal = calibration(folder)
    track = pd.read_csv(folder / "slab_track.csv") if (folder / "slab_track.csv").exists() else None
    hands = pd.read_csv(folder / "hands.csv")
    hands = hands[(hands.frame3d == "box") & ~hands.source.astype(str).str.contains("suspect|rejected")]
    frames = sorted(int(p.stem) for p in (folder / "depth_mm").glob("*.png"))
    times = dict(zip(track.frame, track.t_s)) if track is not None else {f: i / 4.2 for i, f in enumerate(frames)}
    rr.init(f"{args.take} recorded vs sim", spawn=args.spawn)
    out = folder.parent / f"{args.take}_viz.rrd"
    if not args.spawn:
        rr.save(out)
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial3DView(origin="/world", name="tray frame: recorded depth, palms (blue L, red R), recorded slab (green), sim slab (orange)"),
        rrb.Vertical(rrb.Spatial2DView(origin="/video", name="colour"), rrb.TimeSeriesView(origin="/tracks", name="recorded vs sim (cm)")),
        column_shares=[3, 2])))
    rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("/world/tray", rr.LineStrips3D(tray_lines(), colors=[(80, 200, 80), (230, 180, 0), (200, 80, 80)]), static=True)
    for f in frames:
        rr.set_time("recording", duration=float(times.get(f, 0.0)))
        pts, col = cloud(folder, f, cal)
        rr.log("/world/recorded", rr.Points3D(pts, colors=col, radii=0.004))
        rr.log("/video", rr.EncodedImage(path=folder / "rgb" / f"{f:06d}.jpg"))
        hh = hands[hands.frame == f]
        if len(hh):
            rr.log("/world/palms", rr.Points3D(np.c_[hh.x - BOX[0], hh.y - BOX[1], hh.z], radii=0.02,
                                               colors=[(60, 120, 255) if h == "L" else (255, 70, 70) for h in hh.hand]))
        else:
            rr.log("/world/palms", rr.Clear(recursive=False))
        if track is not None and f in set(track.frame):
            r = track[track.frame == f].iloc[0]
            rr.log("/world/recorded_slab", rr.LineStrips3D([slab_outline(r)], colors=(40, 220, 90), radii=0.006))
            for name, v in (("across", r.across_cm - 30.9), ("along", r.along_cm - 65.5), ("near_edge", r.near_edge_cm), ("far_edge", r.far_edge_cm)):
                rr.log(f"/tracks/{name}/recorded", rr.Scalars(float(v)))
    if args.replay and track is not None:
        import replay_hands as rh
        job, rows, extra = rh.run((args.take, 2.0, 0.05, 40.0, 20.0, 0.04, True))
        for i, (row, (surf, hand_pos)) in enumerate(zip(rows, extra)):
            rr.set_time("recording", duration=float(track.t_s.iloc[i]))
            rr.log("/world/sim_slab", rr.Points3D(surf, colors=(255, 140, 0), radii=0.008))
            rr.log("/world/sim_hands", rr.Boxes3D(centers=hand_pos, half_sizes=[(0.045, 0.045, 0.06)] * len(hand_pos), colors=(90, 160, 255)))
            for name, k in (("across", 1), ("along", 0), ("near_edge", 3), ("far_edge", 4)):
                rr.log(f"/tracks/{name}/sim", rr.Scalars(float(row[k])))
    if not args.spawn:
        print(out)


if __name__ == "__main__":
    main()
