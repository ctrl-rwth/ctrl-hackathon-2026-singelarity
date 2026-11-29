"""Calibrate + track the slab for booth recordings; writes realsim/track/<rec>/{camera_pose.json,
slab_track.csv, slab_track.png, overlay/<frame>.jpg}.

    .venv/bin/python realsim/track/run_track.py booth_16 booth_21 [--no-calib] [--overlay-every 1]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from track import tray  # noqa: E402

COLS = ["frame", "t_s", "along_cm", "across_cm", "yaw_deg", "top_mean_cm", "top_max_cm", "near_edge_cm",
        "far_edge_cm", "near_gap_cm", "far_gap_cm", "covered_frac", "seated", "confidence",
        # extras
        "near_gap_rect_cm", "far_gap_rect_cm", "tilt_across_deg", "tilt_along_deg", "visible_frac",
        "hidden_frac", "hand_cells", "fit_err"]

LAB_COL = {tray.UNKNOWN: (0, 0, 0), tray.OTHER: (90, 90, 90), tray.SLAB: (0, 200, 255), tray.HAND: (255, 0, 255),
           tray.FLOOR: (255, 80, 0), tray.RIMTOP: (200, 255, 200)}


def label_inset(lab, rect, scale=3):
    img = np.zeros(lab.shape + (3,), np.uint8)
    for k, c in LAB_COL.items():
        img[lab == k] = c

    def P(x, y):
        return (int((x - tray.GX0) / tray.CELL * scale), int((tray.GY1 - y) / tray.CELL * scale))
    img = cv2.resize(img[::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(img, P(0, 0), P(tray.BOX_X, tray.BOX_Y), (255, 255, 255), 1)
    cv2.rectangle(img, P(tray.CAV_X0, tray.CAV_Y0), P(tray.CAV_X1, tray.CAV_Y1), (255, 255, 255), 1)
    if rect is not None:
        cx, cy, yaw, L, W = rect
        c, s = math.cos(yaw), math.sin(yaw)
        cor = [(cx + c * u - s * v, cy + s * u + c * v) for u, v in [(-L/2, -W/2), (L/2, -W/2), (L/2, W/2), (-L/2, W/2)]]
        cv2.polylines(img, [np.array([P(*q) for q in cor], np.int32)], True, (0, 0, 255), 2)
    cv2.putText(img, "top view: +x right, +y up (far)", (5, 15), 0, 0.45, (255, 255, 255), 1)
    return img


def draw_overlay(rec, cp, stem, st, maps):
    img = rec.rgb(stem).copy()

    def poly(P, col, th=2, closed=True):
        uv = tray.project_box_to_rgb(rec, cp, np.asarray(P, float))
        if np.isnan(uv).any():
            return
        cv2.polylines(img, [uv.astype(np.int32)], closed, col, th, cv2.LINE_AA)
    # densify edges so lens distortion is drawn correctly
    def dense(c, n=30):
        c = np.asarray(c, float)
        return np.concatenate([np.linspace(c[i], c[(i + 1) % len(c)], n, endpoint=False) for i in range(len(c))])
    X, Y = tray.BOX_X, tray.BOX_Y
    poly(dense([[0, 0, 0], [X, 0, 0], [X, Y, 0], [0, Y, 0]]), (255, 255, 255), 1)
    poly(dense([[tray.CAV_X0, tray.CAV_Y0, 0], [tray.CAV_X1, tray.CAV_Y0, 0], [tray.CAV_X1, tray.CAV_Y1, 0],
                [tray.CAV_X0, tray.CAV_Y1, 0]]), (0, 255, 0), 1)
    poly(dense([[tray.CAV_X0, tray.CAV_Y0, tray.FLOOR_Z], [tray.CAV_X1, tray.CAV_Y0, tray.FLOOR_Z],
                [tray.CAV_X1, tray.CAV_Y1, tray.FLOOR_Z], [tray.CAV_X0, tray.CAV_Y1, tray.FLOOR_Z]]), (0, 120, 0), 1)
    for i, c in tray.TAGS.items():
        poly(c, (0, 0, 255), 1)
    o = np.zeros(3)
    for ax, col in [((0.2, 0, 0), (0, 0, 255)), ((0, 0.2, 0), (0, 255, 0)), ((0, 0, 0.2), (255, 0, 0))]:
        poly([o, ax], col, 3, closed=False)
    if st.get("ok"):
        cx, cy, yaw, L, W = maps["rect"]
        pl = st["plane"]
        c, s = math.cos(yaw), math.sin(yaw)
        cor = []
        for u, v in [(-L/2, -W/2), (L/2, -W/2), (L/2, W/2), (-L/2, W/2)]:
            x, y = cx + c * u - s * v, cy + s * u + c * v
            cor.append([x, y, tray._plane_z(pl, x, y)])
        poly(dense(cor), (0, 255, 255) if st["seated"] else (0, 140, 255), 2)
    H = img.shape[0]
    ins = label_inset(maps["lab"], maps.get("rect"))
    ins = cv2.resize(ins, (int(ins.shape[1] * H / ins.shape[0]), H))
    out = np.hstack([img, ins])
    if st.get("ok"):
        txt = (f"{tray.rec_short(rec)} {stem} t={st['t_s']:.2f}s along {st['along_cm']:.1f} across {st['across_cm']:.1f} "
               f"yaw {st['yaw_deg']:.1f}  top {st['top_mean_cm']:.1f} near/far edge {st['near_edge_cm']:.1f}/"
               f"{st['far_edge_cm']:.1f}  gap n/f {st['near_gap_cm']}/{st['far_gap_cm']}  cov {st['covered_frac']:.2f}"
               f"  {'SEATED' if st['seated'] else ''} conf {st['confidence']:.2f}")
    else:
        txt = f"{stem}: no slab"
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, txt, (8, 24), 0, 0.7, (255, 255, 255), 2)
    return out


def plot(rows, path, title):
    """Small matplotlib-free plot (cv2) of across/along/yaw/heights vs time."""
    t = np.array([r["t_s"] for r in rows])
    panels = [("across_cm (box y of slab centre; seated 30.9)", ["across_cm"], (15, 60)),
              ("along_cm (seated 65.5)", ["along_cm"], (45, 85)),
              ("yaw_deg", ["yaw_deg"], (-15, 15)),
              ("height above rim cm: top_mean / near_edge / far_edge", ["top_mean_cm", "near_edge_cm", "far_edge_cm"], (-6, 20)),
              ("gap cm: near / far (visible)", ["near_gap_cm", "far_gap_cm"], (0, 25)),
              ("covered_frac / confidence / seated", ["covered_frac", "confidence", "seated"], (0, 1.05))]
    cols = [(200, 60, 0), (0, 140, 0), (0, 0, 220)]
    W, PH, ML = 1000, 150, 70
    img = np.full((40 + PH * len(panels), W, 3), 255, np.uint8)
    cv2.putText(img, title, (ML, 25), 0, 0.6, (0, 0, 0), 1)
    tmax = max(t.max(), 1e-3)
    for k, (name, keys, (lo, hi)) in enumerate(panels):
        y0 = 40 + k * PH
        cv2.rectangle(img, (ML, y0 + 5), (W - 10, y0 + PH - 20), (180, 180, 180), 1)
        cv2.putText(img, name, (ML + 5, y0 + 20), 0, 0.45, (0, 0, 0), 1)
        cv2.putText(img, f"{hi:g}", (5, y0 + 15), 0, 0.4, (0, 0, 0), 1)
        cv2.putText(img, f"{lo:g}", (5, y0 + PH - 20), 0, 0.4, (0, 0, 0), 1)

        def X(tt):
            return int(ML + (W - 10 - ML) * tt / tmax)

        def Y(v):
            return int(y0 + PH - 20 - (PH - 25) * (np.clip(v, lo, hi) - lo) / (hi - lo))
        if lo < 0 < hi:
            cv2.line(img, (ML, Y(0)), (W - 10, Y(0)), (220, 220, 220), 1)
        for j, key in enumerate(keys):
            v = np.array([float(r[key]) if r.get(key) not in (None, "") else np.nan for r in rows])
            pts = [(X(a), Y(b)) for a, b in zip(t, v) if np.isfinite(b)]
            for p_, q_ in zip(pts, pts[1:]):
                cv2.line(img, p_, q_, cols[j], 2)
            for a, b, r in zip(t, v, rows):
                if np.isfinite(b):
                    hi_c = r["confidence"] != "" and float(r["confidence"]) >= 0.5
                    cv2.circle(img, (X(a), Y(b)), 3 if hi_c else 2, cols[j], -1 if hi_c else 1)
            cv2.putText(img, key, (W - 200, y0 + 20 + 14 * j), 0, 0.4, cols[j], 1)
    for s in range(0, int(tmax) + 1):
        cv2.putText(img, f"{s}", (int(ML + (W - 10 - ML) * s / tmax), img.shape[0] - 5), 0, 0.4, (0, 0, 0), 1)
    cv2.imwrite(str(path), img)


def track(name, calib=True, overlay_every=1):
    rec = tray.open_rec(name)
    cp = tray.calibrate(rec, verbose=False) if calib else tray.load_camera_pose(rec)
    out = tray.camera_pose_path(rec).parent
    (out / "overlay").mkdir(parents=True, exist_ok=True)
    fr = rec.frames()
    t0 = fr[0]["device_time_s"]
    rows = []
    for k, f in enumerate(fr):
        st, maps = tray.slab_state(rec, f["stem"], cp, return_maps=True)
        st["t_s"] = f["device_time_s"] - t0
        if k % overlay_every == 0:
            cv2.imwrite(str(out / "overlay" / f"{f['stem']}.jpg"), draw_overlay(rec, cp, f["stem"], st, maps)[::2, ::2],
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        row = {c: st.get(c, "") for c in COLS}
        for c in COLS:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                row[c] = round(float(v), 3) if np.isfinite(v) else ""
        row["seated"] = int(bool(st.get("seated", False)))
        row["t_s"] = round(st["t_s"], 3)
        rows.append(row)
    with open(out / "slab_track.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    plot(rows, out / "slab_track.png", f"{rec.dir.name}  (depth {rec.method}; filled dots conf>=0.5)")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("recs", nargs="+")
    ap.add_argument("--no-calib", action="store_true")
    ap.add_argument("--overlay-every", type=int, default=1)
    a = ap.parse_args()
    for r in a.recs:
        rows = track(r, calib=not a.no_calib, overlay_every=a.overlay_every)
        print(r, len(rows), "frames")
