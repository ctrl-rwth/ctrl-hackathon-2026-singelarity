"""Human hand/arm tracking for the booth demos, lifted to 3D with SGBM stereo depth.

Pipeline per frame (RGB 1280x960, ~4 fps), cached raw detections in handtrack/<rec>/raw.json (detect_raw.py):
  1. MediaPipe PoseLandmarker (heavy, num_poses=3) on the full frame. Demonstrator = largest non-robot pose
     (robot: torso centre in the left 15 % of the image), with continuity to the previous frame.
     Frames with mean intensity > 120 (auto-exposure start) are skipped.
  2. Arm identity L/R (person's left/right) from pose; temporal L/R swap check (never triggered so far).
  3. HandLandmarker on square crops around each pose wrist (upscaled to 384 px), cascade of crop variants
     (0.9x, 1.4x, 1.4x rot180, 1.4x rot90, 0.9x rot90) until a hand lands on the wrist, plus full frame.
     The hand whose wrist/palm is nearest the pose wrist (gate 0.7 forearm) is attached (source hand_crop /
     hand_full). palm = mean(lm 0,5,9,13,17); palm normal from hand world landmarks with the model's own
     handedness (its 3D is built for that handedness); verified: palms on the slab give n ~ -z_box.
     No hand fit -> palm from pose wrist/index/pinky (source pose, or pose_lowvis if wrist visibility
     0.1..0.3; a pose_lowvis hand that lands on the other hand is dropped).
  4. Frames where pose fails (head out of frame): hands tracked from neighbouring frames (hand_track).
  5. Gaps of <= 2 frames linearly interpolated (interp, 2D only lifted by depth).
  6. 3D: FoundationStereo disparity (SGBM fallback) -> rect-left points projected into RGB (z-buffer); the
     near-depth cluster inside the palm polygon gives the depth, the palm pixel is back-projected to rect-left
     and mapped to box frame when track/<rec>/camera_pose.json exists. Reach gate (palm < 1 m from the
     same-side shoulder, else +depth_rejected), single-frame spike repair (+depth_fixed), false-positive
     guard (+suspect, conf x0.3: hand < 5 cm wrist->MCP while pose wrist visibility < 0.3).

hands.csv columns: frame, stem, t_s (from first exported frame), hand L/R, u,v (palm px, raw RGB),
wrist_u/v, conf, x,y,z (box frame if frame3d=box else rect_left, m), x_cam/y_cam/z_cam (rect-left, m),
nx,ny,nz (palm normal out of the palm, same frame as x,y,z), n_depth, depth_spread_mm (IQR of palm depths),
source, hand_label_agree (MediaPipe handedness == pose side), person, depth_method,
surface_gap_mm (palm box-z minus local surface box-z around the hand; ~0-40 mm = resting on a surface),
span_px, hand_size_m (wrist->middle MCP, metric).

    import sys; sys.path.insert(0, "realsim/handtrack")
    import hands
    rows = hands.track("booth_21")      # list of dicts (one per frame x hand), also writes hands.csv + overlays

    python realsim/handtrack/hands.py booth_16 booth_21 ...   [--no-overlay]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REALSIM = HERE.parent
for p in (str(REALSIM), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from stereo.depth_io import Recording  # noqa: E402
import detect_raw  # noqa: E402

PALM_IDX = [0, 5, 9, 13, 17]
POSE_IDX = {"L": dict(sh=11, el=13, wr=15, pk=17, ix=19, th=21), "R": dict(sh=12, el=14, wr=16, pk=18, ix=20, th=22)}
OVEREXPOSED_MEAN = 120.0  # normal frames ~70-85, the auto-exposure start frame ~150-220
HAND_E = detect_raw.__dict__.get("HAND_E")
POSE_E = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (15, 19), (16, 20),
          (15, 17), (16, 18), (23, 25), (24, 26), (25, 27), (26, 28)]
HAND_E = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
          (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
COLS = ["frame", "stem", "t_s", "hand", "u", "v", "wrist_u", "wrist_v", "conf", "x", "y", "z", "frame3d",
        "x_cam", "y_cam", "z_cam", "nx", "ny", "nz", "n_depth", "depth_spread_mm", "source", "hand_label_agree",
        "person", "depth_method", "surface_gap_mm", "span_px", "hand_size_m"]
DEPTH_METHODS = ["fs_23-51-11_hiera", "sgbm"]  # FoundationStereo preferred, SGBM fallback


# ---------------------------------------------------------------------------------------------- people
def pose_summary(lm: np.ndarray, W: int, H: int) -> dict:
    vis = lm[:, 2] > 0.3
    pts = lm[vis, :2] if vis.sum() >= 4 else lm[:, :2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    torso = lm[[11, 12, 23, 24], :2].mean(0)
    return dict(area=float((x1 - x0) * (y1 - y0)) / (W * H), torso=torso, vis=float(lm[:, 2].mean()),
                box=(x0, y0, x1, y1))


def is_robot(ps: dict, W: int) -> bool:
    # The G1 robot stands at the image left; its torso centre stays in the left ~15 % strip.
    return ps["torso"][0] < 0.15 * W


def pick_person(poses: list, W: int, H: int, prev_torso):
    best, bs = None, -1e9
    for i, lm in enumerate(poses):
        lm = np.asarray(lm)
        ps = pose_summary(lm, W, H)
        if is_robot(ps, W) or ps["area"] < 0.02:
            continue
        s = ps["area"] * ps["vis"]
        if prev_torso is not None:
            s -= 0.5 * np.linalg.norm(ps["torso"] - prev_torso) / W  # continuity
        if s > bs:
            best, bs = i, s
    return best


# ---------------------------------------------------------------------------------------------- hands
def palm_normal(wlm: np.ndarray, side: str) -> np.ndarray:
    """Unit palm normal (pointing out of the palm) in the RGB camera frame orientation.
    right hand: n = (index_mcp - wrist) x (pinky_mcp - wrist); left hand: opposite.
    (sign verified: palms pressed flat on the slab give n ~ -z_box for the well-seen hand.)"""
    a, b = wlm[5] - wlm[0], wlm[17] - wlm[0]
    n = np.cross(a, b) if side == "R" else np.cross(b, a)
    return n / (np.linalg.norm(n) + 1e-9)


def attach_hands(fr: dict, pidx: int, lm: np.ndarray):
    """Assign hand-landmarker detections (crop + full frame) to the L/R pose wrists."""
    cands = []
    for c in fr["hands_crop"]:
        if c["pose"] != pidx:
            continue
        for h in c["hands"]:
            cands.append(dict(h, src="crop"))
    for h in fr["hands_full"]:
        cands.append(dict(h, src="full"))
    for h in cands:
        h["lm"] = np.asarray(h["lm"])
        h["wlm"] = np.asarray(h["wlm"])
    # de-duplicate (same hand found in L crop, R crop and full frame): keep crop/highest score
    uniq = []
    for h in sorted(cands, key=lambda h: (h["src"] != "crop", -h["score"])):
        span = np.linalg.norm(h["lm"][0] - h["lm"][9]) + 1
        if all(np.linalg.norm(h["lm"][PALM_IDX].mean(0) - u["lm"][PALM_IDX].mean(0)) > 0.5 * span for u in uniq):
            uniq.append(h)
    out = {}
    costs = []
    for side, ix in POSE_IDX.items():
        wr = lm[ix["wr"], :2]
        fa = max(30.0, np.linalg.norm(lm[ix["wr"], :2] - lm[ix["el"], :2]))
        hp = lm[[ix["ix"], ix["pk"]], :2].mean(0)
        for j, h in enumerate(uniq):
            d = min(np.linalg.norm(h["lm"][0] - wr), np.linalg.norm(h["lm"][PALM_IDX].mean(0) - hp))
            if d < 0.7 * fa:
                costs.append((d / fa, side, j))
    used = set()
    for c, side, j in sorted(costs):
        if side in out or j in used:
            continue
        out[side] = uniq[j]
        out[side]["gate"] = c
        used.add(j)
    return out


_HAND = None


def _hand_model():
    global _HAND
    if _HAND is None:
        _HAND = detect_raw.mk_hand(2)
    return _HAND


def track_fallback(per: list, raw_by_stem: dict, rdir: Path, max_gap: int = 4):
    """For frames without a usable pose: predict each hand from the nearest frames that have a detected
    hand on that side (linear interpolation, or the nearest one), run HandLandmarker crops (cascade) around
    the prediction plus the full-frame detections, and attach the candidate nearest the prediction
    (source=hand_track). Identity comes from the temporal neighbours, not from the model's handedness."""
    good = lambda e, s: s in e["hands"] and e["hands"][s]["src"].startswith(("hand_crop", "hand_full", "pose"))  # noqa: E731
    for i, e in enumerate(per):
        if e["note"] != "no person":
            continue
        preds = {}
        for side in ("L", "R"):
            j = next((j for j in range(i - 1, max(-1, i - 1 - max_gap), -1) if good(per[j], side)), None)
            k = next((k for k in range(i + 1, min(len(per), i + 1 + max_gap)) if good(per[k], side)), None)
            if j is None and k is None:
                continue
            if j is not None and k is not None:
                w = (i - j) / (k - j)
                hj, hk = per[j]["hands"][side], per[k]["hands"][side]
                preds[side] = ((1 - w) * hj["palm"] + w * hk["palm"], max(hj["span"], hk["span"]))
            else:
                h = per[j if j is not None else k]["hands"][side]
                preds[side] = (h["palm"], h["span"])
        if not preds:
            continue
        img = cv2.imread(str(rdir / "rgb" / f"{e['stem']}.jpg"))
        cands = [dict(h, src="full") for h in raw_by_stem[e["stem"]]["hands_full"]]
        for side, (p, span) in preds.items():
            for scale, rot in ((2.5, 0), (2.5, 180), (3.5, 0)):
                hs = detect_raw.crop_detect(_hand_model(), img, p, max(70, scale * span), rot)
                cands += [dict(h, src="track") for h in hs]
                if any(np.linalg.norm(np.asarray(h["lm"])[PALM_IDX].mean(0) - p) < 2.0 * span for h in hs):
                    break
        for h in cands:
            h["lm"], h["wlm"] = np.asarray(h["lm"]), np.asarray(h["wlm"])
        costs = []
        for side, (p, span) in preds.items():
            for ci, h in enumerate(cands):
                d = np.linalg.norm(h["lm"][PALM_IDX].mean(0) - p)
                if d < 2.0 * span:
                    costs.append((d, side, ci))
        used_c, used_pos = set(), []
        for d, side, ci in sorted(costs):
            if side in e["hands"] or ci in used_c:
                continue
            h = cands[ci]
            palm = h["lm"][PALM_IDX].mean(0)
            if any(np.linalg.norm(palm - q) < 0.5 * preds[side][1] for q in used_pos):
                continue  # same physical hand found twice
            used_c.add(ci)
            used_pos.append(palm)
            e["hands"][side] = dict(palm=palm, wrist=h["lm"][0], conf=0.7 * float(h["score"]), src="hand_track",
                                    n=palm_normal(h["wlm"], h["label"][0]), h=h,
                                    agree=int(h["label"][0] == side),
                                    span=float(np.linalg.norm(h["lm"][0] - h["lm"][9])))
        if e["hands"]:
            e["note"] = "no pose (hands tracked)"


# ---------------------------------------------------------------------------------------------- depth
class DepthLookup:
    """Per-frame stereo points (FoundationStereo, else SGBM) (rect-left) projected into the RGB image, z-buffered index image."""

    def __init__(self, recs: list[Recording], stem: str):
        rec = next((r for r in recs if (r.dir / r.method / "disp" / f"{stem}.npy").exists()), None)
        self.ok = rec is not None
        if not self.ok:
            return
        self.method = rec.method
        W, H = rec.rgb_size
        xyz = rec.points(stem, zmin=0.2, zmax=4.0)
        # chunked projection: cv2.projectPoints on ~1M points at once peaks at ~0.8 GB
        uv = np.empty((len(xyz), 2), np.float32)
        z = np.empty(len(xyz), np.float32)
        for i in range(0, len(xyz), 50000):
            uv[i:i + 50000], z[i:i + 50000] = rec.project_to_rgb(xyz[i:i + 50000])
        xyz = xyz.astype(np.float32)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)
        idx = np.nonzero(ok)[0]
        order = idx[np.argsort(-z[idx])]
        self.zimg = np.zeros((H, W), np.float32)
        self.zimg[v[order], u[order]] = z[order]
        self.pimg = np.zeros((H, W, 3), np.float32)  # rect-left xyz of the nearest point per RGB pixel
        self.pimg[v[order], u[order]] = xyz[order]
        self.rec = rec

    def palm_depth(self, mask: np.ndarray):
        """Near-cluster median depth (rgb-frame z, m) of valid depth pixels in mask."""
        zs = self.zimg[mask]
        zs = zs[zs > 0]
        if len(zs) < 5:
            return None, len(zs), None
        zs = np.sort(zs)
        z0 = np.percentile(zs, 10)
        near = zs[zs < z0 + 0.06]  # hand thickness + SGBM noise; drops slab/background behind
        if len(near) < 4:
            return None, len(near), None
        return float(np.median(near)), len(near), float(np.percentile(near, 75) - np.percentile(near, 25)) * 1000

    def surface_gap(self, palm, span, hand_m, p_palm_rect, T_box_rect):
        """Palm height above the surrounding surface, in box z (mm): palm box-z minus the 30th percentile
        box-z of depth points in a ring 1.3..2.2 hand spans around the palm (hand mask excluded; the low
        percentile suppresses the forearm). ~20-40 mm (hand thickness, back of hand is what is seen)
        when the hand rests on the slab; larger when hovering; negative/odd at the slab edge (floor)."""
        H, W = self.zimg.shape
        r_out = int(2.2 * span) + 2
        u0, v0 = int(palm[0]), int(palm[1])
        x0, x1, y0, y1 = max(0, u0 - r_out), min(W, u0 + r_out), max(0, v0 - r_out), min(H, v0 + r_out)
        if x1 <= x0 or y1 <= y0:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - palm[0], yy - palm[1])
        m = (d >= 1.3 * span) & (d <= 2.2 * span) & ~hand_m[y0:y1, x0:x1] & (self.zimg[y0:y1, x0:x1] > 0)
        if m.sum() < 20:
            return None
        P = self.pimg[y0:y1, x0:x1][m]
        zb = P @ T_box_rect[2, :3] + T_box_rect[2, 3]
        zp = p_palm_rect @ T_box_rect[2, :3] + T_box_rect[2, 3]
        return float(zp - np.percentile(zb, 30)) * 1000

    def backproject(self, uv: np.ndarray, z_rgb: float) -> np.ndarray:
        rec = self.rec
        n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(1, 1, 2), rec.K_rgb, rec.dist_rgb).reshape(2)
        p_rgb = np.array([n[0] * z_rgb, n[1] * z_rgb, z_rgb])
        return rec.R_rgb_from_rect.T @ (p_rgb - rec.t_rgb_from_rect)


def hand_mask(shape, h: dict | None, palm: np.ndarray, r: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    if h is not None:
        pts = h["lm"][[0, 1, 2, 5, 9, 13, 17]].astype(np.int32)  # palm polygon (no fingers: thin, noisy)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
    cv2.circle(m, tuple(np.round(palm).astype(int)), int(max(6, r)), 1, -1)
    return m.astype(bool)


# ---------------------------------------------------------------------------------------------- main
def load_box_pose(rec: Recording):
    try:
        sys.path.insert(0, str(REALSIM))
        from track import tray
        p = tray.camera_pose_path(rec)
        if p.exists():
            return tray.load_camera_pose(rec)
    except Exception as e:  # noqa: BLE001
        print("box pose unavailable:", e)
    return None


def track(rec_name: str, overlay: bool = True, force_detect: bool = False, verbose: bool = False) -> list[dict]:
    rdir = detect_raw.find_rec(rec_name)
    short = rec_name if not rec_name.startswith("2026") else rdir.name.split("_", 2)[-1]
    raw = detect_raw.run(short, force=force_detect, verbose=verbose)
    recs = [Recording(rdir, m) for m in DEPTH_METHODS]
    rec = recs[0]
    times = {f["stem"]: f["device_time_s"] for f in rec.export["frames"]}
    t0 = min(times.values())
    cp = load_box_pose(rec)
    if cp is not None:  # measured RGB<->depth extrinsic; the device calib's is ~25 mm off
        T = cp.get("T_rgb_rect_global", cp.get("T_rgb_rect_effective"))
        if T is not None:
            for r in recs:
                r.set_rgb_extrinsic(T)
    box_uv = None
    if cp is not None:  # box rim outline + axes for visual check of the box frame
        from track import tray
        pts = np.array([[0, 0, 0], [tray.BOX_X, 0, 0], [tray.BOX_X, tray.BOX_Y, 0], [0, tray.BOX_Y, 0],
                        [0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]])
        box_uv = tray.project_box_to_rgb(rec, cp, pts)
    out_dir = HERE / short
    (out_dir / "overlay").mkdir(parents=True, exist_ok=True)

    # ---- pass 1: per-frame 2D -----------------------------------------------------------------
    per = []
    prev_torso, prev = None, {}
    for fr in raw["frames"]:
        st = fr["stem"]
        rgb_path = rdir / "rgb" / f"{st}.jpg"
        W, H = 1280, 960
        e = dict(stem=st, frame=int(st), t=times.get(st, np.nan) - t0, hands={}, pose=None, note="")
        per.append(e)
        if fr["mean"] > OVEREXPOSED_MEAN:
            e["note"] = "overexposed"
            continue
        pi = pick_person(fr["poses"], W, H, prev_torso)
        if pi is None:
            e["note"] = "no person"
            continue
        lm = np.asarray(fr["poses"][pi])
        e["pose"], e["pose_i"] = lm, pi
        prev_torso = pose_summary(lm, W, H)["torso"]
        att = attach_hands(fr, pi, lm)
        for side, ix in POSE_IDX.items():
            wr = lm[ix["wr"], :2]
            pv = float(min(lm[ix["wr"], 2], lm[ix["wr"], 3]))
            h = att.get(side)
            if h is not None:
                palm = h["lm"][PALM_IDX].mean(0)
                wrist = h["lm"][0]
                # Tasks HandLandmarker label on these (non-mirrored) images matches the person's side
                # empirically (verified against pose arm identity on booth_16/21 overlays)
                agree = int(h["label"][0] == side)
                conf = float(h["score"]) * (1 - 0.5 * h["gate"])
                e["hands"][side] = dict(palm=palm, wrist=wrist, conf=conf, src="hand_" + h["src"], wvis=pv,
                                        n=palm_normal(h["wlm"], h["label"][0]), h=h, agree=agree,
                                        span=float(np.linalg.norm(h["lm"][0] - h["lm"][9])))
            elif pv > 0.1:  # pose-only fallback; 0.1..0.3 = low visibility (often occluded far hand)
                hp = lm[[ix["ix"], ix["pk"]], :2].mean(0)
                palm = wr + 0.6 * (hp - wr)
                e["hands"][side] = dict(palm=palm, wrist=wr, conf=0.5 * pv, src="pose" if pv > 0.3 else "pose_lowvis", n=None, h=None, agree=-1,
                                        span=float(max(20, 1.5 * np.linalg.norm(hp - wr))))
        # pose often hallucinates an occluded far arm onto the visible near hand: drop a low-visibility
        # pose-only hand that lands on the other hand
        for s1, s2 in (("L", "R"), ("R", "L")):
            h1, h2 = e["hands"].get(s1), e["hands"].get(s2)
            if h1 and h2 and h1["src"] == "pose_lowvis" and \
                    np.linalg.norm(h1["palm"] - h2["palm"]) < max(0.8 * h2["span"], 40):
                del e["hands"][s1]
        # L/R swap check vs previous frame (pose can flip arms in side views)
        if "L" in e["hands"] and "R" in e["hands"] and "L" in prev and "R" in prev:
            a = e["hands"]
            straight = np.linalg.norm(a["L"]["palm"] - prev["L"]) + np.linalg.norm(a["R"]["palm"] - prev["R"])
            swapped = np.linalg.norm(a["L"]["palm"] - prev["R"]) + np.linalg.norm(a["R"]["palm"] - prev["L"])
            votes = sum(x["agree"] for x in a.values() if x["agree"] >= 0)
            nvot = sum(1 for x in a.values() if x["agree"] >= 0)
            if swapped < 0.4 * straight and straight > 120 and (nvot == 0 or votes < nvot):
                a["L"], a["R"] = a["R"], a["L"]
                for s in ("L", "R"):
                    a[s]["src"] += "+swap"
                    if a[s]["h"] is not None:
                        a[s]["agree"] = 1 - a[s]["agree"]
        prev = {s: v["palm"] for s, v in e["hands"].items()}

    # ---- pass 1b: frames where pose failed (head out of frame, blur): track hands from neighbours ---
    track_fallback(per, {fr["stem"]: fr for fr in raw["frames"]}, rdir)

    # ---- pass 2: interpolate short gaps ---------------------------------------------------------
    for side in ("L", "R"):
        have = [i for i, e in enumerate(per) if side in e["hands"]]
        for a, b in zip(have, have[1:]):
            if 1 < b - a <= 3:
                ha, hb = per[a]["hands"][side], per[b]["hands"][side]
                for i in range(a + 1, b):
                    w = (i - a) / (b - a)
                    per[i]["hands"][side] = dict(
                        palm=(1 - w) * ha["palm"] + w * hb["palm"], wrist=(1 - w) * ha["wrist"] + w * hb["wrist"],
                        conf=0.3 * min(ha["conf"], hb["conf"]), src="interp", n=None, h=None, agree=-1,
                        span=(1 - w) * ha["span"] + w * hb["span"])

    # ---- pass 3: 3D -----------------------------------------------------------------------------
    rows = []
    for e in per:
        dl = DepthLookup(recs, e["stem"]) if e["hands"] else None
        for side, hd in sorted(e["hands"].items()):
            r = {k: "" for k in COLS}
            r.update(frame=e["frame"], stem=e["stem"], t_s=round(e["t"], 3), hand=side,
                     u=round(float(hd["palm"][0]), 1), v=round(float(hd["palm"][1]), 1),
                     wrist_u=round(float(hd["wrist"][0]), 1), wrist_v=round(float(hd["wrist"][1]), 1),
                     conf=round(hd["conf"], 3), source=hd["src"], hand_label_agree=hd["agree"], person=0)
            pcam = None
            if dl is not None and dl.ok:
                m = hand_mask(dl.zimg.shape, hd["h"], hd["palm"], 0.35 * hd["span"])
                z, nd, spread = dl.palm_depth(m)
                r["n_depth"] = nd
                r["depth_method"] = dl.method
                if z is not None:
                    pcam = dl.backproject(hd["palm"], z)
                    # reach gate: palm within 1.0 m of the same-side shoulder (3D); rejects depth taken
                    # through a gap onto the background (seen for the occluded far hand)
                    shp = e["pose"][POSE_IDX[side]["sh"], :2] if e["pose"] is not None else None
                    zs = dl.palm_depth(hand_mask(dl.zimg.shape, None, shp, 15))[0] if shp is not None else None
                    if zs is not None and np.linalg.norm(pcam - dl.backproject(shp, zs)) > 1.0:
                        r["source"] += "+depth_rejected"
                        pcam, z = None, None
                if z is not None:
                    r["depth_spread_mm"] = round(spread, 1)
                    g = dl.surface_gap(hd["palm"], hd["span"], m, pcam, cp["T_box_rect"]) if cp else None
                    if g is not None:
                        r["surface_gap_mm"] = round(g, 1)
            r["span_px"] = round(hd["span"], 1)
            if pcam is not None:
                size = hd["span"] * float(pcam[2]) / rec.K_rgb[0, 0]
                r["hand_size_m"] = round(size, 4)
                # false-positive guard: HandLandmarker hallucinates small hands on the fibrous slab texture
                # where pose puts an occluded far arm (booth_02). Real hands here measure 0.045-0.08 m
                # wrist->middle-MCP (foreshortened); fakes ~0.035-0.047 with pose wrist visibility < 0.2.
                if hd["src"].startswith("hand") and hd.get("wvis", 0.0) < 0.3 and size < 0.05:
                    r["source"] += "+suspect"
                    r["conf"] = round(0.3 * hd["conf"], 3)
            if pcam is not None:
                r.update(x_cam=round(pcam[0], 4), y_cam=round(pcam[1], 4), z_cam=round(pcam[2], 4))
                if cp is not None:
                    pb = (cp["T_box_rect"] @ np.r_[pcam, 1])[:3]
                    r.update(x=round(pb[0], 4), y=round(pb[1], 4), z=round(pb[2], 4), frame3d="box")
                else:
                    r.update(x=r["x_cam"], y=r["y_cam"], z=r["z_cam"], frame3d="rect_left")
            if hd["n"] is not None:
                n_rect = rec.R_rgb_from_rect.T @ hd["n"]
                if cp is not None:
                    n_rect = cp["T_box_rect"][:3, :3] @ n_rect
                r.update(nx=round(n_rect[0], 3), ny=round(n_rect[1], 3), nz=round(n_rect[2], 3))
            rows.append(r)

    fix_depth_outliers(rows)
    if overlay:
        for e in per:
            draw_overlay(rdir, e, [r for r in rows if r["stem"] == e["stem"]], out_dir / "overlay", box_uv)

    with open(out_dir / "hands.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "frames_meta.json").write_text(json.dumps(
        [dict(stem=e["stem"], note=e["note"], has_pose=e["pose"] is not None) for e in per]))
    return rows


def fix_depth_outliers(rows: list[dict], jump_m: float = 0.15, still_px: float = 25.0):
    """Single-frame 3D spikes (depth window caught the floor/background at a slab edge, or the arm):
    if a row's 3D is > jump_m from both temporal neighbours (same hand, frames +-1) which agree with each
    other, while the palm pixel barely moved, replace its 3D with the neighbours' mean (+depth_fixed)."""
    keys = ("x", "y", "z", "x_cam", "y_cam", "z_cam")
    for side in ("L", "R"):
        rr = {int(r["frame"]): r for r in rows if r["hand"] == side and r["z_cam"] != ""}
        for f, r in rr.items():
            a, b = rr.get(f - 1), rr.get(f + 1)
            if a is None or b is None:
                continue
            P = lambda q: np.array([float(q[k]) for k in ("x", "y", "z")])  # noqa: E731
            U = lambda q: np.array([float(q["u"]), float(q["v"])])  # noqa: E731
            if np.linalg.norm(P(a) - P(b)) > jump_m or np.linalg.norm(U(a) - U(b)) > 2 * still_px:
                continue
            if min(np.linalg.norm(P(r) - P(a)), np.linalg.norm(P(r) - P(b))) > jump_m and \
                    np.linalg.norm(U(r) - (U(a) + U(b)) / 2) < still_px:
                for k in keys:
                    r[k] = round((float(a[k]) + float(b[k])) / 2, 4)
                r["source"] += "+depth_fixed"
                r["surface_gap_mm"] = ""


def draw_overlay(rdir: Path, e: dict, rows: list[dict], odir: Path, box_uv=None):
    img = cv2.imread(str(rdir / "rgb" / f"{e['stem']}.jpg"))
    if box_uv is not None:
        b = np.round(box_uv).astype(int)
        cv2.polylines(img, [b[:4].reshape(-1, 1, 2)], True, (255, 255, 255), 1)
        for k, col, name in ((4, (0, 0, 255), "x"), (5, (0, 255, 0), "y"), (6, (255, 0, 0), "z")):
            cv2.arrowedLine(img, tuple(b[0]), tuple(b[k]), col, 2)
            cv2.putText(img, name, tuple(b[k]), 0, 0.8, col, 2)
    if e["pose"] is not None:
        lm = e["pose"]
        for a, b in POSE_E:
            cv2.line(img, tuple(lm[a, :2].astype(int)), tuple(lm[b, :2].astype(int)), (0, 220, 220), 2)
    for side, hd in e["hands"].items():
        col = (60, 60, 255) if side == "L" else (255, 140, 40)
        if hd["h"] is not None:
            p = hd["h"]["lm"].astype(int)
            for a, b in HAND_E:
                cv2.line(img, tuple(p[a]), tuple(p[b]), (80, 255, 80), 2)
        c = tuple(np.round(hd["palm"]).astype(int))
        cv2.circle(img, tuple(np.round(hd["wrist"]).astype(int)), 6, col, 2)
        cv2.circle(img, c, 11, col, -1 if hd["src"].startswith("hand") else 3)
        r = next((r for r in rows if r["hand"] == side), None)
        txt = f"{side} {hd['src']} {hd['conf']:.2f}"
        if r and r["z_cam"] != "":
            txt += f" z{float(r['z_cam']):.2f}"
            if r["frame3d"] == "box":
                txt += f" box({float(r['x']):.2f},{float(r['y']):.2f},{float(r['z']):.2f})"
        cv2.putText(img, txt, (c[0] + 14, c[1] + (-14 if side == "L" else 26)), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(img, txt, (c[0] + 14, c[1] + (-14 if side == "L" else 26)), 0, 0.7, col, 2)
    cv2.putText(img, f"{e['stem']} t={e['t']:.2f}s {e['note']}", (15, 35), 0, 1.0, (0, 0, 255), 3)
    cv2.imwrite(str(odir / f"{e['stem']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def summary(rows: list[dict], n_frames: int) -> dict:
    s = {"frames": n_frames}
    for side in "LR":
        rr = [r for r in rows if r["hand"] == side]
        s[side] = {k: sum(1 for r in rr if r["source"].split("+")[0] == k) for k in ("hand_crop", "hand_full", "hand_track", "pose", "pose_lowvis", "interp")}
        s[side]["with3d"] = sum(1 for r in rr if r["z_cam"] != "")
        s[side]["suspect"] = sum(1 for r in rr if "suspect" in r["source"])
        s[side]["depth_rejected"] = sum(1 for r in rr if "depth_rejected" in r["source"])
        s[side]["depth_fixed"] = sum(1 for r in rr if "depth_fixed" in r["source"])
        ag = [r["hand_label_agree"] for r in rr if r["hand_label_agree"] in (0, 1)]
        s[side]["label_agree"] = round(float(np.mean(ag)), 2) if ag else None
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("recs", nargs="+")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--force-detect", action="store_true")
    a = ap.parse_args()
    for r in a.recs:
        rows = track(r, overlay=not a.no_overlay, force_detect=a.force_detect)
        n = len(json.loads((HERE / r / "frames_meta.json").read_text()))
        print(r, json.dumps(summary(rows, n)))
