"""Raw detector runs (cached) for evaluation: pose heavy (num_poses=3), hand landmarker full-frame,
hand landmarker on wrist-centred upscaled crops.  Output: handtrack/<rec>/raw.json

    python handtrack/detect_raw.py booth_16 booth_21 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parent
PAIRS = ROOT.parent / "out" / "pairs"
MODELS = ROOT / "models"


def find_rec(name: str) -> Path:
    c = sorted(p for p in PAIRS.iterdir() if p.name.endswith(name) or p.name == name)
    if not c:
        raise FileNotFoundError(name)
    return c[0]


def mk_pose(mode=vision.RunningMode.IMAGE, n=3):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "pose_landmarker_heavy.task")),
        running_mode=mode, num_poses=n, min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3, min_tracking_confidence=0.3))


def mk_hand(n=2):
    return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")),
        running_mode=vision.RunningMode.IMAGE, num_hands=n, min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2, min_tracking_confidence=0.2))


def mpimg(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))


def hands_out(res, x0=0., y0=0., s=1.):
    out = []
    for lm, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
        out.append({"lm": [[x0 + p.x * s[0], y0 + p.y * s[1]] for p in lm],
                    "wlm": [[p.x, p.y, p.z] for p in wl],
                    "label": hd[0].category_name, "score": float(hd[0].score)})
    return out


CASCADE = [(0.9, 0), (1.4, 0), (1.4, 180), (1.4, 90), (0.9, 90)]
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _unrot(p: np.ndarray, rot: int, S: float) -> np.ndarray:
    """rotated-crop coords -> unrotated crop coords (pixels if S>0, centred vectors if S==0)."""
    x, y = p[:, 0], p[:, 1]
    if rot == 90:
        q = np.stack([y, S - x], 1)
    elif rot == 180:
        q = np.stack([S - x, S - y], 1)
    elif rot == 270:
        q = np.stack([S - y, x], 1)
    else:
        q = p[:, :2].copy()
    return q


def crop_detect(hand, img, c, half, rot=0, S=384):
    """HandLandmarker on a square crop (centre c, half-size half) upscaled to S and rotated by rot deg;
    landmarks returned in full-image pixels, world landmarks rotated back to the image orientation."""
    pad = 800
    x0, y0 = int(c[0] - half), int(c[1] - half)
    n = int(2 * half)
    P = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    cr = P[y0 + pad:y0 + pad + n, x0 + pad:x0 + pad + n]
    if cr.shape[0] < 8 or cr.shape[1] < 8:
        return []
    cr = cv2.resize(cr, (S, S), interpolation=cv2.INTER_CUBIC)
    if rot:
        cr = cv2.rotate(cr, _ROT[rot])
    res = hand.detect(mpimg(cr))
    out = []
    for lm, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
        p = _unrot(np.array([[q.x * S, q.y * S] for q in lm]), rot, S) * (n / S) + [x0, y0]
        w = np.array([[q.x, q.y, q.z] for q in wl])
        w[:, :2] = _unrot(w, rot, 0)
        out.append({"lm": p.tolist(), "wlm": w.tolist(), "label": hd[0].category_name, "score": float(hd[0].score)})
    return out


def run(rec: str, force: bool = False, verbose: bool = True) -> dict:
    out = ROOT / rec
    if (out / "raw.json").exists() and not force:
        r = json.loads((out / "raw.json").read_text())
        if r.get("version") == 3:
            return r
    d = find_rec(rec)
    stems = [f["stem"] for f in json.loads((d / "export.json").read_text())["frames"]]
    pose, hand = mk_pose(), mk_hand()
    frames = []
    for st in stems:
        p = d / "rgb" / f"{st}.jpg"
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        H, W = img.shape[:2]
        fr = {"stem": st, "mean": float(img.mean())}
        pr = pose.detect(mpimg(img))
        fr["poses"] = [[[q.x * W, q.y * H, q.visibility, q.presence] for q in lm] for lm in pr.pose_landmarks]
        fr["poses_world"] = [[[q.x, q.y, q.z] for q in lm] for lm in pr.pose_world_landmarks]
        fr["hands_full"] = hands_out(hand.detect(mpimg(img)), 0, 0, (W, H))
        # crops around every pose's wrists; cascade of crop variants when the primary crop finds no hand
        # whose wrist is near the pose wrist (exp_crops.py: larger crop + rotations recover ~40 % of misses)
        crops = []
        for pi, lm in enumerate(fr["poses"]):
            lm = np.array(lm)
            sh = np.linalg.norm(lm[11, :2] - lm[12, :2])
            for side, (el, wr, ix) in {"L": (13, 15, 19), "R": (14, 16, 20)}.items():
                c = lm[wr, :2] + 0.4 * (lm[ix, :2] - lm[wr, :2])  # toward hand
                fa = max(30.0, float(np.linalg.norm(lm[wr, :2] - lm[el, :2])))
                for vi, (scale, rot) in enumerate(CASCADE):
                    half = max(60, scale * (max(sh, fa) if vi == 0 else fa))
                    hs = crop_detect(hand, img, c, half, rot)
                    crops.append({"pose": pi, "side": side, "variant": [scale, rot], "hands": hs})
                    if any(np.linalg.norm(np.array(h["lm"][0]) - lm[wr, :2]) < 0.7 * fa for h in hs):
                        break
        fr["hands_crop"] = crops
        frames.append(fr)
        if verbose: print(rec, st, len(fr["poses"]), len(fr["hands_full"]), sum(len(c["hands"]) for c in crops), flush=True)
    pose.close()
    hand.close()
    out.mkdir(exist_ok=True)
    r = {"rec": d.name, "version": 3, "frames": frames}
    (out / "raw.json").write_text(json.dumps(r))
    return r


if __name__ == "__main__":
    for r in sys.argv[1:]:
        run(r, force=True)
