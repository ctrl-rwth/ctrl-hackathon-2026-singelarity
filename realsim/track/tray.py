"""Tray (wall mock-up box) frame calibration and slab tracking for the GM461 booth recordings.

Box frame (deployment/config/tags_box.json): origin = outer top corner near-left, +x along the near long
side (0..1.31 m), +y away from the near side (0..0.6175 m), +z up, z = 0 = rim top.
Cavity x 0.05..1.26, y 0.05..0.5675, floor z = -0.116.

    import sys; sys.path.insert(0, "realsim")          # so `stereo` and `track` import
    from track import tray
    rec = tray.open_rec("booth_21")                     # stereo.depth_io.Recording (FoundationStereo; method="sgbm" fallback)
    cp = tray.load_camera_pose(rec)                     # dict with 4x4 numpy T_box_rgb, T_box_rect, ...
    p_box = tray.to_box(cp, p_rect)                     # Nx3 rect-left (depth frame) points -> box frame
    p_box = tray.to_box(cp, p_rgb, frame="rgb")         # Nx3 RGB-camera points -> box frame
    xyz, uv = tray.depth_points_box(rec, "000020")      # depth points in box frame + their rect-left pixels
    st = tray.slab_state(rec, "000020")                 # dict: along_cm, across_cm, yaw_deg, heights, gaps, ...

Camera pose: ArUco tags in the RGB image (12-coef distortion handled by cv2), one joint PnP over all
good frames (camera is static within a recording), then T_box_rect = T_box_rgb @ T_rgb_rect with the
device extrinsic (calib T_left_to_rgb, mm) and the left rectification rotation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REALSIM = HERE.parent
if str(REALSIM) not in sys.path:
    sys.path.insert(0, str(REALSIM))
from stereo.depth_io import Recording  # noqa: E402

PAIRS = REALSIM / "out" / "pairs"
METHOD = "fs_23-51-11_hiera"   # FoundationStereo depth (fallback: "sgbm")
TRACK = HERE

# ---- box geometry -------------------------------------------------------------------------------
BOX_X, BOX_Y = 1.31, 0.6175
RIM = 0.05
CAV_X0, CAV_X1 = 0.05, 1.26
CAV_Y0, CAV_Y1 = 0.05, 0.5675
FLOOR_Z = -0.116
BOX_H = 0.128
SLAB_L, SLAB_W = CAV_X1 - CAV_X0, CAV_Y1 - CAV_Y0  # 1.21 x 0.5175


# ---- tags ---------------------------------------------------------------------------------------
def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def tag_corners_box(layout_path: Path = HERE / "tags_box.json") -> dict[int, np.ndarray]:
    """id -> (4,3) corner positions in box frame, OpenCV corner order (as deployment/g1/aruco.py:
    orientation Rz(yaw) @ Rx(roll) @ Rz(spin), local corners [-s,s],[s,s],[s,-s],[-s,-s])."""
    cfg = json.loads(Path(layout_path).read_text())
    size0 = float(cfg["size_m"])
    out = {}
    for k, v in cfg["tags"].items():
        if k.startswith("_"):
            continue
        x, y, z, yaw = v[:4]
        size = float(v[4]) if len(v) > 4 and v[4] is not None else size0
        roll = math.radians(v[5]) if len(v) > 5 else 0.0
        spin = math.radians(v[6]) if len(v) > 6 and v[6] is not None else 0.0
        R = _Rz(math.radians(yaw)) @ _Rx(roll) @ _Rz(spin)
        s = size / 2
        loc = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
        out[int(k)] = loc @ R.T + np.array([x, y, z])
    return out


TAGS = tag_corners_box()
_DET = None


def _detector():
    global _DET
    if _DET is None:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _DET = cv2.aruco.ArucoDetector(d, p)
    return _DET


def detect_tags(bgr: np.ndarray) -> dict[int, np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    corners, ids, _ = _detector().detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(corners, ids.ravel()) if int(i) in TAGS}


# ---- helpers ------------------------------------------------------------------------------------
def T44(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = np.ravel(t)
    return M


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return T44(R.T, -R.T @ t)


def apply(T, p):
    p = np.asarray(p, dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]


def find_rec_dir(name: str) -> Path:
    p = Path(name)
    if (p / "K.txt").is_file():
        return p
    hits = sorted(PAIRS.glob(f"*{name}"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: {len(hits)} matches under {PAIRS}")
    return hits[0]


def open_rec(name: str | Path | Recording, method: str = METHOD) -> Recording:
    if isinstance(name, Recording):
        return name
    return Recording(find_rec_dir(str(name)), method=method)


def rec_short(rec: Recording) -> str:
    return rec.dir.name.split("_", 2)[-1]  # e.g. booth_21


def T_rgb_from_rect(rec: Recording) -> np.ndarray:
    return T44(rec.R_rgb_from_rect, rec.t_rgb_from_rect)


# ---- camera pose --------------------------------------------------------------------------------
def _pnp(obj, img, K, dist, rvec=None, tvec=None):
    if rvec is None:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvec.copy(), tvec.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    return (rvec, tvec) if ok else None


def _reproj(obj, img, rvec, tvec, K, dist):
    pr, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return np.linalg.norm(pr.reshape(-1, 2) - img, axis=1)


def solve_camera_pose(rec: Recording, max_frame_err_px: float = 2.0, verbose: bool = True) -> dict:
    """Joint multi-tag PnP over all frames -> T_box_rgb, T_box_rect + diagnostics."""
    K, dist = rec.K_rgb, rec.dist_rgb
    per = []  # (stem, {id: corners})
    for f in rec.export["frames"]:
        img = rec.rgb(f["stem"])
        if img is None:
            continue
        dets = detect_tags(img)
        if dets:
            per.append((f["stem"], dets))
    if not per:
        raise RuntimeError(f"{rec.dir.name}: no ArUco tags detected in any frame")
    # per-frame pose (needs >= 2 tags or one big tag) -> used to reject bad detections
    frame_rows = []
    for stem, dets in per:
        obj = np.concatenate([TAGS[i] for i in dets]).astype(np.float64)
        im = np.concatenate([dets[i] for i in dets])
        r = _pnp(obj, im, K, dist)
        if r is None:
            continue
        e = _reproj(obj, im, *r, K, dist)
        frame_rows.append(dict(stem=stem, ids=sorted(dets), rvec=r[0].ravel(), tvec=r[1].ravel(),
                               err_px=float(np.sqrt(np.mean(e ** 2)))))
    # robust centre: median camera position over frames with >= 3 tags (or all)
    good = [r for r in frame_rows if len(r["ids"]) >= 3] or frame_rows
    C = np.array([-cv2.Rodrigues(r["rvec"])[0].T @ r["tvec"] for r in good])
    Cmed = np.median(C, 0)
    # joint solve: stack all tag observations that agree with the median within tolerance
    seed = good[int(np.argmin(np.linalg.norm(C - Cmed, axis=1)))]
    rvec, tvec = seed["rvec"].reshape(3, 1), seed["tvec"].reshape(3, 1)
    obs = [(stem, i, dets[i]) for stem, dets in per for i in dets]
    for it in range(3):
        keep = []
        for stem, i, c in obs:
            e = _reproj(TAGS[i], c, rvec, tvec, K, dist)
            if np.sqrt(np.mean(e ** 2)) < (8.0 if it == 0 else max_frame_err_px * 1.5):
                keep.append((stem, i, c))
        obj = np.concatenate([TAGS[i] for _, i, _ in keep])
        im = np.concatenate([c for _, _, c in keep])
        rvec, tvec = _pnp(obj, im, K, dist, rvec, tvec)
    e = _reproj(obj, im, rvec, tvec, K, dist)
    per_tag = {}
    for k, (stem, i, c) in enumerate(keep):
        per_tag.setdefault(i, []).append(float(np.sqrt(np.mean(e[4 * k:4 * k + 4] ** 2))))
    R, _ = cv2.Rodrigues(rvec)
    T_rgb_box = T44(R, tvec)
    T_box_rgb = inv(T_rgb_box)
    T_box_rect = T_box_rgb @ T_rgb_from_rect(rec)
    # per-frame spread of camera centre (box frame)
    Cs = np.array([apply(np.eye(4), -cv2.Rodrigues(r["rvec"])[0].T @ r["tvec"]) for r in good])
    out = dict(
        recording=rec.dir.name,
        method="aruco_joint_pnp_rgb",
        T_box_rgb=T_box_rgb.tolist(),
        T_box_rect=T_box_rect.tolist(),
        T_rgb_rect=T_rgb_from_rect(rec).tolist(),
        camera_center_box_m=T_box_rgb[:3, 3].round(4).tolist(),
        n_frames_with_tags=len(per),
        n_observations_used=len(keep),
        n_observations_total=len(obs),
        reproj_rms_px=float(np.sqrt(np.mean(e ** 2))),
        reproj_p95_px=float(np.percentile(e, 95)),
        reproj_rms_px_per_tag={str(k): round(float(np.sqrt(np.mean(np.square(v)))), 3) for k, v in sorted(per_tag.items())},
        n_obs_per_tag={str(k): len(v) for k, v in sorted(per_tag.items())},
        per_frame_center_spread_mm=(np.std(Cs, 0) * 1000).round(1).tolist(),
        per_frame_median_err_px=float(np.median([r["err_px"] for r in good])),
    )
    if verbose:
        print(f"{rec_short(rec)}: tags in {len(per)} frames, {len(keep)}/{len(obs)} obs, "
              f"rms {out['reproj_rms_px']:.2f} px, per tag {out['reproj_rms_px_per_tag']}, "
              f"cam {out['camera_center_box_m']}, frame spread {out['per_frame_center_spread_mm']} mm")
    return out


def _pose_from_json(d: dict) -> dict:
    d = dict(d)
    for k in ("T_box_rgb", "T_box_rect", "T_rgb_rect", "T_box_rect_aruco", "T_rgb_rect_effective",
              "T_rgb_rect_global", "T_box_rgb_from_depth"):
        if k in d and d[k] is not None:
            d[k] = np.array(d[k], dtype=np.float64)
    return d


def camera_pose_path(rec) -> Path:
    return TRACK / rec_short(open_rec(rec)) / "camera_pose.json"


def load_camera_pose(rec) -> dict:
    """camera_pose.json as a dict with numpy 4x4 T_box_rgb / T_box_rect (p_box = T @ p_cam)."""
    rec = open_rec(rec)
    return _pose_from_json(json.loads(camera_pose_path(rec).read_text()))


def to_box(cp: dict, pts: np.ndarray, frame: str = "rect") -> np.ndarray:
    """Nx3 points in the rect-left depth frame ('rect') or the RGB camera frame ('rgb') -> box frame."""
    return apply(cp["T_box_rect"] if frame == "rect" else cp["T_box_rgb"], pts)


def project_box_to_rgb(rec: Recording, cp: dict, pts_box: np.ndarray) -> np.ndarray:
    p = apply(inv(cp["T_box_rgb"]), pts_box)
    uv, _ = cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), rec.K_rgb, rec.dist_rgb)
    uv = uv.reshape(-1, 2)
    uv[p[:, 2] <= 0.01] = np.nan
    return uv


# ---- depth in box frame -------------------------------------------------------------------------
def depth_points_box(rec, stem: str, cp: dict | None = None, zmax: float = 4.0):
    """(Nx3 points in box frame, Nx2 rect-left pixel (u, v)) for one frame."""
    rec = open_rec(rec)
    cp = cp or load_camera_pose(rec)
    xyz, uv = rec.points(stem, zmax=zmax, return_pixels=True)
    return to_box(cp, xyz), uv


# ---- depth refinement of the depth-frame pose ---------------------------------------------------
# Planes of the box model visible from the end-on camera: (name, normal n, offset d with n.p = d,
# region test on the in-plane coordinates).
def _plane_masks(p, tol):
    x, y, z = p.T
    rim_xy = (((x > 0.005) & (x < 0.045)) | ((x > 1.265) & (x < 1.305))) & (y > 0.005) & (y < 0.6125) | \
             (((y > 0.005) & (y < 0.045)) | ((y > 0.5725) & (y < 0.6125))) & (x > 0.005) & (x < 1.305)
    return {
        "rim_top": (np.array([0, 0, 1.0]), 0.0, rim_xy & (np.abs(z) < tol)),
        "end_face": (np.array([1.0, 0, 0]), BOX_X, (y > 0.02) & (y < 0.6) & (z < -0.012) & (z > -0.118) & (np.abs(x - BOX_X) < tol)),
        "near_face": (np.array([0, -1.0, 0]), 0.0, (x > 0.25) & (x < 1.29) & (z < -0.012) & (z > -0.118) & (np.abs(y) < tol)),
    }


def plane_residuals(p_box: np.ndarray, tol: float = 0.012) -> dict:
    """Signed residual stats (mm) of depth points against the visible box planes."""
    out = {}
    for name, (n, d, m) in _plane_masks(p_box, tol).items():
        r = p_box[m] @ n - d
        out[name] = dict(n=int(m.sum()), median_mm=round(float(np.median(r)) * 1000, 2) if m.sum() else None,
                         mad_mm=round(float(np.median(np.abs(r - np.median(r)))) * 1000, 2) if m.sum() else None)
    return out


def refine_T_box_rect(rec, T0: np.ndarray, stems: list[str], iters: int = 30, verbose: bool = False):
    """Point-to-plane fit of depth points (several frames) to rim top / end face / near face, starting
    at T0. Returns refined T_box_rect. Region masks are re-evaluated with a shrinking tolerance."""
    rec = open_rec(rec)
    P = np.concatenate([rec.points(s, zmax=3.0)[::3] for s in stems])
    T = T0.copy()
    for it in range(iters):
        tol = max(0.06 * (0.8 ** it), 0.008)
        p = apply(T, P)
        A, b, w = [], [], []
        for name, (n, d, m) in _plane_masks(p, tol).items():
            if m.sum() < 200:
                continue
            q = p[m]
            r = q @ n - d
            # balance planes: each plane gets equal total weight
            ww = np.full(len(q), 1.0 / np.sqrt(len(q)))
            hub = 0.004
            ww *= np.where(np.abs(r) < hub, 1.0, hub / np.abs(r))
            A.append(np.c_[np.cross(q, n), np.tile(n, (len(q), 1))])
            b.append(-r)
            w.append(ww)
        A, b, w = np.concatenate(A), np.concatenate(b), np.concatenate(w)
        x, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        dR = cv2.Rodrigues(x[:3])[0]
        T = T44(dR, x[3:]) @ T
        if verbose:
            print(it, f"tol {tol*1000:.0f} mm", np.round(x * [57.3, 57.3, 57.3, 1000, 1000, 1000], 2))
    return T


def pose_delta(Ta, Tb) -> tuple[float, float]:
    """(rotation deg, translation mm) of Ta^-1 Tb."""
    D = inv(Ta) @ Tb
    ang = math.degrees(math.acos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
    return ang, float(np.linalg.norm(D[:3, 3]) * 1000)


def calibrate(rec, n_frames: int = 8, verbose: bool = True) -> dict:
    """ArUco pose + depth plane refinement -> writes track/<rec>/camera_pose.json and returns it.

    T_box_rgb  : from ArUco (RGB image, joint PnP).
    T_box_rect : depth frame -> box, refined by fitting depth to rim top / end face / near face,
                 initialised with T_box_rgb @ T_rgb_rect(calib). Use this one for depth points.
    T_rgb_rect_effective = inv(T_box_rgb) @ T_box_rect: the rect->RGB extrinsic implied by both,
                 use it (not depth_io.project_to_rgb) to colour depth points from the RGB image.
    """
    rec = open_rec(rec)
    cp = solve_camera_pose(rec, verbose=verbose)
    T_box_rgb = np.array(cp["T_box_rgb"])
    T0 = np.array(cp["T_box_rect"])
    fr = [f["stem"] for f in rec.frames()]
    if not fr:
        raise RuntimeError(f"{rec.dir.name}: no depth; run stereo/run_stereo.py --backend sgbm first")
    stems = fr[2::max(1, (len(fr) - 2) // n_frames)][:n_frames]
    T = refine_T_box_rect(rec, T0, stems)
    before = [plane_residuals(apply(T0, rec.points(s, zmax=3.0)), 0.04) for s in stems]
    after = [plane_residuals(apply(T, rec.points(s, zmax=3.0)), 0.012) for s in stems]

    def agg(rows):
        o = {}
        for k in rows[0]:
            med = [r[k]["median_mm"] for r in rows if r[k]["median_mm"] is not None]
            mad = [r[k]["mad_mm"] for r in rows if r[k]["mad_mm"] is not None]
            o[k] = dict(median_mm=round(float(np.median(med)), 2) if med else None,
                        frame_spread_mm=round(float(np.std(med)), 2) if med else None,
                        mad_mm=round(float(np.median(mad)), 2) if mad else None,
                        n_per_frame=int(np.median([r[k]["n"] for r in rows])))
        return o
    rot, tr = pose_delta(T0, T)
    cp.update(
        method="aruco_joint_pnp_rgb + depth_plane_refine(rect)",
        T_box_rect_aruco=T0.tolist(),
        T_box_rect=T.tolist(),
        T_rgb_rect_effective=(inv(T_box_rgb) @ T).tolist(),
        depth_method=rec.method,
        refine_frames=stems,
        refine_delta_deg_mm=[round(rot, 3), round(tr, 2)],
        plane_residuals_aruco_chain=agg(before),
        plane_residuals_refined=agg(after),
    )
    out = camera_pose_path(rec)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cp, indent=1))
    if verbose:
        print(f"  refine delta {rot:.2f} deg {tr:.1f} mm; residuals chain {agg(before)}\n  refined {agg(after)}")
    return _pose_from_json(cp)


# ---- slab tracking ------------------------------------------------------------------------------
CELL = 0.01
GX0, GX1, GY0, GY1 = -0.30, 1.55, -0.30, 1.05   # height-map extent (box frame, m)
NX, NY = int(round((GX1 - GX0) / CELL)), int(round((GY1 - GY0) / CELL))
_gx = GX0 + CELL * (np.arange(NX) + 0.5)
_gy = GY0 + CELL * (np.arange(NY) + 0.5)
GXX, GYY = np.meshgrid(_gx, _gy)                  # [iy, ix]
IN_BOX = (GXX > 0) & (GXX < BOX_X) & (GYY > 0) & (GYY < BOX_Y)
IN_CAV = (GXX > CAV_X0) & (GXX < CAV_X1) & (GYY > CAV_Y0) & (GYY < CAV_Y1)
IN_RIM = IN_BOX & ~IN_CAV

UNKNOWN, OTHER, SLAB, HAND, FLOOR, RIMTOP = -1, 0, 1, 2, 3, 4
ZMAX_SLAB = 0.30          # slab top never above this (m above rim)
MIN_SLAB_CELLS = 1500   # 1 cm cells of slab top over the box footprint (full slab top ~ 6260)
HAND_ABOVE = 0.035        # cells this far above the slab plane = hand / arm
DEEP_BELOW = 0.035        # cells this far below the slab plane = gap / floor


def height_map(p_box: np.ndarray, pct: float = 90) -> tuple[np.ndarray, np.ndarray]:
    """1 cm top-surface height map (m, NaN = no data) and per-cell point count."""
    x, y, z = p_box.T
    m = (x > GX0) & (x < GX1) & (y > GY0) & (y < GY1) & (z > -0.5) & (z < 1.0)
    ix = ((x[m] - GX0) / CELL).astype(int)
    iy = ((y[m] - GY0) / CELL).astype(int)
    z = z[m]
    lin = iy * NX + ix
    order = np.lexsort((z, lin))
    lin, z = lin[order], z[order]
    starts = np.r_[0, np.nonzero(np.diff(lin))[0] + 1]
    counts = np.diff(np.r_[starts, len(lin)])
    # percentile within each cell (top surface, robust to a few spikes)
    k = starts + np.minimum(counts - 1, np.floor(counts * pct / 100).astype(int))
    H = np.full(NX * NY, np.nan)
    C = np.zeros(NX * NY, int)
    H[lin[starts]] = z[k]
    C[lin[starts]] = counts
    H, C = H.reshape(NY, NX), C.reshape(NY, NX)
    H[C < 2] = np.nan
    return H, C


def _fit_plane(x, y, z, w=None):
    A = np.c_[np.ones_like(x), x - 0.655, y - 0.309]
    if w is None:
        w = np.ones_like(x)
    c, *_ = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)
    return c


def _plane_z(c, x, y):
    return c[0] + c[1] * (np.asarray(x) - 0.655) + c[2] * (np.asarray(y) - 0.309)


def _ransac_plane(x, y, z, tol=0.025, n_iter=300, rng=None):
    rng = rng or np.random.default_rng(0)
    best, best_n = None, -1
    N = len(x)
    for _ in range(n_iter):
        i = rng.choice(N, 3, replace=False)
        try:
            c = np.linalg.solve(np.c_[np.ones(3), x[i] - 0.655, y[i] - 0.309], z[i])
        except np.linalg.LinAlgError:
            continue
        if np.hypot(c[1], c[2]) > 0.6:  # > ~31 deg tilt: not a slab top
            continue
        n = int((np.abs(_plane_z(c, x, y) - z) < tol).sum())
        if n > best_n:
            best, best_n = c, n
    inl = np.abs(_plane_z(best, x, y) - z) < tol
    for _ in range(3):
        best = _fit_plane(x[inl], y[inl], z[inl])
        inl = np.abs(_plane_z(best, x, y) - z) < tol
    return best, inl


def _rect_inside(cx, cy, yaw, L, W, X, Y):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = X - cx, Y - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(u) <= L / 2) & (np.abs(v) <= W / 2)


def _fit_rect(lab, L, W, init, forbid=None):
    """Pattern search of (cx, cy, yaw) minimising slab cells outside + non-slab cells inside the
    L x W rectangle; UNKNOWN / HAND cells are free."""
    sl = lab == SLAB
    ot = (lab == OTHER) | (lab == FLOOR) | (lab == RIMTOP)
    if forbid is not None:  # physically impossible cells (slab top below rim height over the rim)
        ot = ot | forbid
    Xs, Ys = GXX[sl], GYY[sl]
    Xo, Yo = GXX[ot], GYY[ot]

    def cost(p):
        return (~_rect_inside(*p, L, W, Xs, Ys)).sum() + _rect_inside(*p, L, W, Xo, Yo).sum()
    p = np.array(init, dtype=float)
    cbest = cost(p)
    for step_xy, step_yaw in [(0.04, math.radians(4)), (0.02, math.radians(2)), (0.01, math.radians(1)),
                              (0.005, math.radians(0.5)), (0.0025, math.radians(0.25))]:
        improved = True
        while improved:
            improved = False
            for d in ([step_xy, 0, 0], [-step_xy, 0, 0], [0, step_xy, 0], [0, -step_xy, 0],
                      [0, 0, step_yaw], [0, 0, -step_yaw]):
                q = p + d
                cq = cost(q)
                if cq < cbest:
                    p, cbest, improved = q, cq, True
    return p, int(cbest), int(sl.sum())


def _gap_cm(lab, H, c_plane, side: str, x_lo: float, x_hi: float, return_cols: bool = False):
    """Visible gap between the inner rim wall and the slab along one long rail: per x column, walk
    from the wall inward counting deep cells (FLOOR) until the first SLAB cell. Unknown cells between
    deep cells are bridged (counted); a column is only read when it reaches a SLAB cell and starts
    with a FLOOR or SLAB cell (not hidden by an arm). Median over readable columns.
    Returns (gap cm, number of columns used)."""
    cols = np.nonzero((_gx > max(x_lo, CAV_X0) + 0.03) & (_gx < min(x_hi, CAV_X1) - 0.03))[0]
    if side == "near":
        rows = np.nonzero((_gy > CAV_Y0) & (_gy < CAV_Y1))[0]
    else:
        rows = np.nonzero((_gy > CAV_Y0) & (_gy < CAV_Y1))[0][::-1]
    g = []
    for ix in cols:
        seq = lab[rows, ix]
        if seq[0] not in (FLOOR, SLAB):
            continue
        n, pend, ok = 0, 0, False
        for l in seq:
            if l == FLOOR:
                n += 1 + pend
                pend = 0
            elif l == SLAB:
                ok = True
                break
            elif l == UNKNOWN and n > 0 and pend < 4:
                pend += 1
            else:
                break
        if ok:
            g.append(n)
    if return_cols:
        return g
    return (float(np.median(g)) if len(g) >= 5 else float("nan")), len(g)


WOOL_H = (12, 26)      # OpenCV hue (0..180) of the mineral-wool slab in these RGB images
WOOL_S_MIN = 75        # sleeves (pale fleece) and the timber rim are far less saturated
NOTWOOL_S = 55         # measured: wool cells sat 5-95% = 71..163, hue 14.6..20.5; sleeve sat ~35
NOTWOOL_H = (10, 30)


def cell_color(rec, cp, stem, xyz_rect, p_box):
    """Per-cell mean hue / saturation from the RGB image (points projected with the effective
    rect->RGB extrinsic). NaN where no point projects into the image."""
    img = rec.rgb(stem)
    Hue = np.full((NY, NX), np.nan)
    Sat = np.full((NY, NX), np.nan)
    if img is None:
        return Hue, Sat
    T = cp.get("T_rgb_rect_effective")
    T = T if T is not None else cp["T_rgb_rect"]
    q = apply(T, xyz_rect)
    uv, _ = cv2.projectPoints(q.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), rec.K_rgb, rec.dist_rgb)
    uv = np.round(uv.reshape(-1, 2)).astype(int)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ix = np.floor((p_box[:, 0] - GX0) / CELL).astype(int)
    iy = np.floor((p_box[:, 1] - GY0) / CELL).astype(int)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0]) & \
         (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (q[:, 2] > 0)
    lin = iy[ok] * NX + ix[ok]
    c = hsv[uv[ok, 1], uv[ok, 0]].astype(np.float64)
    n = np.bincount(lin, minlength=NX * NY)
    with np.errstate(invalid="ignore", divide="ignore"):
        Hue = (np.bincount(lin, c[:, 0], NX * NY) / n).reshape(NY, NX)
        Sat = (np.bincount(lin, c[:, 1], NX * NY) / n).reshape(NY, NX)
    return Hue, Sat


def slab_state(rec, stem: str, cp: dict | None = None, return_maps: bool = False) -> dict:
    """Slab top-surface state for one frame (box frame; cm / deg).

    along_cm / across_cm : centre of the fitted 1.21 x 0.5175 top rectangle (top-view, box x / y)
    yaw_deg              : rectangle long axis vs box +x
    top_mean_cm/top_max  : mean / 95th pct height of visible slab-top cells above the rim (z=0)
    near_edge_cm/far_edge_cm : slab-top plane height at the near (low y) / far long edge of the rectangle
    near_gap_cm/far_gap_cm   : visible gap (deep cells) between inner rim wall and slab, per rail
    near_gap_rect_cm/far_gap_rect_cm : same from the rectangle (negative = slab top overhangs the rim)
    covered_frac         : fraction of observed cavity cells whose top surface is slab
    seated               : |near_edge|,|far_edge| <= 1.5 cm, top_mean within 1 cm, gaps < 1 cm, covered >= 0.9
    confidence           : 0..1, low when the slab is occluded (hands) or the fit is poor
    """
    rec = open_rec(rec)
    cp = cp or load_camera_pose(rec)
    xyz = rec.points(stem, zmax=3.0)
    p = to_box(cp, xyz)
    H, C = height_map(p)
    Hue, Sat = cell_color(rec, cp, stem, xyz, p)
    wool = (Hue >= WOOL_H[0]) & (Hue <= WOOL_H[1]) & (Sat >= WOOL_S_MIN)
    # clearly not wool (sleeve, skin, jeans, timber): only where colour is known
    notwool = np.isfinite(Hue) & ((Sat < NOTWOOL_S) | (Hue < NOTWOOL_H[0]) | (Hue > NOTWOOL_H[1]))
    lab = np.full(H.shape, UNKNOWN, int)
    obs = np.isfinite(H)
    Hn = np.where(obs, H, -9)
    lab[obs] = OTHER
    rimtop = obs & IN_RIM & (np.abs(Hn) < 0.015)
    lab[rimtop] = RIMTOP
    # slab candidates: plausible heights over / near the box, not bare rim top, not ground
    region = (GXX > -0.25) & (GXX < 1.50) & (GYY > -0.20) & (GYY < 1.00)
    cand0 = obs & region & (Hn > -0.085) & (Hn < ZMAX_SLAB) & ~rimtop
    color_ok = cand0.sum() > 0 and (notwool & cand0).sum() < 0.6 * cand0.sum()
    if not color_ok:  # e.g. over-exposed first RGB frame: geometry only
        wool = np.zeros_like(wool)
        notwool = np.zeros_like(notwool)
    cand = cand0 & ~notwool
    res = dict(frame=int(stem), stem=stem)
    if cand.sum() < 300:
        res.update(ok=False, confidence=0.0, seated=False)
        return (res, dict(H=H, lab=lab, rect=None)) if return_maps else res
    c, inl = _ransac_plane(GXX[cand], GYY[cand], Hn[cand])
    sl = np.zeros_like(cand)
    sl[cand] = inl
    # widen the inlier band a little for bumpy wool, then keep the main connected blob(s)
    dz = Hn - _plane_z(c, GXX, GYY)
    sl = cand & (np.abs(dz) < 0.03) & ~notwool
    n, cc, stats, _ = cv2.connectedComponentsWithStats(sl.astype(np.uint8), connectivity=4)
    if n > 1:
        big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.15 * stats[big, cv2.CC_STAT_AREA]]
        sl = np.isin(cc, keep)
    if (sl & IN_BOX).sum() < MIN_SLAB_CELLS:  # slab not (yet) over the box, or barely visible
        lab[sl] = SLAB
        res.update(ok=False, confidence=0.0, seated=False, slab_cells=int(sl.sum()))
        return (res, dict(H=H, lab=lab, rect=None)) if return_maps else res
    c = _fit_plane(GXX[sl], GYY[sl], Hn[sl])
    dz = Hn - _plane_z(c, GXX, GYY)
    above = obs & region & ~sl & (dz > HAND_ABOVE) & (Hn < ZMAX_SLAB)
    # above the plane but wool-coloured = bent / lifted part of the slab, not a hand
    bent = above & wool
    if bent.any():
        # keep wool blobs that touch the slab (allow a 2-cell seam of in-between cells)
        sl_d = cv2.dilate(sl.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        n2, cc2 = cv2.connectedComponents(bent.astype(np.uint8), connectivity=8)
        touch = np.unique(cc2[bent & sl_d])
        bent &= np.isin(cc2, touch[touch > 0])
    sl = sl | bent
    # cells in the thin band between the slab tolerance and the hand threshold
    seam = obs & region & ~sl & (np.abs(dz) <= HAND_ABOVE) & cv2.dilate(sl.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    sl = sl | seam
    hand = obs & region & ~sl & ~rimtop & ((dz > HAND_ABOVE) | (notwool & (dz > -DEEP_BELOW) & (Hn > -0.08) & ~IN_BOX) | (notwool & (dz > 0.015)))
    deep = obs & IN_CAV & ~sl & (dz < -DEEP_BELOW)
    lab[sl] = SLAB
    lab[hand] = HAND
    lab[deep] = FLOOR
    # rectangle size in top view, foreshortened by the plane tilt
    L = SLAB_L / math.sqrt(1 + c[1] ** 2)
    W = SLAB_W / math.sqrt(1 + c[2] ** 2)
    # where the slab-top plane is below +2 cm the slab must be inside the cavity walls
    forbid = ~IN_CAV & (_plane_z(c, GXX, GYY) < 0.02) & (lab != SLAB)
    ys, xs = GYY[sl], GXX[sl]
    pts = np.c_[xs, ys].astype(np.float32)
    (rx, ry), (rw, rh), ang = cv2.minAreaRect(pts)
    yaw0 = math.radians(ang if rw >= rh else ang + 90)
    yaw0 = (yaw0 + math.pi / 2) % math.pi - math.pi / 2
    best = None
    for init in [(rx, ry, yaw0), (rx, ry, 0.0), (0.655, 0.309, 0.0)]:
        prm, cost, nsl = _fit_rect(lab, L, W, init, forbid)
        if best is None or cost < best[1]:
            best = (prm, cost, nsl)
    (cx, cy, yaw), cost, nsl = best
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    inside = _rect_inside(cx, cy, yaw, L, W, GXX, GYY)
    # rectangle cells: how many are seen as slab vs hidden
    n_rect = inside.sum()
    vis = (inside & (lab == SLAB)).sum() / max(n_rect, 1)
    hid = (inside & ((lab == UNKNOWN) | (lab == HAND))).sum() / max(n_rect, 1)
    fit_err = cost / max(nsl, 1)
    # edge heights from the plane at the rectangle's long-edge midpoints
    nx_, ny_ = -math.sin(yaw), math.cos(yaw)       # rectangle across-axis (towards far side if yaw~0)
    if ny_ < 0:
        nx_, ny_ = -nx_, -ny_
    near_pt = (cx - nx_ * W / 2, cy - ny_ * W / 2)
    far_pt = (cx + nx_ * W / 2, cy + ny_ * W / 2)
    zs = Hn[sl]
    # cavity coverage (observed cells only)
    cav_obs = IN_CAV & ((lab == SLAB) | (lab == FLOOR))
    covered = float((IN_CAV & (lab == SLAB)).sum() / max(cav_obs.sum(), 1))
    x_lo, x_hi = cx - L / 2, cx + L / 2
    ng, nng = _gap_cm(lab, H, c, "near", x_lo, x_hi)
    fg, nfg = _gap_cm(lab, H, c, "far", x_lo, x_hi)
    # rectangle-derived gaps (top view, along the rails, at mid length)
    y_near_edge = cy - (W / 2) / max(math.cos(yaw), 1e-3) if abs(yaw) < 1.2 else float("nan")
    y_far_edge = cy + (W / 2) / max(math.cos(yaw), 1e-3) if abs(yaw) < 1.2 else float("nan")
    near_e = float(_plane_z(c, *near_pt)) * 100
    far_e = float(_plane_z(c, *far_pt)) * 100
    top_mean = float(np.mean(zs)) * 100
    conf = float(np.clip(vis / 0.8, 0, 1) * np.clip(1 - fit_err / 0.3, 0, 1)) * (1.0 if color_ok else 0.6)
    res.update(
        ok=True,
        along_cm=cx * 100, across_cm=cy * 100, yaw_deg=math.degrees(yaw),
        top_mean_cm=top_mean, top_max_cm=float(np.percentile(zs, 95)) * 100,
        near_edge_cm=near_e, far_edge_cm=far_e,
        near_gap_cm=ng, far_gap_cm=fg,
        near_gap_rect_cm=(y_near_edge - CAV_Y0) * 100, far_gap_rect_cm=(CAV_Y1 - y_far_edge) * 100,
        covered_frac=covered,
        tilt_across_deg=math.degrees(math.atan(c[2])), tilt_along_deg=math.degrees(math.atan(c[1])),
        slab_cells=int(sl.sum()), hand_cells=int(hand.sum()), visible_frac=float(vis), hidden_frac=float(hid),
        fit_err=float(fit_err), plane=c.tolist(), color_ok=bool(color_ok),
    )
    gaps_ok = all(np.isfinite(g) and g < 1.0 for g in (ng, fg)) or (covered > 0.97)
    res["seated"] = bool(abs(near_e) <= 1.5 and abs(far_e) <= 1.5 and abs(top_mean) <= 1.0 and gaps_ok and covered >= 0.9)
    res["confidence"] = conf
    if return_maps:
        return res, dict(H=H, lab=lab, rect=(cx, cy, yaw, L, W))
    return res
