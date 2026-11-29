"""The external GM461 stereo camera, live: depth and colour through gmgrab (Percipio camport4 SDK), the camera's
pose in the box frame from the tray's ArUco tags, the slab's height map, and where its near edge is.

    python tools/gm461/gm461.py live [--along 0.20]      rerun viewer, updating; prints the edge each second
    python tools/gm461/gm461.py snapshot [--along 0.20]  one measurement as JSON (and a PNG next to it)

Box frame (tools/gm461/tags_box.json, Jakob's): origin at the outer top corner at the robot's near-left, x along
the near long side to the robot's right (0..1.31), y away from the robot (0..0.6175), z = 0 at the rim top.
--along is press.py's: metres from the tray centre along the near edge, positive to the robot's LEFT, so the strip
measured is x = 0.655 - along. The edge is reported as press.py/grip.py want it: `inward` from the near inner face
(y - 0.05) and its top height above the rim.

Build gmgrab first: see tools/gm461/README.md (g++ against ~/code/vendor/camport4).
"""
import argparse
import json
import os
import math
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
# colour exposure for gmgrab, microseconds; the camera's own auto-exposure washes the image out in the hall
# (29 Nov: auto and 1.5 ms too bright / too dark, 8 ms good). GM461_EXPOSURE=auto restores it.
os.environ.setdefault("GM461_EXPOSURE", "8000")
GMGRAB = HERE / "gmgrab"
LAYOUT = HERE / "tags_box.json"
OUTER = np.array([1.31, 0.6175])
RIM = 0.05
CAVITY_DEPTH = 0.116
# Depth (rectified left IR) -> colour camera, metres: p_rgb = T_RGB_RECT @ p_rect. From release demo-depth-v1
# (camera_pose.json, T_rgb_rect_global, fitted on 32 recordings of this camera, serial 207000165684); the device's
# own transform is about 1.2 deg / 25 mm off. It belongs to the camera, not to where it stands.
T_RGB_RECT = np.array([[0.9999816902296654, -0.005387263779038335, 0.0027561920099427647, -0.012005943635861632],
                       [0.005328448039810715, 0.9997669659965452, 0.02091940112788418, 0.004257590207724593],
                       [-0.002868248055459727, -0.0209043318725408, 0.9997773662481337, 0.0048242540908651765],
                       [0.0, 0.0, 0.0, 1.0]])


def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def tag_corners():
    """Box-frame corners of every tag in OpenCV order (as Jakob's g1/aruco.py places them)."""
    layout = json.loads(LAYOUT.read_text())
    size = float(layout.get("size_m", 0.0384))
    out = {}
    for key, v in layout["tags"].items():
        if key.startswith("_"):
            continue
        x, y, z, yaw = v[:4]
        s = (float(v[4]) if len(v) > 4 and v[4] is not None else size) / 2
        roll = math.radians(v[5]) if len(v) > 5 else 0.0
        spin = math.radians(v[6]) if len(v) > 6 and v[6] is not None else 0.0
        R = rot("z", math.radians(yaw)) @ rot("x", roll) @ rot("z", spin)
        local = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
        out[int(key)] = local @ R.T + np.array([x, y, z])
    return layout.get("dictionary", "DICT_4X4_50"), out


class Camera(threading.Thread):
    """Runs gmgrab and keeps the newest depth and colour image plus the calibration."""

    def __init__(self, ip=None, sources="Depth,Texture"):
        super().__init__(daemon=True)
        if not GMGRAB.exists():
            sys.exit(f"{GMGRAB} not built: see {HERE / 'README.md'}")
        cmd = [str(GMGRAB), "--sources", sources] + (["--ip", ip] if ip else [])
        # own session: a Ctrl-C meant for a robot program in the same terminal must not stop the camera
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, bufsize=0, start_new_session=True)
        self.calib, self.depth, self.rgb_jpeg, self.stamp, self.error = None, None, None, 0.0, None
        self.lock = threading.Lock()
        self.started = time.time()
        self.start()

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return bytes(buf)

    def run(self):
        try:
            while True:
                magic, kind, length = struct.unpack("<4sII", self._read(12))
                payload = self._read(length)
                if magic != b"GMR1":
                    raise ValueError("lost sync with gmgrab")
                if kind == 0:
                    self.calib = json.loads(payload)
                    continue
                comp, w, h, fmt, ts = struct.unpack("<IiiIQ", payload[:24])
                data = payload[24:]
                with self.lock:
                    if data[:2] == b"\xff\xd8":
                        self.rgb_jpeg = data
                    elif len(data) == 2 * w * h:
                        self.depth = np.frombuffer(data, np.uint16).reshape(h, w).copy()
                    self.stamp = time.time()
        except EOFError:
            self.error = "gmgrab stopped"
        except Exception as problem:                         # report instead of dying silently
            self.error = repr(problem)

    def latest(self, timeout=25.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.error:
                raise RuntimeError(f"camera reader: {self.error}")
            with self.lock:
                settled = self.stamp - self.started > 3.0         # auto exposure needs a few seconds after opening
                if settled and self.calib is not None and self.depth is not None and self.rgb_jpeg is not None:
                    return self.calib, self.depth.copy(), cv2.imdecode(np.frombuffer(self.rgb_jpeg, np.uint8), cv2.IMREAD_COLOR)
            time.sleep(0.05)
        raise TimeoutError(f"no frames from the camera (calib {self.calib is not None}, depth {self.depth is not None}, "
                           f"rgb {self.rgb_jpeg is not None})")

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def rgb_K(calib, width):
    """The colour camera matrix for an image `width` pixels wide (calibration is for IntrinsicWidth, 1280; on 29 Nov
    the camera sent 640x480 colour, and the full-size matrix put the box twice as far away)."""
    tex = calib["sources"]["Texture"]
    K = np.array(tex["Intrinsic"], float).reshape(3, 3).copy()
    K[:2] *= width / float(tex.get("IntrinsicWidth") or width)
    return K


def camera_pose(rgb_bgr, calib, depth=None):
    """T_box_rgb from all visible tags in one PnP; also the detections (id -> 4x2 pixel corners)."""
    dictionary, corners3d = tag_corners()
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.01                      # 640x480 colour: tags are only ~25 px
    params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax, params.adaptiveThreshWinSizeStep = 3, 33, 4
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)
    gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) < 2:                           # small tags: try again on a 2x upscaled image
        big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        c2, i2, _ = det.detectMarkers(big)
        if i2 is not None and (ids is None or len(i2) > len(ids)):
            corners, ids = [c / 2.0 for c in c2], i2
    seen = {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if int(i) in corners3d}
    if len(seen) < 2:
        return None, seen
    tex = calib["sources"]["Texture"]
    K = rgb_K(calib, rgb_bgr.shape[1])
    dist = np.array(tex["Distortion"] or [0] * 5, float)
    # Tags on one flat face leave the tilt ambiguous (two poses fit the image about equally well, 29 Nov: the box
    # came out ~1 m too far and tilted). The depth image measures the tag corners in 3D, which settles it.
    measured = {}
    if depth is not None:
        pts = depth_to_box(depth, calib, np.eye(4), step=1)              # points in the colour camera's frame
        pts = pts[pts[:, 2] > 0.2]
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, dist)
        uv = uv.reshape(-1, 2)
        for i, c in seen.items():
            centre = c.mean(axis=0)
            for k, corner in enumerate(c):
                target = corner + 0.15 * (centre - corner)              # just inside the black square: on the face
                near = np.linalg.norm(uv - target, axis=1) < 4.0
                if near.sum() >= 3:
                    measured[(i, k)] = np.median(pts[near], axis=0)

    def depth_error(ids, rvec, tvec):
        R, _ = cv2.Rodrigues(rvec)
        errs = [np.linalg.norm(R @ corners3d[i][k] + tvec.ravel() - measured[(i, k)])
                for i in ids for k in range(4) if (i, k) in measured]
        return float(np.median(errs)) if errs else None

    def kabsch(ids):
        pairs = [(corners3d[i][k], measured[(i, k)]) for i in ids for k in range(4) if (i, k) in measured]
        if len(pairs) < 4:
            return None
        A, B = np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float)
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        return cv2.Rodrigues(R)[0], (cb - R @ ca).reshape(3, 1)

    def fit(ids):
        obj = np.vstack([corners3d[i] for i in ids]).astype(np.float64)
        img = np.vstack([seen[i] for i in ids]).astype(np.float64)
        starts = []
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            starts.append((rvec, tvec))
        guess = kabsch(ids)
        if guess is not None:
            starts.append(guess)
        best = (np.inf, None)
        for rvec, tvec in starts:
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvec.copy(), tvec.copy(), useExtrinsicGuess=True,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            reproj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
            err = float(np.sqrt(np.mean(np.sum((reproj.reshape(-1, 2) - img) ** 2, axis=1))))
            derr = depth_error(ids, rvec, tvec)
            # with depth: a pose more than 5 cm off the measured corners loses to one that agrees, at similar pixels
            score = err + (0.0 if derr is None else 100.0 * max(derr - 0.05, 0.0))
            if score < best[0]:
                best = (score, (rvec, tvec), err, derr)
        if best[1] is None:
            return np.inf, None
        fit.depth_err[ids] = best[3]
        return best[2], best[1]
    fit.depth_err = {}

    # Markers with the same IDs elsewhere (the floor markers for the robot's localisation) do not fit the box:
    # use the largest set of tags that agrees (reprojection under 3 px), the best-fitting one among equals.
    from itertools import combinations
    best = None
    for size in range(len(seen), 1, -1):
        for ids in combinations(sorted(seen), size):
            err, pose = fit(ids)
            if pose is not None and (best is None or err < best[0]):
                best = (err, pose, ids)
        if best is not None and best[0] < 3.0:
            break
    if best is None:
        return None, seen
    err, (rvec, tvec), used = best
    R, _ = cv2.Rodrigues(rvec)
    T_rgb_box = np.eye(4); T_rgb_box[:3, :3], T_rgb_box[:3, 3] = R, tvec.ravel()
    ignored = sorted(set(seen) - set(used))
    seen = {i: seen[i] for i in used}
    derr = fit.depth_err.get(used)
    return {"T_box_rgb": np.linalg.inv(T_rgb_box), "tags": sorted(used), "ignored_tags": ignored, "reproj_px": err,
            "depth_check_cm": None if derr is None else round(100 * derr, 1)}, seen



def depth_to_box(depth, calib, T_box_rgb, step=1):
    d = calib["sources"]["Depth"]
    K = np.array(d["Intrinsic"]).reshape(3, 3).copy()
    K[:2] *= depth.shape[1] / float(d["IntrinsicWidth"])      # the depth stream is binned (640x400 of 1280x800)
    scale = float(calib.get("DepthScaleUnit", 1.0)) / 1000.0
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[::step, ::step].astype(np.float32) * scale
    ok = z > 0.2
    pts = np.c_[(u[ok] - K[0, 2]) * z[ok] / K[0, 0], (v[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]]
    T_box_rect = T_box_rgb @ T_RGB_RECT                      # p_box = T_box_rgb @ T_rgb_rect @ p_rect
    return pts @ T_box_rect[:3, :3].T + T_box_rect[:3, 3]


def height_map(pts, cell=0.01):
    """Median height per cell over the box and a margin; cells reaching above 0.35 m (arms) are dropped."""
    xs = np.arange(-0.10, OUTER[0] + 0.10, cell)
    ys = np.arange(-0.20, OUTER[1] + 0.40, cell)
    ix = np.floor((pts[:, 0] - xs[0]) / cell).astype(int)
    iy = np.floor((pts[:, 1] - ys[0]) / cell).astype(int)
    keep = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys)) & (pts[:, 2] > -0.25) & (pts[:, 2] < 0.6)
    ix, iy, z = ix[keep], iy[keep], pts[keep, 2]
    flat = ix * len(ys) + iy
    order = np.argsort(flat)
    flat, z = flat[order], z[order]
    grid = np.full((len(xs), len(ys)), np.nan, np.float32)
    bounds = np.flatnonzero(np.diff(flat)) + 1
    for cells, zz in zip(np.split(flat, bounds), np.split(z, bounds)):
        if len(zz) >= 1 and zz.max() < 0.35:
            grid[cells[0] // len(ys), cells[0] % len(ys)] = np.median(zz)
    return xs, ys, grid


def near_edge(xs, ys, grid, along, width=0.06):
    """Where the slab starts, scanning away from the robot from the near inner face, in the strip at `along`."""
    x0 = OUTER[0] / 2 - along
    strip = np.nanmedian(grid[np.abs(xs - x0) < width], axis=0)
    start = np.searchsorted(ys, RIM + 0.02)                   # the near wall's top edge reads as noise
    for j in range(start, len(ys) - 4):
        ahead = strip[j:j + 4]
        # the slab starts where the surface rises clearly off the cavity floor (-0.116); a thin slab sags into the
        # cavity near a free edge, so its first centimetres can lie well below the rim
        if np.isfinite(ahead).sum() >= 3 and np.nanmedian(ahead) > -CAVITY_DEPTH + 0.025:
            top = float(np.nanmedian(strip[j + 1:j + 4]))         # the top right at the edge, where the hand meets it
            return {"x_box": round(float(x0), 3), "edge_y_box": round(float(ys[j]), 3),
                    "inward_cm": round(100 * float(ys[j] - RIM), 1), "top_cm": round(100 * top, 1)}
    return {"x_box": round(float(x0), 3), "edge_y_box": None, "inward_cm": None, "top_cm": None}


def far_gap(xs, ys, grid, along, width=0.06):
    """Gap between the slab's far edge and the far inner face (cm) in the strip at `along`: how far the slab sits
    too close to the robot (the slab is as wide as the cavity, so a slab in line leaves no gap)."""
    x0 = OUTER[0] / 2 - along
    strip = np.nanmedian(grid[np.abs(xs - x0) < width], axis=0)
    far_face = OUTER[1] - RIM
    stop = np.searchsorted(ys, RIM + 0.02)
    for j in range(np.searchsorted(ys, far_face - 0.015), stop, -1):
        ahead = strip[j - 3:j + 1]
        if np.isfinite(ahead).sum() >= 3 and np.nanmedian(ahead) > -CAVITY_DEPTH + 0.025:
            return round(100 * float(max(far_face - ys[j], 0.0)), 1)
    return None


SLAB_THICKNESS = CAVITY_DEPTH            # full slab; the 29 Nov slab had a layer cut off (about half)


def slab_state(xs, ys, grid, alongs=(0.30, 0.0, -0.30), thickness=None):
    """The slab in the tray, for planners: far-edge gaps -> across offset and turn, near edge, and fill."""
    gaps = {a: far_gap(xs, ys, grid, a) for a in alongs}
    near = {a: near_edge(xs, ys, grid, a) for a in alongs}
    far = sorted((a, g) for a, g in gaps.items() if g is not None)
    nears = sorted((a, n["inward_cm"]) for a, n in near.items() if n["inward_cm"] is not None)
    too_far = bool(nears) and np.mean([v for _, v in nears]) > 3.0   # near edge well inside: pushed too far
    # offsets in cm, + = the slab sits too far from the robot; per along, from the edge that shows it
    used = [(a, v - 1.0) for a, v in nears] if too_far else [(a, -g) for a, g in far]
    across = float(np.mean([v for _, v in used])) if used else None
    yaw = None
    if len(used) >= 2:                                       # + = the robot's left end sits further from the robot
        (a0, v0), (a1, v1) = used[0], used[-1]
        yaw = round(float(np.degrees(np.arctan((v1 - v0) / 100 / (a1 - a0)))), 1)
    inside = (xs > RIM + 0.03) & (xs < OUTER[0] - RIM - 0.03)
    cav = grid[inside][:, (ys > RIM + 0.03) & (ys < OUTER[1] - RIM - 0.03)]
    seen = np.isfinite(cav)
    top = -(CAVITY_DEPTH - (SLAB_THICKNESS if thickness is None else thickness))   # seated top, m (0 = rim)
    seated = seen & (cav > top - 0.04) & (cav < top + 0.015)
    proud = float(np.nanpercentile(cav, 98)) - top if seen.any() else None          # above the seated top
    return {"across_cm": None if across is None else round(across, 1), "yaw_deg": yaw, "too_far": bool(too_far),
            "far_gap_cm": {f"{a:+.2f}": g for a, g in gaps.items()},
            "near_edge": {f"{a:+.2f}": {"inward_cm": n["inward_cm"], "top_cm": n["top_cm"]} for a, n in near.items()},
            "fill_frac": round(float(seated.sum() / max(seen.sum(), 1)), 3), "seen_frac": round(float(seen.mean()), 3),
            "max_proud_cm": None if proud is None else round(100 * proud, 1), "seated_top_cm": round(100 * top, 1),
            "seated": bool(proud is not None and proud < 0.015 and seated.sum() > 0.85 * max(seen.sum(), 1)
                           and across is not None and abs(across) < 2.0)}


def box_lines():
    o, r = OUTER, RIM
    rect = lambda x0, y0, x1, y1, z: [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (x0, y0, z)]
    return [rect(0, 0, o[0], o[1], 0), rect(r, r, o[0] - r, o[1] - r, 0), rect(r, r, o[0] - r, o[1] - r, -CAVITY_DEPTH)]


def measure(cam, along):
    calib, depth, rgb = cam.latest()
    pose, seen = camera_pose(rgb, calib, depth)
    if pose is None:
        return {"error": f"need 2+ tags, saw {sorted(seen)}"}, calib, depth, rgb, seen, None
    pts = depth_to_box(depth, calib, pose["T_box_rgb"])
    xs, ys, grid = height_map(pts)
    edge = near_edge(xs, ys, grid, along)
    rim = grid[(np.abs(xs - OUTER[0] / 2) < 0.5)][:, (ys > 0.005) & (ys < 0.045)]
    out = {"tags": pose["tags"], "ignored_tags": pose.get("ignored_tags", []), "reproj_px": round(pose["reproj_px"], 2),
           "depth_check_cm": pose.get("depth_check_cm"),
           "camera_box_m": np.round(pose["T_box_rgb"][:3, 3], 3).tolist(),
           "near_rim_reads_cm": round(100 * float(np.nanmedian(rim)), 1) if np.isfinite(rim).any() else None, **edge,
           "slab": slab_state(xs, ys, grid)}
    return out, calib, depth, rgb, seen, (pts, xs, ys, grid, pose)


def live(args):
    import rerun as rr
    import rerun.blueprint as rrb
    cam = Camera(args.ip)
    rr.init("gm461 live")
    record = Path(args.out) / f"{time.strftime('%Y%m%dT%H%M%S')}-gm461-live.rrd"
    record.parent.mkdir(parents=True, exist_ok=True)
    rr.spawn(connect=False)                                    # a viewer, plus a file with everything shown
    rr.set_sinks(rr.GrpcSink(), rr.FileSink(str(record)))
    print(f"recording to {record}", flush=True)
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial3DView(origin="/box", name="box frame: depth points, tray, slab edge"),
        rrb.Vertical(rrb.Spatial2DView(origin="/camera/rgb", name="colour + tags"),
                     rrb.Spatial2DView(origin="/camera/depth", name="depth")),
        column_shares=[3, 2])))
    rr.log("/box", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("/box/tray", rr.LineStrips3D(box_lines(), colors=[(80, 200, 80), (230, 180, 0), (200, 80, 80)]), static=True)
    history = []
    Path(args.out).mkdir(parents=True, exist_ok=True)
    try:
        while True:
            t0 = time.time()
            out, calib, depth, rgb, seen, extra = measure(cam, args.along)
            if out.get("edge_y_box") is not None:                 # smooth the edge over the last 5 readings
                history = (history + [(out["inward_cm"], out["top_cm"])])[-5:]
                out["inward_cm_smoothed"], out["top_cm_smoothed"] = [round(float(np.median(v)), 1) for v in zip(*history)]
            rr.set_time("wall", duration=t0)
            rr.log("/camera/rgb", rr.Image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).compress(jpeg_quality=80))
            if seen:
                rr.log("/camera/rgb/tags", rr.LineStrips2D([np.vstack([c, c[:1]]) for c in seen.values()], colors=(255, 0, 255),
                                                           labels=[str(i) for i in seen]))
            rr.log("/camera/depth", rr.DepthImage(depth, meter=1000.0 / float(calib.get("DepthScaleUnit", 1.0))))
            if extra is not None:
                pts, xs, ys, grid, pose = extra
                sel = (pts[:, 0] > -0.3) & (pts[:, 0] < 1.6) & (pts[:, 1] > -0.6) & (pts[:, 1] < 1.2) & (pts[:, 2] > -0.3) & (pts[:, 2] < 0.9)
                p = pts[sel][::2]
                h = np.clip((p[:, 2] + 0.12) / 0.35, 0, 1)
                colours = (np.c_[255 * h, 120 + 0 * h, 255 * (1 - h)]).astype(np.uint8)
                rr.log("/box/points", rr.Points3D(p, colors=colours, radii=0.003))
                cam_t = pose["T_box_rgb"][:3, 3]
                rr.log("/box/camera", rr.Points3D([cam_t], colors=(255, 255, 255), radii=0.02, labels=["camera"]))
                if out.get("edge_y_box") is not None:
                    e = (out["x_box"], out["edge_y_box"], out["top_cm"] / 100)
                    rr.log("/box/edge", rr.Points3D([e], colors=(255, 40, 40), radii=0.015,
                                                    labels=[f"edge {out['inward_cm']} cm in, top {out['top_cm']} cm"]))
                else:
                    rr.log("/box/edge", rr.Clear(recursive=False))
            if extra is not None:                                 # the measurement drawn into the colour frame, saved for checking
                tex = calib["sources"]["Texture"]
                K = rgb_K(calib, rgb.shape[1]); dist = np.array(tex["Distortion"] or [0] * 5, float)
                T_rgb_box = np.linalg.inv(extra[4]["T_box_rgb"])
                rvec, _ = cv2.Rodrigues(T_rgb_box[:3, :3])
                def draw(points, colour, closed=False):
                    uv, _ = cv2.projectPoints(np.asarray(points, float), rvec, T_rgb_box[:3, 3], K, dist)
                    cv2.polylines(vis, [uv.reshape(-1, 2).astype(np.int32)], closed, colour, 2)
                vis = rgb.copy()
                for line in box_lines():
                    draw(line, (0, 200, 0))
                x0 = out["x_box"]
                draw([(x0, RIM, 0), (x0, OUTER[1] - RIM, 0)], (255, 255, 0))          # the strip measured
                if out.get("edge_y_box") is not None:
                    e = (x0, out["edge_y_box"], out["top_cm"] / 100)
                    draw([(x0 - 0.06, e[1], e[2]), (x0 + 0.06, e[1], e[2])], (0, 0, 255))
                cv2.imwrite(str(Path(args.out) / "live.jpg"), vis)
                xs_, ys_, grid_ = extra[1], extra[2], extra[3]
                strip_ = np.nanmedian(grid_[np.abs(xs_ - x0) < 0.04], axis=0)
                (Path(args.out) / "strip.json").write_text(json.dumps({"y": [round(float(v), 3) for v in ys_],
                    "z": [None if not np.isfinite(v) else round(float(v), 3) for v in strip_]}))
            rr.log("/status", rr.TextLog(json.dumps(out)))
            print(json.dumps(out), flush=True)
            time.sleep(max(0.0, 1.0 - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()


def snapshot(args):
    cam = Camera(args.ip)
    time.sleep(args.warmup)                                    # let auto-exposure settle; first frames are washed out
    try:
        out, calib, depth, rgb, seen, extra = measure(cam, args.along)
    finally:
        cam.close()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = Path(args.out) / f"{stamp}-gm461"
    path.parent.mkdir(parents=True, exist_ok=True)
    vis = rgb.copy()
    for i, c in seen.items():
        cv2.polylines(vis, [c.astype(np.int32)], True, (255, 0, 255), 2)
        cv2.putText(vis, str(i), tuple(int(v) for v in c[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    cv2.imwrite(str(path) + "-rgb.jpg", vis)
    np.save(str(path) + "-depth.npy", depth)
    (Path(str(path) + ".json")).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"saved {path}-rgb.jpg, -depth.npy, .json")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("live", "snapshot"))
    parser.add_argument("--along", type=float, default=0.20, help="press.py's along of the hand that will grip (+ = robot's left)")
    parser.add_argument("--warmup", type=float, default=3.0, help="snapshot: seconds to wait for exposure before measuring")
    parser.add_argument("--slab-thickness", type=float, default=None,
                        help="slab thickness, m (default: as deep as the cavity, 0.116; the cut slab of 29 Nov is about half)")
    parser.add_argument("--ip", default=None, help="camera IP (default: the first GM461 found)")
    parser.add_argument("--out", default=str(HERE.parent.parent / "runs" / "gm461"))
    args = parser.parse_args()
    if args.slab_thickness is not None:
        global SLAB_THICKNESS
        SLAB_THICKNESS = args.slab_thickness
    (live if args.command == "live" else snapshot)(args)


if __name__ == "__main__":
    main()
