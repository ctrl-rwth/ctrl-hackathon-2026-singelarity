"""ArUco tags on the wooden frame -> where the robot (torso) is in the frame's coordinate system.

Layout file (json): {"dictionary": "DICT_4X4_50", "size_m": 0.10,
                     "tags": {"0": [x, y, z, yaw_deg], "10": [x, y, z, yaw_deg, size_m], ...}}
Optional 5th entry = this tag's black-square side in m (default size_m). Keys starting with "_" are comments.
Tag pose = centre of the marker in the world frame, yaw = direction of the marker's +x axis
(marker +x goes from top-left corner to top-right as printed), marker lies flat (face up) unless
"flat": false, then it stands upright facing -x of its own frame ... keep them flat on the rim
for now, that is what the math assumes: marker z axis = world z.
"""
import json
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import T, T_TORSO_OPT, inv, pose2d, rpy_to_R


MAX_TILT_DEG = 25.0  # tag normal vs torso up; covers robot pitch/roll while walking + waist pitch


@dataclass
class TagSighting:
    id: int
    corners: np.ndarray          # (4,2) px
    T_opt_tag: np.ndarray        # tag in camera optical frame
    reproj_err: float
    dist: float


class ArucoLocalizer:
    def __init__(self, layout_path: str | None = None, dictionary: str = "DICT_4X4_50", size_m: float = 0.10):
        self.tags: dict[int, np.ndarray] = {}
        self.sizes: dict[int, float] = {}
        if layout_path:
            with open(layout_path) as f:
                cfg = json.load(f)
            dictionary = cfg.get("dictionary", dictionary)
            size_m = float(cfg.get("size_m", size_m))
            for k, v in cfg.get("tags", {}).items():
                if k.startswith("_"):
                    continue
                x, y, z, yaw_deg = v[:4]
                self.tags[int(k)] = T(rpy_to_R(0, 0, math.radians(yaw_deg)), (x, y, z))
                if len(v) > 4:
                    self.sizes[int(k)] = float(v[4])
        self.size = size_m
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, params)

    def obj(self, tag_id: int) -> np.ndarray:
        s = self.sizes.get(tag_id, self.size) / 2
        return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)  # OpenCV corner order

    def detect(self, rgb: np.ndarray, intr) -> list[TagSighting]:
        fx, fy, cx, cy = intr
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.flatten()):
            pts = c.reshape(4, 2).astype(np.float32)
            obj = self.obj(int(i))
            # IPPE gives two mirror solutions; for small or far tags the wrong one often has the lower
            # reprojection error. Tags lie flat and the robot is upright, so keep the solution whose
            # tag normal points most nearly straight up in the torso frame.
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, pts, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not n:
                continue
            best = None
            for rvec, tvec, e in zip(rvecs, tvecs, np.ravel(errs)):
                R, _ = cv2.Rodrigues(rvec)
                T_opt_tag = T(R, tvec.flatten())
                up = (T_TORSO_OPT @ T_opt_tag)[2, 2]  # torso-frame z of the tag normal
                if best is None or up > best[0]:
                    best = (up, T_opt_tag, float(e))
            up, T_opt_tag, err = best
            if up < math.cos(math.radians(MAX_TILT_DEG)):
                continue  # neither solution is flat: bad detection
            out.append(TagSighting(int(i), pts, T_opt_tag, err, float(np.linalg.norm(T_opt_tag[:3, 3]))))
        return out

    def torso_in_world(self, sightings: list[TagSighting]):
        """Weighted 2D pose (x, y, yaw) of the torso in the world frame from all known tags seen, or None."""
        xs, ys, cs, ss, ws = [], [], [], [], []
        for s in sightings:
            if s.id not in self.tags or s.reproj_err > 3.0:
                continue
            T_world_torso = self.tags[s.id] @ inv(T_TORSO_OPT @ s.T_opt_tag)
            x, y, yaw = pose2d(T_world_torso)
            w = 1.0 / (0.3 + s.dist) ** 2
            xs.append(x); ys.append(y); cs.append(math.cos(yaw)); ss.append(math.sin(yaw)); ws.append(w)
        if not ws:
            return None
        w = np.array(ws) / sum(ws)
        return float(w @ xs), float(w @ ys), math.atan2(w @ ss, w @ cs)
