"""Box pose from the DEPTH camera at close range (robot standing at the mock-up).

Up close the lidar is weak (blind zone, grazing angles) but the depth cloud is dense: the cavity
base (OSB, 1.21 x 0.5175 m) or the rim top (1.31 x 0.6175 m ring) is the dominant flat surface in
view. Steps:
  depth -> points in the torso frame (URDF mount as a rough guess) -> RANSAC the dominant
  near-horizontal planes -> level the cloud by the MEASURED normal (the mount angle is not trusted,
  recording 04 showed a 9 deg tilt) -> min-area rectangle of the plane inliers -> match against the
  cavity or the rim size -> box frame (origin near-left outer corner, z = 0 at the rim top).
Yaw is taken mod 180 deg; the branch is chosen so that the box +y axis points away from the robot
(the near long side faces the torso), which is how the robot stands at the tray.
"""
import math
from dataclasses import dataclass

import numpy as np

from .boxfit import BOX_H, BOX_L, BOX_W, min_area_rect
from .geometry import T, T_TORSO_OPT, inv, rpy_to_R
from .slab import CAV_D, CAV_L, CAV_W, RIM, backproject


@dataclass
class BoxDepthFit:
    T_torso_box: np.ndarray      # 4x4: box frame (origin corner, rim top z = 0) in the torso frame
    surface: str                 # "base" or "rim": which plane the rectangle came from
    size: tuple                  # rectangle found (L, W)
    tilt_deg: float              # plane tilt vs the assumed torso horizontal
    n_inliers: int
    quality: float               # 0..1 size match

    def T_box_opt(self, rpy=(0.0, 0.0, 0.0)):
        """Optical frame -> box frame, consistent with the IMU-levelled torso frame used in the fit."""
        return inv(self.T_torso_box) @ T(rpy_to_R(rpy[0], rpy[1], 0.0)) @ T_TORSO_OPT

    @property
    def origin(self):
        """(x, y, yaw) of the box origin in the torso frame (2D), for the localizer."""
        M = self.T_torso_box
        return (float(M[0, 3]), float(M[1, 3]), math.atan2(M[1, 0], M[0, 0]))


def _ransac_plane(P, iters=150, thresh=0.01, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    best = None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        if n[2] < 0:
            n = -n
        if n[2] < 0.85:                       # only near-horizontal planes (within ~32 deg)
            continue
        d = -n @ s[0]
        cnt = int((np.abs(P @ n + d) < thresh).sum())
        if best is None or cnt > best[0]:
            best = (cnt, n, d)
    return best


def _level_frame(n):
    """Rotation that maps plane normal n to +z (minimal rotation)."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s = np.linalg.norm(v)
    c = float(n @ z)
    if s < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def _planes(P, k=5, rng=None, thresh=0.012):
    """Up to k near-horizontal planes by sequential RANSAC: list of (n, d, inlier_mask_on_P)."""
    out = []
    rest_mask = np.ones(len(P), bool)
    for _ in range(k):
        rest = P[rest_mask]
        if len(rest) < 400:
            break
        pl = _ransac_plane(rest, rng=rng, thresh=thresh)
        if pl is None or pl[0] < 300:
            break
        _, n, d = pl
        inl = np.abs(P @ n + d) < thresh
        out.append((n, d, inl))
        rest_mask &= ~inl
    return out


def fit_box_depth(depth_mm, intr, rpy=(0.0, 0.0, 0.0), step: int = 2, size_tol: float = 0.12,
                  z_min: float = -0.6, z_max: float = 0.3, max_tilt_deg: float = 15.0) -> BoxDepthFit | None:
    """Prefer the rim/base PAIR: two parallel planes CAV_D apart. That is unique to the box; a batt top or a
    table never pairs like that. Fall back to a single plane whose rectangle matches the cavity or the rim."""
    pts = backproject(depth_mm, intr, step=step, z_min=0.2, z_max=2.5)
    M = T(rpy_to_R(rpy[0], rpy[1], 0.0)) @ T_TORSO_OPT
    P = (M[:3, :3] @ pts.T).T + M[:3, 3]
    P = P[(P[:, 2] > z_min) & (P[:, 2] < z_max)]
    if len(P) < 500:
        return None
    planes = [pl for pl in _planes(P, rng=np.random.default_rng(0)) if math.degrees(math.acos(min(1.0, float(pl[0][2])))) <= max_tilt_deg]
    if not planes:
        return None

    def rect_of(n, inl):
        R = _level_frame(n)
        L = (R @ P[inl].T).T
        yaw, (cx, cy), (Lr, Wr) = min_area_rect(L[:, :2])
        return R, L, yaw, cx, cy, Lr, Wr

    best = None
    # 1) pairs: base (lower) + rim (upper), parallel, CAV_D apart
    for i, (n1, d1, in1) in enumerate(planes):
        for j, (n2, d2, in2) in enumerate(planes):
            if i == j or float(n1 @ n2) < math.cos(math.radians(4)):
                continue
            # signed height of plane j above plane i along n1
            h = float(-(d2 - d1))        # planes n.x + d = 0 share the normal up to small angle
            if abs(h - CAV_D) > 0.02:
                continue
            base_n, base_inl, rim_inl = n1, in1, in2
            R, L, yaw, cx, cy, Lr, Wr = rect_of(base_n, base_inl | rim_inl)
            # union of base + rim inliers spans the OUTER rectangle
            dL, dW = Lr - BOX_L, Wr - BOX_W
            q = max(0.0, 1.0 - math.hypot(dL, dW) / size_tol) if abs(dL) <= size_tol and abs(dW) <= size_tol else 0.0
            if q == 0.0:
                R, L, yaw, cx, cy, Lr, Wr = rect_of(base_n, base_inl)       # base alone: inner rectangle
                dL, dW = Lr - CAV_L, Wr - CAV_W
                if abs(dL) > size_tol or abs(dW) > size_tol:
                    continue
                q = max(0.0, 1.0 - math.hypot(dL, dW) / size_tol); surface = "base"
            else:
                surface = "rim"
            q = 0.5 + 0.5 * q                                               # pair evidence counts for half
            z_rim = float((R @ P[rim_inl].T).T[:, 2].mean())
            if best is None or q > best[0]:
                best = (q, surface, yaw, cx, cy, Lr, Wr, R, base_n, int(base_inl.sum() + rim_inl.sum()), z_rim)
    # 2) single plane fallback
    if best is None:
        for n, d, inl in planes:
            R, L, yaw, cx, cy, Lr, Wr = rect_of(n, inl)
            zp = float(L[:, 2].mean())
            for surface, (sL, sW), zr in (("base", (CAV_L, CAV_W), zp + CAV_D), ("rim", (BOX_L, BOX_W), zp)):
                dL, dW = Lr - sL, Wr - sW
                if abs(dL) > size_tol or abs(dW) > size_tol:
                    continue
                q = 0.5 * max(0.0, 1.0 - math.hypot(dL, dW) / size_tol)
                if best is None or q > best[0]:
                    best = (q, surface, yaw, cx, cy, Lr, Wr, R, n, int(inl.sum()), zr)
    if best is None:
        return None
    q, surface, yaw, cx, cy, Lr, Wr, R, n, ninl, z_rim = best
    sL, sW = (CAV_L, CAV_W) if surface == "base" else (BOX_L, BOX_W)
    off = RIM if surface == "base" else 0.0

    def origin_for(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        ox = cx - c * sL / 2 + s * sW / 2 - (c * off - s * off)
        oy = cy - s * sL / 2 - c * sW / 2 - (s * off + c * off)
        return ox, oy
    c, s = math.cos(yaw), math.sin(yaw)
    if np.array([-s, c]) @ np.array([cx, cy]) < 0:         # box +y must point away from the torso
        yaw += math.pi
    ox, oy = origin_for(yaw)
    T_torso_box = T(R.T) @ T(rpy_to_R(0, 0, yaw), (ox, oy, z_rim))
    tilt = math.degrees(math.acos(min(1.0, float(n[2]))))
    return BoxDepthFit(T_torso_box, surface, (float(Lr), float(Wr)), tilt, ninl, float(q))
