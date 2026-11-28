"""Slab (insulation batt) and fill measurement from the depth camera, in the box frame.

Box frame (config/tags_box.json): origin at the near-left outer TOP corner, x along the near long
side (0..1.31), y across the box (0..0.6175), z = 0 at the rim top, cavity base at z = -0.116,
rim 5 cm wide on all four sides.

Pipeline per depth frame:
  depth (mm) -> points in the optical frame -> torso frame (URDF mount) -> box frame (robot pose from
  the localizer + IMU roll/pitch) -> z offset from the rim points (the torso height above the rim is
  not known well enough) -> 1 cm height map over the cavity -> slab mask and fill numbers.
"""
from dataclasses import dataclass, field

import numpy as np

from .boxfit import BOX_L, BOX_W, min_area_rect
from .geometry import T, T_2d, T_TORSO_OPT, inv, rpy_to_R

RIM = 0.05
CAV_L, CAV_W, CAV_D = BOX_L - 2 * RIM, BOX_W - 2 * RIM, 0.116
CELL = 0.01


@dataclass
class SlabEstimate:
    z_off: float                    # metres subtracted so the rim top sits at z = 0
    n_rim: int                      # depth points used for that
    hmap: np.ndarray                # (ny, nx) height above rim top over the cavity, nan where unseen
    seen_frac: float                # cavity cells with any depth
    slab_mask: np.ndarray           # cells with something above the cavity base
    fill_frac: float                # slab cells / seen cells
    proud_frac: float               # slab cells above the rim / slab cells
    z_mean: float                   # mean slab height above rim (negative = below rim)
    z_max: float
    rect: tuple | None = None       # slab min-area rectangle in box frame: (cx, cy, yaw, L, W)
    points: np.ndarray | None = None  # (N,3) cavity points in box frame, for the 3D view
    stats: dict = field(default_factory=dict)


def backproject(depth_mm: np.ndarray, intr, step: int = 3, z_min: float = 0.2, z_max: float = 3.0):
    """Depth image -> (N,3) points in the optical frame (x right, y down, z forward), metres."""
    fx, fy, cx, cy = intr
    d = depth_mm[::step, ::step].astype(np.float32) / 1000.0
    v, u = np.mgrid[0:depth_mm.shape[0]:step, 0:depth_mm.shape[1]:step]
    m = (d > z_min) & (d < z_max)
    z = d[m]
    x = (u[m] - cx) / fx * z
    y = (v[m] - cy) / fy * z
    return np.stack([x, y, z], 1)


def to_box_frame(pts_opt: np.ndarray, robot_xyyaw, box_world_xyyaw, rpy=(0.0, 0.0, 0.0)):
    """Optical-frame points -> box frame, z offset still unknown (torso assumed at box z=0)."""
    r, p, _ = rpy
    T_torso_up = T(rpy_to_R(r, p, 0.0))             # IMU roll/pitch: level the torso
    T_world_torso = T_2d(*robot_xyyaw) @ T_torso_up
    T_box_world = inv(T_2d(*box_world_xyyaw))
    M = T_box_world @ T_world_torso @ T_TORSO_OPT
    return (M[:3, :3] @ pts_opt.T).T + M[:3, 3]


def estimate(depth_mm, intr, robot_xyyaw, box_world_xyyaw, rpy=(0.0, 0.0, 0.0), step: int = 3,
             slab_above_base: float = 0.02, z_off_prior: float | None = None) -> SlabEstimate | None:
    pts = to_box_frame(backproject(depth_mm, intr, step), robot_xyyaw, box_world_xyyaw, rpy)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    inside = (x > -0.05) & (x < BOX_L + 0.05) & (y > -0.05) & (y < BOX_W + 0.05)
    if inside.sum() < 100:
        return None
    px, py, pz = x[inside], y[inside], z[inside]
    # rim ring footprint, 1 cm in from both edges of the 5 cm rim
    on_rim = ((px > 0.01) & (px < BOX_L - 0.01) & (py > 0.01) & (py < BOX_W - 0.01)
              & ~((px > RIM - 0.01) & (px < BOX_L - RIM + 0.01) & (py > RIM - 0.01) & (py < BOX_W - RIM + 0.01)))
    n_rim = int(on_rim.sum())
    interior = (px > RIM) & (px < BOX_L - RIM) & (py > RIM) & (py < BOX_W - RIM)
    if n_rim >= 30:
        z_off = float(np.median(pz[on_rim]))
    elif z_off_prior is not None:
        z_off = z_off_prior
    else:
        # fall back on the cavity base: lowest 20 % of interior points should sit at -CAV_D
        if interior.sum() < 50:
            return None
        z_off = float(np.percentile(pz[interior], 20)) + CAV_D
    pz = pz - z_off
    # 1 cm height map over the cavity: median per cell
    cx_ = px[interior] - RIM
    cy_ = py[interior] - RIM
    cz_ = pz[interior]
    nx, ny = int(round(CAV_L / CELL)), int(round(CAV_W / CELL))
    ix = np.clip((cx_ / CELL).astype(int), 0, nx - 1)
    iy = np.clip((cy_ / CELL).astype(int), 0, ny - 1)
    flat = iy * nx + ix
    order = np.argsort(flat)
    flat_s, z_s = flat[order], cz_[order]
    hmap = np.full(nx * ny, np.nan, np.float32)
    if len(flat_s):
        bounds = np.flatnonzero(np.diff(flat_s)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(flat_s)]])
        for s_, e_ in zip(starts, ends):
            hmap[flat_s[s_]] = np.median(z_s[s_:e_])
    hmap = hmap.reshape(ny, nx)
    seen = ~np.isnan(hmap)
    seen_frac = float(seen.mean())
    slab = seen & (hmap > -CAV_D + slab_above_base)
    n_seen, n_slab = int(seen.sum()), int(slab.sum())
    fill = n_slab / max(n_seen, 1)
    proud = float((hmap[slab] > 0.01).mean()) if n_slab else 0.0
    zm = float(hmap[slab].mean()) if n_slab else float("nan")
    zx = float(hmap[slab].max()) if n_slab else float("nan")
    rect = None
    if n_slab > 50:
        yy, xx = np.nonzero(slab)
        xy = np.stack([xx * CELL + CELL / 2 + RIM, yy * CELL + CELL / 2 + RIM], 1)
        yaw, (rcx, rcy), (L, W) = min_area_rect(xy)
        rect = (float(rcx), float(rcy), float(yaw), float(L), float(W))
    pts_box = np.stack([px[interior], py[interior], cz_], 1)
    if len(pts_box) > 20000:
        pts_box = pts_box[:: len(pts_box) // 20000 + 1]
    return SlabEstimate(z_off, n_rim, hmap, seen_frac, slab, fill, proud, zm, zx, rect, pts_box,
                        {"n_inside": int(inside.sum()), "n_interior": int(interior.sum()),
                         "n_slab_cells": n_slab, "n_seen_cells": n_seen})
