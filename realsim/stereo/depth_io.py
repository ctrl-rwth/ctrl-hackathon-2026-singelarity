"""Load stereo results (disparity .npy from run_stereo.py) as metric depth / point clouds.

Frames (all metric, metres):
    rect-left  : rectified left IR camera, K = K.txt (shared rectified K). Depth/disparity live here.
    raw-left   : physical left IR camera. calib Left.Rotation R maps raw -> rect: p_rect = R @ p_raw.
    rgb        : Texture (RGB) camera, unrectified 1280x960, K_rgb + 12-coef OpenCV distortion.
                 p_rgb = T_left_to_rgb @ p_raw  (calib.json derived; translation stored in mm).

    from stereo.depth_io import Recording
    rec = Recording("out/pairs/<rec>", method="sgbm")        # or "fs_23-51-11_hiera"
    for f in rec.frames(): ...                               # stem, frame, device_time_s, host_time_s
    z = rec.depth(stem)                                      # HxW float32 m, 0 = invalid
    xyz = rec.points(stem, zmax=3.0)                         # Nx3 in rect-left
    uv, zr = rec.project_to_rgb(xyz)                         # RGB pixel coords + depth in rgb frame
    rgbd = rec.depth_in_rgb(stem)                            # 960x1280 depth registered to RGB image

    python stereo/depth_io.py out/pairs/<rec> --method sgbm --stem 000041   # self-test + overlay jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_K(path: Path) -> tuple[np.ndarray, float]:
    lines = Path(path).read_text().split("\n")
    return np.array(lines[0].split(), dtype=np.float64).reshape(3, 3), float(lines[1])


def disp_to_depth(disp: np.ndarray, fx: float, baseline_m: float, min_disp: float = 0.5) -> np.ndarray:
    d = np.asarray(disp, dtype=np.float32)
    ok = np.isfinite(d) & (d > min_disp)
    return np.where(ok, fx * baseline_m / np.where(ok, d, 1), 0).astype(np.float32)


def depth_to_points(depth: np.ndarray, K: np.ndarray, zmin: float = 0.0, zmax: float = np.inf,
                    return_pixels: bool = False):
    """HxW depth -> Nx3 points (camera frame of K). Optionally also the Nx2 (u, v) pixel indices."""
    v, u = np.nonzero((depth > zmin) & (depth <= zmax))
    z = depth[v, u].astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], 1)
    return (pts, np.stack([u, v], 1)) if return_pixels else pts


class Recording:
    def __init__(self, rec_dir: str | Path, method: str = "sgbm"):
        self.dir = Path(rec_dir)
        self.method = method
        self.K, self.baseline_m = read_K(self.dir / "K.txt")
        self.export = json.loads((self.dir / "export.json").read_text())
        c = json.loads((self.dir / "calib.json").read_text())

        def m(src, key, shape):
            return np.array(c["sources"][src][key]["values"], dtype=np.float64).reshape(shape)

        self.R_rect_from_raw = m("Left", "Rotation", (3, 3))
        T = np.array(c["derived"]["T_left_to_rgb"], dtype=np.float64)
        self.R_rgb_from_raw, self.t_rgb_from_raw = T[:3, :3], T[:3, 3] / 1000.0  # mm -> m
        # rect-left -> rgb in one step: p_rgb = R @ p_rect + t
        self.R_rgb_from_rect = self.R_rgb_from_raw @ self.R_rect_from_raw.T
        self.t_rgb_from_rect = self.t_rgb_from_raw
        self.K_rgb = np.array(c["derived"]["K_rgb"], dtype=np.float64)
        self.dist_rgb = m("Texture", "Distortion", (-1,))
        self.rgb_size = (int(c["sources"]["Texture"]["IntrinsicWidth"]), int(c["sources"]["Texture"]["IntrinsicHeight"]))

    # ---- frame listing -------------------------------------------------------------------------
    def frames(self, with_depth_only: bool = True) -> list[dict]:
        """export.json frames (stem, frame, device_time_s, host_time_s); optionally only those with disparity."""
        fr = self.export["frames"]
        if with_depth_only:
            fr = [f for f in fr if (self.dir / self.method / "disp" / f"{f['stem']}.npy").exists()]
        return fr

    # ---- per-frame data -------------------------------------------------------------------------
    def disparity(self, stem: str) -> np.ndarray:
        return np.load(self.dir / self.method / "disp" / f"{stem}.npy")

    def depth(self, stem: str, min_disp: float = 0.5) -> np.ndarray:
        return disp_to_depth(self.disparity(stem), self.K[0, 0], self.baseline_m, min_disp)

    def left(self, stem: str) -> np.ndarray:
        return cv2.imread(str(self.dir / "left" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)

    def rgb(self, stem: str) -> np.ndarray | None:
        p = self.dir / "rgb" / f"{stem}.jpg"
        return cv2.imread(str(p)) if p.exists() else None

    def points(self, stem: str, zmin: float = 0.1, zmax: float = 5.0, return_pixels: bool = False):
        """Point cloud in rect-left frame (m)."""
        return depth_to_points(self.depth(stem), self.K, zmin, zmax, return_pixels)

    # ---- RGB registration ----------------------------------------------------------------------
    def set_rgb_extrinsic(self, T_rgb_rect) -> None:
        """Override the rect-left -> RGB transform (p_rgb = T @ p_rect, metres). The device calib's
        T_left_to_rgb is ~1.2 deg / 25 mm off for this GM461; use camera_pose.json's T_rgb_rect_global."""
        T = np.asarray(T_rgb_rect, dtype=np.float64)
        self.R_rgb_from_rect, self.t_rgb_from_rect = T[:3, :3], T[:3, 3]

    def rect_to_rgb(self, pts_rect: np.ndarray) -> np.ndarray:
        return pts_rect @ self.R_rgb_from_rect.T + self.t_rgb_from_rect

    def project_to_rgb(self, pts_rect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nx3 rect-left points -> (Nx2 distorted RGB pixel coords, N depth in rgb frame)."""
        p = self.rect_to_rgb(pts_rect)
        uv, _ = cv2.projectPoints(p.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K_rgb, self.dist_rgb)
        return uv.reshape(-1, 2), p[:, 2]

    def depth_in_rgb(self, stem: str, zmax: float = 5.0) -> np.ndarray:
        """Sparse-ish depth image (m) aligned with the raw RGB jpg; z-buffered nearest point, 0 = none."""
        W, H = self.rgb_size
        uv, z = self.project_to_rgb(self.points(stem, zmax=zmax))
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)
        u, v, z = u[ok], v[ok], z[ok]
        order = np.argsort(-z)  # write far first, near last -> nearest wins
        out = np.zeros((H, W), np.float32)
        out[v[order], u[order]] = z[order]
        return out


def _selftest(rec_dir: Path, method: str, stem: str | None) -> None:
    rec = Recording(rec_dir, method)
    fr = rec.frames()
    print(f"{rec_dir.name}: {len(fr)} frames with {method} depth, "
          f"dt median {np.median(np.diff([f['device_time_s'] for f in fr])):.3f} s")
    stem = stem or fr[len(fr) // 2]["stem"]
    z = rec.depth(stem)
    H, W = z.shape
    ok = z > 0
    print(f"frame {stem}: valid {ok.mean():.2f}, depth p5/50/95 {np.percentile(z[ok], [5, 50, 95]).round(3)} m, "
          f"centre 21x21 median {np.median(z[H//2-10:H//2+11, W//2-10:W//2+11][ok[H//2-10:H//2+11, W//2-10:W//2+11]]):.3f} m")
    xyz = rec.points(stem)
    print(f"points: {len(xyz)}, bbox min {xyz.min(0).round(2)} max {xyz.max(0).round(2)}")
    # round-trip: rect points -> raw -> rgb -> back must be identity
    p_raw = xyz[:1000] @ rec.R_rect_from_raw
    assert np.allclose(p_raw @ rec.R_rect_from_raw.T, xyz[:1000])
    d_rgb = rec.depth_in_rgb(stem)
    print(f"depth_in_rgb: {d_rgb.shape}, filled {(d_rgb > 0).mean():.2f}, "
          f"median {np.median(d_rgb[d_rgb > 0]):.3f} m, |t_left_to_rgb| {np.linalg.norm(rec.t_rgb_from_rect)*1000:.1f} mm")
    img = rec.rgb(stem)
    if img is not None:
        zz = np.clip((d_rgb - 0.5) / 2.5, 0, 1)
        col = cv2.applyColorMap((255 - zz * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        m = d_rgb > 0
        over = img.copy()
        over[m] = (0.5 * img[m] + 0.5 * col[m]).astype(np.uint8)
        outp = rec_dir / method / f"rgb_overlay_{stem}.jpg"
        cv2.imwrite(str(outp), np.hstack([img, over])[::2, ::2])
        print(f"overlay written: {outp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec", type=Path)
    ap.add_argument("--method", default="sgbm")
    ap.add_argument("--stem")
    a = ap.parse_args()
    _selftest(a.rec, a.method, a.stem)
