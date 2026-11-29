"""Read Percipio GM461 recordings (rerun .rrd + calib.json) and rectify the IR pair.

Recording folder layout (written by the booth capture tool):
    <rec>/recording.rrd   entities /left, /right (uint16 IR, 10-bit << 6), /rgb (JPEG)
    <rec>/calib.json      per-sensor Intrinsic / Distortion(12) / Rotation / Intrinsic2 (rectified K)
    <rec>/frames.csv      frame_index, device_timestamp_us, host_unix_time, ...
    <rec>/K_quality.txt   FoundationStereo intrinsic file (rectified K, baseline in m)

The rectified frame is the device's own: R = calib Rotation, P = Intrinsic2, same
for left and right, so disparity d gives depth Z = fx * baseline / d in the
rectified-left camera frame.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class StereoCalib:
    K_rect: np.ndarray  # 3x3, shared by rectified left and right
    baseline_m: float
    size: tuple[int, int]  # (width, height)
    maps_left: tuple[np.ndarray, np.ndarray]
    maps_right: tuple[np.ndarray, np.ndarray]
    T_left_to_rgb: np.ndarray  # 4x4, translation in mm (device convention)
    K_rgb: np.ndarray
    raw: dict

    @property
    def fx(self) -> float:
        return float(self.K_rect[0, 0])

    def depth_from_disparity(self, disp: np.ndarray, min_disp: float = 0.5) -> np.ndarray:
        """Depth in metres; 0 where disparity is invalid."""
        d = np.asarray(disp, dtype=np.float32)
        ok = np.isfinite(d) & (d > min_disp)
        return np.where(ok, self.fx * self.baseline_m / np.where(ok, d, 1), 0).astype(np.float32)

    def write_fs_intrinsics(self, path: Path) -> None:
        """FoundationStereo K.txt: line 1 = flattened 3x3 K, line 2 = baseline (m)."""
        path.write_text(" ".join(f"{v:.6f}" for v in self.K_rect.ravel()) + f"\n{self.baseline_m:.6f}\n")


def load_calib(rec_dir: Path) -> StereoCalib:
    c = json.loads((Path(rec_dir) / "calib.json").read_text())

    def m(src: str, key: str, shape):
        return np.array(c["sources"][src][key]["values"], dtype=np.float64).reshape(shape)

    w = int(c["sources"]["Left"]["IntrinsicWidth"])
    h = int(c["sources"]["Left"]["IntrinsicHeight"])
    P_l, P_r = m("Left", "Intrinsic2", (3, 3)), m("Right", "Intrinsic2", (3, 3))
    if not np.allclose(P_l, P_r):
        raise ValueError("left/right rectified intrinsics differ; expected a shared rectified K")
    maps = {}
    for side in ("Left", "Right"):
        maps[side] = cv2.initUndistortRectifyMap(
            m(side, "Intrinsic", (3, 3)), m(side, "Distortion", (12,)), m(side, "Rotation", (3, 3)),
            m(side, "Intrinsic2", (3, 3)), (w, h), cv2.CV_32FC1)
    d = c["derived"]
    return StereoCalib(K_rect=P_l, baseline_m=float(d["baseline_m"]), size=(w, h),
                       maps_left=maps["Left"], maps_right=maps["Right"],
                       T_left_to_rgb=np.array(d["T_left_to_rgb"]), K_rgb=np.array(d["K_rgb"]), raw=c)


@dataclass
class Frame:
    index: int  # rerun 'frame' timeline value
    device_time_s: float
    host_time_s: float
    left: np.ndarray  # uint16, 10-bit value << 6, unrectified
    right: np.ndarray
    rgb_jpeg: bytes | None


def iter_frames(rec_dir: Path) -> Iterator[Frame]:
    """Yield frames in order. Requires rerun-sdk 0.44 + datafusion 54 (see pyproject)."""
    from rerun.chunk import RrdReader  # local import: only the exporter needs rerun

    tbl = RrdReader(str(Path(rec_dir) / "recording.rrd")).stream().collect().reader("frame").to_arrow_table()
    cols = tbl.column_names
    fr = tbl.column("frame").to_pylist()
    dev = tbl.column("device_time").cast("int64").to_pylist() if "device_time" in cols else [None] * len(fr)
    host = tbl.column("host_time").cast("int64").to_pylist() if "host_time" in cols else [None] * len(fr)
    lbuf, rbuf = tbl.column("/left:Image:buffer"), tbl.column("/right:Image:buffer")
    lfmt = tbl.column("/left:Image:format").to_pylist()
    rgb = tbl.column("/rgb:EncodedImage:blob").to_pylist() if "/rgb:EncodedImage:blob" in cols else [None] * len(fr)
    for i in range(len(fr)):
        lb, rb = lbuf[i].as_py(), rbuf[i].as_py()
        if not lb or not rb:
            continue
        f = lfmt[i][0]
        shape = (f["height"], f["width"])
        yield Frame(
            index=int(fr[i]),
            device_time_s=(dev[i] or 0) / 1e9,
            host_time_s=(host[i] or 0) / 1e9,
            left=np.frombuffer(bytes(lb[0]), np.uint16).reshape(shape),
            right=np.frombuffer(bytes(rb[0]), np.uint16).reshape(shape),
            rgb_jpeg=bytes(rgb[i][0]) if rgb[i] else None,
        )


def to_8bit_pair(left16: np.ndarray, right16: np.ndarray, pct: float = 99.5) -> tuple[np.ndarray, np.ndarray]:
    """10-bit IR -> 8-bit with ONE shared gain for both images (stereo needs equal photometry)."""
    l10, r10 = (left16 >> 6).astype(np.float32), (right16 >> 6).astype(np.float32)
    hi = max(float(np.percentile(np.concatenate([l10[::4, ::4].ravel(), r10[::4, ::4].ravel()]), pct)), 1.0)
    g = 255.0 / hi
    return (np.clip(l10 * g, 0, 255).astype(np.uint8), np.clip(r10 * g, 0, 255).astype(np.uint8))


def rectify(calib: StereoCalib, left8: np.ndarray, right8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lr = cv2.remap(left8, *calib.maps_left, cv2.INTER_LINEAR)
    rr = cv2.remap(right8, *calib.maps_right, cv2.INTER_LINEAR)
    return lr, rr


def rectification_error_px(left_rect: np.ndarray, right_rect: np.ndarray) -> tuple[int, float]:
    """ORB matches -> (n inliers, median |dy|). Should be < 0.5 px for good rectification."""
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(left_rect, None)
    k2, d2 = orb.detectAndCompute(right_rect, None)
    if d1 is None or d2 is None:
        return 0, float("nan")
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    dy = np.array([k1[m.queryIdx].pt[1] - k2[m.trainIdx].pt[1] for m in ms])
    dx = np.array([k1[m.queryIdx].pt[0] - k2[m.trainIdx].pt[0] for m in ms])
    good = (np.abs(dy) < 5) & (dx > 0)
    return int(good.sum()), float(np.median(np.abs(dy[good]))) if good.any() else float("nan")
