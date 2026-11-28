"""Live world model for the tray + slab: one box-frame height map fed by every depth source, one slab fit.

Runs in its own thread (~3 Hz) so the 50 Hz control loop only hands over data and reads results:
    wm = WorldModel(ext=ExtCamClient(...), log=True); wm.start()
    wm.submit_head(depth_mm, intr, T_box_opt, t)     # head camera frame + its pose in the box frame (cheap, non-blocking)
    wm.slab()                                         # newest fused slab estimate (dict) or None

Sources:
  head camera  depth placed with the fused robot pose and torso tilt; rim levelling per frame removes most height /
               tilt error (frames without rim in view are dropped). A running torso-height estimate is learned from
               the levelling offset, so the initial guess only has to be within ~12 cm.
  external     grids from scripts/extcam_server.py (GM461, static camera, pose from the tags), already in the box frame.
Each cell keeps the newest observation from either source; fit_slab (g1/slabtrack.py) runs on the merged map.
"""
import math
import threading
import time

import numpy as np

from . import slabtrack as st
from .slab import backproject

TORSO_TILT_OFFSET = (math.radians(-0.7), math.radians(4.0))   # torso roll/pitch vs IMU+waist (walk03, vs tags)


def torso_tilt(rpy, q):
    """Torso roll/pitch (rad) from the pelvis IMU and the waist joints (q indices 13 roll, 14 pitch)."""
    return rpy[0] + q[13] + TORSO_TILT_OFFSET[0], rpy[1] + q[14] + TORSO_TILT_OFFSET[1]


class WorldModel(threading.Thread):
    def __init__(self, ext=None, log: bool = True, period: float = 0.3, keep_s: float = 3.0, z_torso0: float = -0.05):
        super().__init__(daemon=True)
        self.ext, self.do_log, self.period = ext, log, period
        self.hm = st.HeightMap(keep_s=keep_s, alpha=0.5)
        self._lock = threading.Lock()
        self._head = None                  # latest (depth, intr, T_box_opt, t)
        self._slab = None
        self.prior = None
        self.z_torso = z_torso0            # torso origin height above the rim top (m), refined from rim levelling
        self.z_torso_ok = False
        self.t_src = {"head": -1e9, "ext": -1e9}
        self.n_fit = 0
        self.ext_pose = None
        self._halt = threading.Event()

    # -- producer side (control loop) -----------------------------------------------------
    def submit_head(self, depth, intr, T_box_opt, t):
        with self._lock:
            self._head = (depth, intr, np.asarray(T_box_opt, float), t)

    def slab(self):
        with self._lock:
            return None if self._slab is None else dict(self._slab)

    def stop(self):
        self._halt.set()

    # -- worker ------------------------------------------------------------------------------
    def run(self):
        while not self._halt.is_set():
            t0 = time.time()
            try:
                self._tick()
            except Exception as e:                         # never take the robot down because of the world model
                print(f"[worldmodel] {type(e).__name__}: {e}")
            self._halt.wait(max(0.0, self.period - (time.time() - t0)))

    def _tick(self):
        now = time.time()
        used = []
        m = self.ext.take() if self.ext is not None else None
        if m is not None and m.grid is not None:
            self.hm.merge(m.grid, m.t)
            self.t_src["ext"] = m.t; self.ext_pose = m.T_box_cam; used.append("ext")
            if self.do_log:
                self._log_ext(m)
        with self._lock:
            h, self._head = self._head, None
        if h is not None:
            depth, intr, T_box_opt, t = h
            T_box_opt = T_box_opt.copy(); T_box_opt[2, 3] = self.z_torso + T_box_opt[2, 3]     # caller passes z relative to the torso
            po = backproject(depth, intr, step=4, z_max=2.0)
            pts = (T_box_opt[:3, :3] @ po.T).T + T_box_opt[:3, 3]
            lev = st.rim_level(pts, tol_z=0.05 if self.z_torso_ok else 0.12)
            if lev is not None:
                inb = (pts[:, 0] > 0) & (pts[:, 0] < st.BOX_L) & (pts[:, 1] > 0) & (pts[:, 1] < st.BOX_W)
                c0 = float(np.median(lev(pts[inb, 0], pts[inb, 1]))) if inb.any() else lev(st.BOX_L / 2, st.BOX_W / 2)   # over what is seen
                self.z_torso -= 0.3 * c0 if self.z_torso_ok else c0          # learn the torso height from the rim
                self.z_torso_ok = True
                if abs(c0) > 0.04:
                    return          # still settling (wide search band can lock onto the wrong plane): don't map this frame
                pts[:, 2] -= lev(pts[:, 0], pts[:, 1])
                fm = st.HeightMap(keep_s=1e9, alpha=1.0); fm.add(pts[pts[:, 2] < 0.25], 0.0)
                self.hm.merge(np.where(fm.live(0.0), fm.z, np.nan), t)
                self.t_src["head"] = t; used.append("head")
        if not used:
            return
        fit = st.fit_slab(self.hm, now, self.prior)
        if fit and "cx" in fit:
            self.prior = fit
            fit = dict(fit)
            fit["t"] = now
            fit["sources"] = [k for k, ts in self.t_src.items() if now - ts < self.hm.keep_s]
            with self._lock:
                self._slab = fit
            self.n_fit += 1
        if self.do_log:
            self._log_fused(fit, now)

    # -- logging (this thread has its own rerun time context) ----------------------------------
    def _log_ext(self, m):
        import rerun as rr
        from .geometry import quat_xyzw
        rr.set_time("wall", timestamp=m.t)
        T = m.T_box_cam
        rr.log("world/box/ext_cam", rr.Transform3D(translation=T[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T[:3, :3]))))
        rr.log("world/box/ext_cam", rr.Pinhole(image_from_camera=m.K_rgb, resolution=list(m.rgb_wh), image_plane_distance=0.3))
        if m.jpeg:
            rr.log("world/box/ext_cam/rgb", rr.EncodedImage(contents=m.jpeg, media_type="image/jpeg"))
        if m.depth_png:
            import cv2
            d = cv2.imdecode(np.frombuffer(m.depth_png, np.uint8), cv2.IMREAD_UNCHANGED)
            if d is not None:
                rr.log("ext/depth", rr.DepthImage(d, meter=1000.0, colormap="turbo"))
        if m.cloud is not None and len(m.cloud):
            zc = np.clip((m.cloud[:, 2] + 0.15) / 0.3, 0, 1)
            rr.log("world/box/ext_cloud", rr.Points3D(m.cloud, radii=0.003,
                                                      colors=np.stack([255 * zc, 200 * (1 - np.abs(zc - 0.5) * 2), 255 * (1 - zc)], 1).astype(np.uint8)))
        if m.slab and "cx" in m.slab:
            rr.log("stats/ext/slab_top_cm", rr.Scalars([m.slab["top"] * 100]))
        rr.log("stats/ext/lag_ms", rr.Scalars([(m.t_rx - m.t) * 1000, m.proc_ms]))

    def _log_fused(self, fit, now):
        import rerun as rr
        from .geometry import quat_xyzw, rpy_to_R
        rr.set_time("wall", timestamp=now)
        live = self.hm.live(now); z = self.hm.z
        img = np.full(z.shape + (3,), 30, np.uint8)
        vv = np.clip((z[live] + st.SLAB_T) / (st.SLAB_T + 0.10), 0, 1)
        img[live] = np.stack([255 * vv, 255 * (1 - np.abs(vv - 0.5) * 2), 255 * (1 - vv)], 1).astype(np.uint8)
        rr.log("slab/fused_heightmap", rr.Image(img[::-1]))
        rr.log("stats/slab/head_z_torso", rr.Scalars([self.z_torso]))
        if not fit or "cx" not in fit:
            rr.log("world/box/slab_fused", rr.Clear(recursive=True))
            return
        R3 = rpy_to_R(math.radians(fit["tilt_v"]), -math.radians(fit["tilt_u"]), fit["yaw"])
        rr.log("world/box/slab_fused", rr.Transform3D(translation=[fit["cx"], fit["cy"], fit["top"]], rotation=rr.Quaternion(xyzw=quat_xyzw(R3))))
        rr.log("world/box/slab_fused/block", rr.Boxes3D(centers=[[0, 0, -st.SLAB_T / 2]], half_sizes=[[st.SLAB_L / 2, st.SLAB_W / 2, st.SLAB_T / 2]],
                                                        colors=[[255, 230, 80]],
                                                        labels=[f"slab [{'+'.join(fit['sources'])}] {'IN TRAY ' if fit.get('in_tray') else ''}"
                                                                f"top {fit['top']*100:+.1f} cm, offset {fit['dx']*100:+.1f}/{fit['dy']*100:+.1f}, yaw {math.degrees(fit['yaw']):+.1f}"]))
        rr.log("stats/slab/top_cm", rr.Scalars([fit["top"] * 100]))
        rr.log("stats/slab/offset_cm", rr.Scalars([fit["dx"] * 100, fit["dy"] * 100]))
        rr.log("stats/slab/yaw_deg", rr.Scalars([math.degrees(fit["yaw"])]))
        rr.log("stats/slab/sources", rr.Scalars([1.0 if "head" in fit["sources"] else 0.0, 1.0 if "ext" in fit["sources"] else 0.0]))
