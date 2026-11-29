"""Render the slab-lab tests to mp4 (run with .venv-mj4): bottle, overhang droop, flat vs claw press-and-drag.

    .venv-mj4/bin/python -m sim.slab_lab.video            # -> runs/videos/slab_lab_*.mp4
"""
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from sim.slab_lab import sandwich as S

OUT = Path("runs/videos")
P = dict(S.DEFAULT, count=[9, 19, 3], dt=0.002, vert_damping=0.0, damping=0.01)
FPS, W, H = 25, 960, 540


class Recorder:
    def __init__(self, path, lookat, distance, azimuth, elevation, caption):
        self.path, self.caption, self.r, self.ff = path, caption, None, None
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.next_t = 0.0

    def __call__(self, m, d):
        if d.time < self.next_t:
            return
        self.next_t += 1.0 / FPS
        if self.r is None:
            m.vis.global_.offwidth, m.vis.global_.offheight = W, H
            self.r = mujoco.Renderer(m, H, W)
            self.ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                        "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                                        "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        self.r.update_scene(d, self.cam)
        self.ff.stdin.write(self.r.render().tobytes())

    def close(self):
        if self.ff:
            self.ff.stdin.close()
            self.ff.wait()
            self.r.close()


def record(name, fn, **cam):
    rec = Recorder(OUT / f"slab_lab_{name}.mp4", **cam, caption=name)
    orig = S.simulate

    def simulate(m, d, seconds, ctrl=None):
        for _ in range(int(seconds / m.opt.timestep)):
            if ctrl is not None:
                ctrl(d)
            mujoco.mj_step(m, d)
            rec(m, d)
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not np.isfinite(d.qpos).all():
                return False
        return True
    S.simulate = simulate
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            res = fn()
    finally:
        S.simulate = orig
        rec.close()
    print(name, "->", json.dumps(res), flush=True)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["bottle", "droop40", "flat", "claw"]
    if "bottle" in which:
        record("bottle", lambda: S.bottle(P), lookat=(0, 0, 0.08), distance=1.3, azimuth=60, elevation=-22)
    if "droop40" in which:
        record("droop40", lambda: S.droop(P, 0.40), lookat=(0, 0.3, 0.0), distance=1.8, azimuth=10, elevation=-12)
    for hand in ("flat", "claw"):
        if hand in which:
            record(hand, lambda hand=hand: S.press_drag(P, hand), lookat=(-0.2, 0, 0.08), distance=0.9, azimuth=75, elevation=-18)


if __name__ == "__main__":
    main()
