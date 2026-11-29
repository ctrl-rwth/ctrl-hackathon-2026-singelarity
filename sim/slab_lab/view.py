"""Open the soft-slab scene in MuJoCo's interactive viewer, with the G1 held at a stage of the pinch grasp.

    .venv-mj4/bin/python -m sim.slab_lab.view                 # at the grasp (hands closed on the edge)
    .venv-mj4/bin/python -m sim.slab_lab.view --stage start   # arms at the waiting pose
    .venv-mj4/bin/python -m sim.slab_lab.view --stage pulled  # after the pull, before letting go

Mouse: left-drag orbit, right-drag pan, scroll zoom, double-click a body to select, Ctrl+right-drag to pull on it.
Space pauses/resumes. The arms hold their pose with stiff position servos (the real controller is not running here).
"""
import argparse
import contextlib
import io

import mujoco
import mujoco.viewer
import numpy as np

import g1_arms as g
from sim.slab_lab import robot_pull as R
from sim.slab_lab import sandwich as S


class Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="grasp", choices=["start", "grasp", "pulled"])
    ap.add_argument("--thickness", type=float, default=0.058)
    a = ap.parse_args()
    if abs(a.thickness - S.T) > 1e-6:
        S.MASS, S.T = S.MASS * a.thickness / S.T, a.thickness
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        sim = R.SoftSlabSim(edge_inward=0.06, table_up=0.05, table_front=0.15)
    if a.stage != "start":
        calls, orig = {"n": 0}, R._set_fingers
        stop_at = 2 if a.stage == "grasp" else 3          # 1 open, 2 close, 3 thumb off (right after the pull)

        def spy(s, side, value, **kw):
            calls["n"] += 1
            if calls["n"] == stop_at and a.stage == "pulled":
                raise Stop
            orig(s, side, value, **kw)
            if calls["n"] == stop_at:
                raise Stop
        R._set_fingers = spy
        args = argparse.Namespace(edge=0.06, x=0.22, curl=1.2, thumb_yaw=1.0, thumb_open=0.0, thumb_close=0.5, pull=0.08,
                                  pull_speed=0.7, lift_in_pull=0.0, gain=4.0, table_up=0.05, table_front=0.15,
                                  back_off=0.11, reach=-0.035, h_offset=0.0, release="lift", video=None)
        with contextlib.redirect_stderr(io.StringIO()), contextlib.suppress(Stop):
            R.pinch_pull(sim, args)
    m, d = sim.robot.model, sim.robot.data
    d.qfrc_applied[:] = 0
    for name, kp in zip(g.JOINTS, g.KP):                   # hold the arms where they are
        act = m.actuator(name).id
        m.actuator_gainprm[act, 0] = 4 * kp
        m.actuator_biasprm[act, 1] = -4 * kp
        d.ctrl[act] = d.qpos[m.joint(f"{name}_joint").qposadr[0]]
    print(f"viewer open at stage '{a.stage}' (slab {100 * S.T:.1f} cm thick). Close the window to quit.", flush=True)
    mujoco.viewer.launch(m, d)


if __name__ == "__main__":
    main()
