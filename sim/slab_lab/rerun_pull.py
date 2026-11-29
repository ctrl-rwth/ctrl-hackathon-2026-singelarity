"""Record the G1 pinch grasp + pull on the soft slab into rerun (.rrd): robot, table, deforming slab, plots, events.

    .venv-mj4/bin/python -m sim.slab_lab.rerun_pull                      # -> runs/rerun/slab_pinch_pull.rrd
    .venv-mj4/bin/rerun runs/rerun/slab_pinch_pull.rrd                   # scrub the timeline, orbit the 3D scene
    .venv-mj4/bin/python -m sim.slab_lab.rerun_pull --spawn              # live in a new viewer window

Robot and rigid geoms go through the team's recorder (viz/mjrr.py, wraps mujoco.mj_step). mjrr does not know
MuJoCo flex bodies, so the slab is logged here as a Mesh3D per frame from the flex's boundary triangles.
"""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import mujoco
import numpy as np
import rerun as rr

from sim.slab_lab import robot_pull as R
from sim.slab_lab import sandwich as S
from viz import mjrr


def shell_triangles(m, flex):
    """Boundary triangles of a dim-3 flex, as local vertex ids."""
    adr, num = m.flex_shelldataadr[flex], m.flex_shellnum[flex]
    return np.array(m.flex_shell[adr:adr + 3 * num]).reshape(-1, 3)


def normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/rerun/slab_pinch_pull.rrd"))
    ap.add_argument("--spawn", action="store_true")
    ap.add_argument("--thickness", type=float, default=0.058)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--tray", action="store_true", help="real tray, slab shifted onto the near rim and tilted (best run)")
    ap.add_argument("--across-cm", type=float, default=-9.0, help="--tray: slab centre beyond the cavity centre, cm")
    a = ap.parse_args()
    if abs(a.thickness - S.T) > 1e-6:
        S.MASS, S.T = S.MASS * a.thickness / S.T, a.thickness
    if a.tray:
        S.MASS, S.L = S.MASS * (S.L - 0.012) / S.L, S.L - 0.012          # as tray_pull: ends clear the end rails
        if a.out == ap.get_default("out"):
            a.out = Path("runs/rerun/slab_tray_pull.rrd")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="slab_lab_pinch_pull", out=None if a.spawn else str(a.out), spawn=a.spawn)
    recorder = mjrr.Recorder(fps=30)
    recorder.install()

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        if a.tray:
            from sim.slab_lab import tray_pull as TP
            sim = TP.TraySlabSim(across=a.across_cm / 100.0, standoff=0.34)
        else:
            sim = R.SoftSlabSim(edge_inward=0.06, table_up=0.05, table_front=0.15)
    m, d = sim.robot.model, sim.robot.data
    tris = shell_triangles(m, sim.flex)
    c0 = sim.slab().mean(axis=0).copy()
    tick, state = sim.robot.tick, {"next": 0.0, "caption": None}

    def logging_tick():
        tick()
        if d.time < state["next"]:
            return
        state["next"] = d.time + 1.0 / a.fps
        v = sim.slab().astype(np.float32)
        rr.set_time("sim_time", duration=d.time)
        rr.log("sim/slab", rr.Mesh3D(vertex_positions=v, triangle_indices=tris, vertex_normals=normals(v, tris),
                                     albedo_factor=[184, 153, 107, 255]))
        rr.log("plots/slab_shift_cm", rr.Scalars(100 * float(v[:, 0].mean() - c0[0])))
        if sim.caption != state["caption"]:
            state["caption"] = sim.caption
            rr.log("events/stage", rr.TextLog(sim.caption))
    sim.robot.tick = logging_tick
    sim.caption = ""

    args = argparse.Namespace(edge=0.06, x=0.22, curl=1.2, thumb_yaw=1.0, thumb_open=0.0, thumb_close=0.5, pull=0.08,
                              pull_speed=0.7, lift_in_pull=0.0, gain=4.0, table_up=0.05, table_front=0.15,
                              back_off=0.11, reach=-0.035, h_offset=0.0, release="lift", video=None)
    if a.tray:                       # best tilted-slab run: thumb first, looser curl, shorter reach, edge measured
        e = sim.edge(args.x)
        args.edge, args.table_up = e["inward"], e["mid"] - S.T / 2
        args.curl, args.thumb_close, args.reach, args.thumb_first = 0.9, 0.6, -0.02, True
    with contextlib.redirect_stderr(io.StringIO()):
        res = R.pinch_pull(sim, args)
    recorder.finish()
    print("stages (slab shift cm, - = towards the robot):", res.get("stages_cm"))
    print("recording:", "live viewer" if a.spawn else a.out)


if __name__ == "__main__":
    main()
