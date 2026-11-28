"""Does the slab catch on the rail? Derck's slab (rigid across) next to the bending one, in rerun.

    python -m viz.slab_catch                       recording in runs/rerun/slab-catch-<time>.rrd
    python -m viz.slab_catch --spawn --friction 1.0

Three tests, each with both slab models side by side (rigid left, bending right of each pair):

    pull     the slab lies across the cavity on both long rails, turned 12 degrees; a pull towards
             the robot through its centre of mass ramps from 0 to 25 N (the hand's push limit) over
             6 s, then holds. On the rig a slab that sags into the cavity cannot be slid out.
    tilt-across, tilt-along
             the same pose, the whole tray tilted at 3 degrees per second (gravity turned, so the
             tray stays level on screen; the arrow shows "down"), until the slab has slid 5 cm. The
             rig's slab slid off at 54 degrees.

Plots: how far each slab has moved and the lowest point of its underside below the rim; the
events panel gives the angle or force at which each one started to slide.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import rerun as rr

from viz import mjrr

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--out", type=Path)
    where.add_argument("--spawn", action="store_true")
    parser.add_argument("--friction", type=float, default=1.0, help="Timber friction (slab on rails)")
    parser.add_argument("--yaw-deg", type=float, default=12.0)
    parser.add_argument("--seconds", type=float, default=25.0, help="After settling; tilt reaches 75 deg")
    args = parser.parse_args()

    out = args.out
    if not (out or args.spawn):
        out = REPO / "runs" / "rerun" / f"slab-catch-{datetime.now().strftime('%Y%m%d-%H%M%S')}.rrd"
        out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="singelarity_slab_catch", out=out, spawn=args.spawn)
    recorder = mjrr.Recorder(fps=30, scenes=6, spacing=2.2).install()

    import mujoco
    import slab_env as se

    tests = [(test, slab) for test in ("pull", "tilt-across", "tilt-along") for slab in ("rigid", "bends")]
    scenes = []
    for test, slab in tests:
        env = se.SlabEnv("front", noise=False, slab=slab)
        m, d = env.model, env.data
        m.geom_friction[env.tray_geoms, 0] = args.friction
        yaw = np.radians(args.yaw_deg)
        mujoco.mj_resetData(m, d)
        d.qpos[env.slab_q:env.slab_q + 7] = (*se.TARGET, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        mujoco.mj_forward(m, d)
        scenes.append({"test": test, "slab": slab, "env": env, "m": m, "d": d, "start": None, "moved_at": None,
                       "stream": recorder.stream(m, d), "mass": m.body_mass[env.slab_bodies].copy()})

    settle, dt = 2.0, scenes[0]["m"].opt.timestep
    steps = int((settle + args.seconds) / dt)
    for k in range(steps):
        t = k * dt
        for s in scenes:
            m, d, env = s["m"], s["d"], s["env"]
            if t >= settle and s["start"] is None:
                s["start"] = d.xpos[env.slab].copy()
                s["stream"].event("events", f"{s['test']} / {s['slab']}: settled, belly "
                                  f"{100 * (env.rim - lowest(m, d)):.1f} cm below the rim", kind="text")
            active = t - settle
            if s["test"] == "pull" and active > 0:
                force = min(25.0, 25.0 * active / 6.0)
                share = s["mass"] / s["mass"].sum()
                d.xfrc_applied[env.slab_bodies, 1] = -force * share
                s["value"] = force
            elif s["test"].startswith("tilt") and active > 0:
                angle = np.radians(min(80.0, 3.0 * active))
                g = 9.81
                m.opt.gravity[:] = (0, -g * np.sin(angle), -g * np.cos(angle)) if s["test"] == "tilt-across" else \
                    (-g * np.sin(angle), 0, -g * np.cos(angle))
                s["value"] = np.degrees(angle)
            mujoco.mj_step(m, d)
            if s["start"] is not None and k % 15 == 0:
                moved = float(np.linalg.norm(d.xpos[env.slab, :2] - s["start"][:2]))
                name = f"{s['test']}/{s['slab']}"
                s["stream"].event(f"plots/moved_cm/{name}", 100 * moved)
                s["stream"].event(f"plots/belly_below_rim_cm/{name}", 100 * (env.rim - lowest(m, d)))
                if s["test"] == "pull":
                    s["stream"].event("plots/pull_N", s.get("value", 0.0))
                else:
                    s["stream"].event("plots/tilt_deg", s.get("value", 0.0))
                if moved > 0.05 and s["moved_at"] is None:
                    s["moved_at"] = s.get("value", 0.0)
                    unit = "N" if s["test"] == "pull" else "deg"
                    s["stream"].event("events", f"{name}: slid 5 cm at {s['moved_at']:.1f} {unit}", kind="text")
                    print(f"{name:20s} slid 5 cm at {s['moved_at']:.1f} {unit}")
    for s in scenes:
        if s["moved_at"] is None:
            name = f"{s['test']}/{s['slab']}"
            moved = 100 * float(np.linalg.norm(s["d"].xpos[s["env"].slab, :2] - s["start"][:2]))
            s["stream"].event("events", f"{name}: held (moved {moved:.1f} cm)", kind="text")
            print(f"{name:20s} held, moved {moved:.1f} cm")
    for index, s in enumerate(scenes):                                  # labels over each scene
        offset = recorder.spacing * index
        rr.log(f"marks/labels/{index}", rr.Points3D([[0, offset - 0.9, s["env"].rim + 0.35]], radii=[0.001],
                                                    labels=[f"{s['test']}: {s['slab']}"]), static=True)
    recorder.finish()
    print(f"recording: {out}" if out else "sent to the viewer")
    return 0


def lowest(m, d):
    """Lowest point of the slab's base blocks."""
    import mujoco
    z = np.inf
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("base_"):
            h = m.geom_size[g]
            corners = np.array([[sx * h[0], sy * h[1], -h[2]] for sx in (-1, 1) for sy in (-1, 1)])
            z = min(z, float((d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
    return z


if __name__ == "__main__":
    sys.exit(main())
