"""Press study on the calibrated slab, within what the G1 arm can do (other session's measurements, 2026-11-28):
force per hand 10 / 18 N by the position-target press, about 27 N with press.py --press-push; the wrist cannot go
lower than 1 cm below the rim at +-0.12 m along the tray and 1 cm above it at +-0.30 m (forearm on the near rail);
reach |x| <= 0.30 m. Emulated with the block hands: force cap = the press force, and the hand's target height is
that floor, so it pushes with up to the force until the surface it presses is down at the floor.

Starts: (W) wedged after a two-hand push from 3 cm too close; (B) booth_18-like: 13 cm too close, turned 7 deg,
pushed 15 cm; (S) square on the rails, 1 cm off along. Moves: single presses on a grid; two-hand presses;
sequences (inner then outer, outer then inner); a roll (two hands press near the near edge and slide along it).
Reported: outcome, and how far the slab is still proud of the rim at the near edge, the far edge and the ends.

    python runs/tests/press_study.py [--quick]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_calib as sc                                     # noqa: E402

FORCES = (10.0, 18.0, 27.0)


def floor(x):
    """Lowest the wrist can go, metres above the rim, at x along the tray (linear between +-0.12 and +-0.30)."""
    a = np.clip((abs(x) - 0.12) / 0.18, 0.0, 1.0)
    return -0.01 + 0.02 * a


def start(kind):
    se = sc.setup("full", 250.0, 10, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2)
    env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: abs(x) <= 0.30 + 1e-9
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    sc.hands(env, sp, 20.0)
    mujoco.mj_resetData(m, d)
    across, yaw, along, push = {"W": (-0.03, 0.0, 0.0, 0.10), "B": (-0.13, np.radians(7), 0.0, 0.15), "S": (0.0, 0.0, 0.01, 0.0)}[kind]
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park()
    mujoco.mj_step(m, d, nstep=1500)
    if push:
        saved = env.reachable
        env.reachable = lambda x, y: True                   # the push itself is not under study here
        near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
        env.sweep_both([(x, near - 0.04, sp.SIDE_HEIGHT, np.pi / 2, push) for x in (-0.25, 0.25)], ["move", "move"])
        env.reachable = saved
        mujoco.mj_step(m, d, nstep=500)
    return se, sp, env


def proud(env, sp):
    """Heights of the slab top above the rim, cm: max over the near band, far band, both ends, and overall."""
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    rim_z = env.seated_z + sp.DEPTH / 2
    bodies = set(env.slab_bodies.tolist())
    geom = np.zeros(1, np.int32)
    xs, ys = np.arange(-0.58, 0.581, 0.04), np.arange(-0.24, 0.241, 0.04)
    z = np.full((len(xs), len(ys)), np.nan)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            dist = mujoco.mj_ray(m, d, np.array([x, sp.TARGET[1] + y, rim_z + 0.8]), np.array([0, 0, -1.0]), None, 1, -1, geom)
            if dist >= 0 and m.geom_bodyid[geom[0]] in bodies:
                z[i, j] = 0.8 - dist
    cm = lambda a: float(np.nanmax(a)) * 100 if np.isfinite(a).any() else np.nan
    return {"near": cm(z[:, ys <= -0.20]), "far": cm(z[:, ys >= 0.20]), "ends": cm(z[(np.abs(xs) >= 0.50)]), "max": cm(z)}


def press(env, sp, points, force, slide=0.0):
    """Hands come down at points [(x, y_from_near_edge)], press with up to `force` towards the wrist floor,
    and (slide) move that far along the tray while pressing; two points = both hands at once."""
    m, d = env.model, env.data
    weight = float(m.body_mass[m.geom_bodyid[env.hand_geoms[0]]] * 9.81)   # the block hand's own weight presses too
    for u in env.hands_u:
        m.actuator_forcerange[u[2]] = (-max(force - weight, 0.5), max(force - weight, 0.5))
    near = d.qpos[env.slab_q + 1] - sp.SLAB[1]
    sweeps, roles = [], []
    for k in range(2):
        if k < len(points):
            x, dy = points[k]
            heading = 0.0 if slide >= 0 else np.pi
            # a roll moves each hand towards the middle; a plain press moves 1 mm
            if slide:
                heading = np.pi if x > 0 else 0.0
            sweeps.append((x, near + dy, floor(x) - 0.0, heading, abs(slide) if slide else 0.001))
            roles.append("move")
        else:
            sweeps.append((0.0, -1.0, 0.3, 0.0, 0.0)); roles.append(None)
    done = env.sweep_both(sweeps, roles)
    mujoco.mj_step(m, d, nstep=500)
    return done


def run(task):
    kind, name, steps = task
    se, sp, env = start(kind)
    before = proud(env, sp)
    done = []
    for points, force, slide in steps:
        done.append(press(env, sp, points, force, slide))
    after = proud(env, sp)
    return kind, name, env.outcome(), before, after, done


def tasks(quick=False):
    out = []
    kinds = ("W", "B", "S")
    for kind in kinds:
        for f in FORCES:
            for x in (0.0, 0.12, 0.30):                       # single hand
                for dy in (0.02, 0.06, 0.12, 0.20):
                    out.append((kind, f"one hand x={x:+.2f} {100*dy:.0f}cm in {f:.0f}N", [([(x, dy)], f, 0.0)]))
            for x in (0.12, 0.25, 0.30):                      # two hands at once
                for dy in (0.02, 0.06, 0.12):
                    out.append((kind, f"two hands x=+-{x:.2f} {100*dy:.0f}cm in {f:.0f}N", [([(-x, dy), (x, dy)], f, 0.0)]))
            out.append((kind, f"seq inner then outer, 6cm in {f:.0f}N", [([(-0.12, 0.06), (0.12, 0.06)], f, 0.0), ([(-0.30, 0.06), (0.30, 0.06)], f, 0.0)]))
            out.append((kind, f"seq outer then inner, 6cm in {f:.0f}N", [([(-0.30, 0.06), (0.30, 0.06)], f, 0.0), ([(-0.12, 0.06), (0.12, 0.06)], f, 0.0)]))
            for dy in (0.04, 0.10):
                out.append((kind, f"roll in from +-0.30, {100*dy:.0f}cm in {f:.0f}N", [([(-0.30, dy), (0.30, dy)], f, 0.25)]))
            out.append((kind, f"roll twice, 4 then 10cm in {f:.0f}N", [([(-0.30, 0.04), (0.30, 0.04)], f, 0.25), ([(-0.30, 0.10), (0.30, 0.10)], f, 0.25)]))
    if quick:
        out = [t for t in out if "two hands" in t[1] or "roll" in t[1] or "seq" in t[1]]
    return out


if __name__ == "__main__":
    todo = tasks("--quick" in sys.argv)
    with Pool(12, maxtasksperchild=4) as pool:
        rows = pool.map(run, todo)
    for kind in ("W", "B", "S"):
        sel = [r for r in rows if r[0] == kind]
        b = sel[0][3]
        print(f"\n== start {kind}: before pressing, proud near {b['near']:.1f} / far {b['far']:.1f} / ends {b['ends']:.1f} / max {b['max']:.1f} cm")
        print(f"{'move':42} {'outcome':16} {'near':>5} {'far':>5} {'ends':>5} {'max':>5}")
        for _, name, outcome, _, a, done in sel:
            flag = "" if all(any(r for r in dd) for dd in done) else "  (a press did nothing: out of reach)"
            print(f"{name:42} {outcome:16} {a['near']:5.1f} {a['far']:5.1f} {a['ends']:5.1f} {a['max']:5.1f}{flag}")
