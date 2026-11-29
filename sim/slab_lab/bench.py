"""Slab lab: can a pressed hand grip the insulation slab and drag it? Standalone MuJoCo, no robot.

    .venv/bin/python -m sim.slab_lab.bench --model flex --young 5e3 --press 20
    .venv/bin/python -m sim.slab_lab.bench --model flex --sweep            # stability/grip sweep

Scene: timber floor (wool on timber mu = 1.3, as SLAB_TRAY_FRICTION), the slab (121 x 51.75 x 11.6 cm, 1.48 kg),
and a test hand (palm box + 4 finger capsules, rubber mu = 1.0) on x/y/z slide joints:
  z: a motor that presses with --press newtons (ramped), x: a stiff position servo that drags --drag metres
  towards -x (towards "the robot"), y: held.
Reports slab travel / hand travel (1.0 = perfect grip), hand sink depth, and stability.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import mujoco
import numpy as np

L, W, T, MASS = 1.21, 0.5175, 0.116, 1.48     # slab along (y), across (x), thickness, kg
MU_TRAY, MU_HAND = 1.3, 1.0


def hand_xml(x0, z0, shape="flat"):
    if shape == "claw":     # booth_21: spread, curled fingers, fingertips pointing down into the wool
        fingers = "".join(
            f'<geom name="finger{i}" type="capsule" fromto="0.04 {y:.3f} -0.005  0.055 {y:.3f} -0.045" size="0.008" '
            f'friction="{MU_HAND} .01 .001" rgba=".9 .9 .9 1"/>' for i, y in enumerate((-0.045, -0.015, 0.015, 0.045)))
        return f"""
    <body name="hand" pos="{x0} 0 {z0 + 0.04}">
      <joint name="hx" type="slide" axis="1 0 0" damping="50"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="50"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="30"/>
      <geom name="palm" type="box" size="0.045 0.05 0.01" pos="0.0 0 0.005" friction="{MU_HAND} .01 .001" mass="0.6" rgba=".9 .9 .9 1"/>
      {fingers}
    </body>"""
    fingers = "".join(
        f'<geom name="finger{i}" type="capsule" fromto="{-0.0} {y:.3f} -0.008  0.085 {y:.3f} -0.012" size="0.008" '
        f'friction="{MU_HAND} .01 .001" rgba=".9 .9 .9 1"/>' for i, y in enumerate((-0.03, -0.01, 0.01, 0.03)))
    return f"""
    <body name="hand" pos="{x0} 0 {z0}">
      <joint name="hx" type="slide" axis="1 0 0" damping="50"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="50"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="30"/>
      <geom name="palm" type="box" size="0.045 0.04 0.01" pos="-0.045 0 0" friction="{MU_HAND} .01 .001" mass="0.6" rgba=".9 .9 .9 1"/>
      {fingers}
    </body>"""


def slab_flex(a):
    nx, ny, nz = a.count
    sx, sy, sz = W / (nx - 1), L / (ny - 1), T / (nz - 1)
    dof = f' dof="{a.dof}"' if a.dof != "full" else ""
    return f"""
    <flexcomp name="wool" type="grid" count="{nx} {ny} {nz}" spacing="{sx:.4f} {sy:.4f} {sz:.4f}" pos="0 0 {T / 2 + 0.002}"
              dim="3" radius="{a.radius}" mass="{MASS}" rgba=".72 .6 .42 1"{dof}>
      <edge equality="false" damping="{a.edge_damping}"/>
      <elasticity young="{a.young}" poisson="{a.poisson}" damping="{a.damping}"/>
      <contact condim="3" friction="0.8 .01 .001" selfcollide="none" solref="{a.solref} 1"/>
    </flexcomp>"""


def build(a):
    hand_x = -W / 2 + a.grip_from_edge          # hand near the slab's -x ("near") edge
    z_hand = T + 0.03
    body = slab_flex(a) if a.model == "flex" else ""
    xml = f"""<mujoco><option timestep="{a.dt}" cone="elliptic" impratio="10"/>
    <worldbody><light pos="0 0 2"/>
      <geom name="floor" type="plane" size="2 2 .1" friction="{MU_TRAY} .01 .001" rgba=".86 .74 .52 1"/>
      {body}
      {hand_xml(hand_x, z_hand, a.hand)}
    </worldbody>
    <actuator>
      <motor name="press" joint="hz" gear="1" ctrlrange="-200 200"/>
      <position name="drag" joint="hx" kp="4000" ctrlrange="-1 1"/>
      <position name="hold_y" joint="hy" kp="4000" ctrlrange="-1 1"/>
    </actuator></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def slab_centroid(m, d):
    if m.nflex:
        v = d.flexvert_xpos[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
        return v.mean(axis=0), v
    raise NotImplementedError


def run(a):
    m = build(a)
    d = mujoco.MjData(m)
    hand = m.body("hand").id
    g = 9.81 * m.body_subtreemass[hand]
    steps = lambda s: int(s / m.opt.timestep)  # noqa: E731
    unstable = False

    def step(n, press, drag_target):
        nonlocal unstable
        for _ in range(n):
            d.ctrl[0] = -press + g * 0.0          # motor force downwards (gravity of the hand adds on top)
            d.ctrl[1] = drag_target
            d.ctrl[2] = 0.0
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qacc).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:   # BADQACC = MuJoCo reset the sim
                unstable = True
                return

    t0 = time.time()
    # settle slab with the hand held up (counter its weight)
    step(steps(0.6), -g, 0.0)
    c0, v0 = slab_centroid(m, d)
    top0 = v0[:, 2].max()
    # press: ramp to a.press N, hold
    for f in np.linspace(0, a.press, 20):
        step(steps(0.02), f, 0.0)
    step(steps(0.4), a.press, 0.0)
    hz_pressed = d.qpos[m.joint("hz").qposadr[0]]
    sink = (top0 - (d.xpos[hand][2] - 0.01))      # palm underside below the slab's original top
    c1, _ = slab_centroid(m, d)
    hx1 = d.qpos[m.joint("hx").qposadr[0]]
    # drag towards -x over 1 s
    for tgt in np.linspace(0, -a.drag, 50):
        step(steps(0.02), a.press, tgt)
    step(steps(0.3), a.press, -a.drag)
    c2, v2 = slab_centroid(m, d)
    hx2 = d.qpos[m.joint("hx").qposadr[0]]
    hand_dx = hx2 - hx1
    slab_dx = c2[0] - c1[0]
    near = v2[v2[:, 0] < v2[:, 0].min() + 0.05]
    res = {"hand": a.hand, "model": a.model, "dof": a.dof, "mujoco": mujoco.__version__, "young": a.young, "damping": a.damping, "press_N": a.press, "count": list(a.count), "dt": a.dt,
           "stable": not unstable, "sink_cm": round(100 * sink, 1),
           "hand_dx_cm": round(100 * hand_dx, 1), "slab_dx_cm": round(100 * slab_dx, 1),
           "grip_ratio": round(slab_dx / hand_dx, 2) if abs(hand_dx) > 1e-3 else None,
           "near_edge_dx_cm": round(100 * (near[:, 0].mean() - v0[v0[:, 0] < v0[:, 0].min() + 0.05][:, 0].mean()), 1),
           "wall_s": round(time.time() - t0, 1), "sim_s": round(d.time, 2)}
    del hz_pressed
    return res


def bottle_test(a, mass=0.5, radius=0.0325, where="center"):
    """Virtual bottle test (rig: 0.5 kg bottle sinks 2 cm at the centre): cylinder resting on the slab top."""
    body = slab_flex(a)
    x = 0.0 if where == "center" else -W / 2 + 0.05
    xml = f"""<mujoco><option timestep="{a.dt}" cone="elliptic" impratio="10"/><worldbody>
      <geom name="floor" type="plane" size="2 2 .1" friction="{MU_TRAY} .01 .001"/>{body}
      <body name="bottle" pos="{x} 0 {T + 0.1 + 0.01}"><freejoint/>
        <geom type="cylinder" size="{radius} 0.1" mass="{mass}" friction="0.5 .01 .001"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    top0 = None
    for i in range(int(2.0 / a.dt)):
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return {"stable": False, "t": round(d.time, 3)}
        if top0 is None and d.time > 0.3:                  # slab settled under gravity before the bottle lands? use far vertices
            v = d.flexvert_xpos
            top0 = float(np.median(v[v[:, 2] > v[:, 2].max() - 0.01][:, 2]))
    bottom = d.xpos[m.body("bottle").id][2] - 0.1
    v = d.flexvert_xpos
    far = v[(np.abs(v[:, 0] - x) > 0.15) | (np.abs(v[:, 1]) > 0.3)]
    top_far = float(far[:, 2].max())
    return {"stable": True, "young": a.young, "count": list(a.count), "dt": a.dt, "where": where,
            "indent_cm": round(100 * (top_far - bottom), 2), "slab_top_cm": round(100 * top_far, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="flex")
    ap.add_argument("--count", type=int, nargs=3, default=[7, 13, 3], help="flex vertices across, along, through")
    ap.add_argument("--young", type=float, default=5e3)
    ap.add_argument("--poisson", type=float, default=0.2)
    ap.add_argument("--damping", type=float, default=0.0, help="elasticity damping: >0 destabilises (explicit), keep 0")
    ap.add_argument("--edge-damping", type=float, default=0.5)
    ap.add_argument("--radius", type=float, default=0.004)
    ap.add_argument("--solref", type=float, default=0.01)
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--press", type=float, default=20.0)
    ap.add_argument("--drag", type=float, default=0.10)
    ap.add_argument("--grip-from-edge", type=float, default=0.06, help="palm centre this far inside the near edge")
    ap.add_argument("--dof", default="full", help="flexcomp dof: full | trilinear | quadratic (MuJoCo >= 3.3)")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--bottle", action="store_true", help="virtual bottle test instead of press-drag")
    ap.add_argument("--hand", default="flat", choices=["flat", "claw"])
    a = ap.parse_args()
    if a.bottle:
        print(json.dumps(bottle_test(a)))
        return
    if not a.sweep:
        print(json.dumps(run(a)))
        return
    for count, young, press, edge_d in itertools.product(([7, 13, 3], [11, 25, 4]), (1e3, 3e3), (10, 20, 40), (0.0, 0.5)):
        a.count, a.young, a.press, a.edge_damping, a.damping = count, young, press, edge_d, 0.0
        try:
            r = run(a)
            print(json.dumps({k: r[k] for k in ("count", "young", "press_N", "stable", "sink_cm", "hand_dx_cm", "slab_dx_cm", "grip_ratio", "wall_s")} | {"edge_d": edge_d}), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"young": young, "damping": damping, "dt": dt, "error": str(exc)[:120]}), flush=True)


if __name__ == "__main__":
    main()
