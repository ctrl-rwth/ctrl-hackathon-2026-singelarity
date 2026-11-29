"""Sandwich slab: soft 3D wool core (flexcomp, calibrated to the bottle test) + stiff 2D membrane skins on its top and
bottom vertex layers (carry the bending, calibrated to the overhang tests). Needs MuJoCo >= 3.3 (run with .venv-mj4).

    .venv-mj4/bin/python -m sim.slab_lab.sandwich calibrate          # bottle + overhang droop vs rig numbers
    .venv-mj4/bin/python -m sim.slab_lab.sandwich grip               # flat palm vs claw press-and-drag

Why: wool is ~4x stiffer along its sheet than through its thickness (bottle test -> E ~ 4 kPa through the thickness,
overhang tests -> EI = 1.15 N m^2, i.e. E ~ 17 kPa if isotropic). A soft core with stiff faces gives both, and its
shear-compliant bending matches the measured droop scaling (~L^2.4-3.4, not L^4).
Stability: the flex is integrated explicitly, dt < element size / sqrt(E / density); wool is 20 kg/m^3, so keep the core
soft and dt ~ 1 ms. Material damping is explicit too and destabilises; keep it 0.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time

import mujoco
import numpy as np

L, W, T, MASS = 1.21, 0.5175, 0.116, 1.48        # slab: along (y), across (x), thickness, kg
MU_TRAY, MU_HAND, MU_WOOL = 1.3, 1.0, 0.8
RIG = {"bottle_center_cm": 2.0, "droop_cm": {0.30: 3.5, 0.40: 7.0, 0.50: 15.0}}


def core_xml(p):
    nx, ny, nz = p["count"]
    return f"""
    <flexcomp name="core" type="grid" count="{nx} {ny} {nz}" spacing="{W / (nx - 1):.5f} {L / (ny - 1):.5f} {T / (nz - 1):.5f}"
              pos="{p.get('x', 0)} {p.get('y', 0)} {T / 2 + p.get('z', 0.002)}" dim="3" radius="{p['radius']}" mass="{MASS}" rgba=".72 .6 .42 1">
      <edge equality="false"/>
      <elasticity young="{p['young']}" poisson="{p['poisson']}" damping="{p.get('damping', 0)}"/>
      <contact condim="3" friction="{MU_WOOL} .01 .001" selfcollide="none" solref="{p['solref']} 1" activelayers="3"/>
    </flexcomp>"""


def skins_xml(model, p):
    """2D membranes on the core's top and bottom vertex layers (shared vertex bodies = perfectly bonded)."""
    if p["skin_young"] <= 0:
        return ""
    nx, ny, nz = p["count"]
    adr, num = model.flex_vertadr[0], model.flex_vertnum[0]
    bodies = model.flex_vertbodyid[adr:adr + num]
    names = [model.body(b).name for b in bodies]
    pos = np.array([model.body_pos[b] for b in bodies])           # flexcomp vertex bodies: pos = vertex position
    out = []
    for tag, z in (("top", pos[:, 2].max()), ("bottom", pos[:, 2].min())):
        layer = np.flatnonzero(np.abs(pos[:, 2] - z) < 1e-6)
        # grid index of each layer vertex
        xs, ys = np.unique(pos[layer, 0].round(6)), np.unique(pos[layer, 1].round(6))
        grid = {(int(np.searchsorted(xs, pos[i, 0].round(6))), int(np.searchsorted(ys, pos[i, 1].round(6)))): k
                for k, i in enumerate(layer)}
        tris = []
        for ix in range(len(xs) - 1):
            for iy in range(len(ys) - 1):
                a, b, c, d = grid[(ix, iy)], grid[(ix + 1, iy)], grid[(ix, iy + 1)], grid[(ix + 1, iy + 1)]
                tris += [a, b, d, a, d, c]
        out.append(f"""
      <flex name="skin_{tag}" dim="2" radius="0.001" body="{' '.join(names[i] for i in layer)}" element="{' '.join(map(str, tris))}">
        <elasticity young="{p['skin_young']}" poisson="0.3" thickness="{p['skin_thickness']}" damping="{p.get('damping', 0)}" elastic2d="stretch"/>
        <contact contype="0" conaffinity="0"/>
      </flex>""")
    return "<deformable>" + "".join(out) + "</deformable>"


def build(p, world_extra="", actuators=""):
    """Two-pass build: compile the core to learn its vertex bodies, then add the skins."""
    head = (f'<mujoco><option timestep="{p["dt"]}" cone="elliptic" impratio="10" integrator="{p.get("integrator", "discrete")}" '
            f'solver="{p.get("solver", "CG")}" tolerance="1e-6" iterations="{p.get("iterations", 300)}"/>')   # CG: matrix-free, ~5-10x faster than Newton here
    body = f"<worldbody><light pos='0 0 2'/>{world_extra}{core_xml(p)}</worldbody>"
    act = f"<actuator>{actuators}</actuator>" if actuators else ""
    m0 = mujoco.MjModel.from_xml_string(head + body + act + "</mujoco>")
    m = mujoco.MjModel.from_xml_string(head + body + skins_xml(m0, p) + act + "</mujoco>")
    # settle-able wool: velocity damping on every vertex dof (implicit in implicitfast, so it stays stable)
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "core")
    for b in m.flex_vertbodyid[m.flex_vertadr[i]:m.flex_vertadr[i] + m.flex_vertnum[i]]:
        a, n = m.body_dofadr[b], m.body_dofnum[b]
        m.dof_damping[a:a + n] = p.get("vert_damping", 0.05)
    return m


def verts(m, d):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "core")   # skins (from <deformable>) come first
    a, n = m.flex_vertadr[i], m.flex_vertnum[i]
    return d.flexvert_xpos[a:a + n]


def simulate(m, d, seconds, ctrl=None):
    for _ in range(int(seconds / m.opt.timestep)):
        if ctrl is not None:
            ctrl(d)
        mujoco.mj_step(m, d)
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not np.isfinite(d.qpos).all():
            return False
    return True


# ------------------------------------------------------------------------------------------------ tests
def bottle(p):
    floor = f'<geom type="plane" size="2 2 .1" friction="{MU_TRAY} .01 .001"/>'
    bot = f'<body name="bottle" pos="0 0 {T + 0.002 + 0.1 + 0.006}"><freejoint/><geom type="cylinder" size="0.0325 0.1" mass="0.5"/></body>'
    m = build(p, floor + bot)
    d = mujoco.MjData(m)
    ok = simulate(m, d, 2.0)
    if not ok:
        return None
    v = verts(m, d)
    far = v[np.abs(v[:, 1]) > 0.3][:, 2].max()
    return round(100 * (far - (d.xpos[m.body("bottle").id][2] - 0.1)), 2)


def droop(p, over):
    edge = L / 2 - over
    table = f'<geom type="box" size="0.5 {(edge + 1) / 2:.4f} 0.05" pos="0 {(edge - 1) / 2:.4f} -0.05" friction="{MU_TRAY} .01 .001"/>'
    m = build(p, table)
    d = mujoco.MjData(m)
    if not simulate(m, d, 3.0):
        return None
    v = verts(m, d)
    if abs(v[:, 1].mean()) > 0.02:            # slab crept along the table: numerically unstable, not a droop
        return None
    tip = v[v[:, 1] > v[:, 1].max() - 0.01][:, 2].max()
    base = v[v[:, 1] < edge - 0.05][:, 2].max()
    return round(100 * (base - tip), 1)


def hand_xml(x0, z0, shape):
    if shape == "claw":   # booth_21: spread, curled fingers, tips down into the wool
        fingers = "".join(f'<geom type="capsule" fromto="0.04 {y:.3f} -0.005  0.055 {y:.3f} -0.045" size="0.008" friction="{MU_HAND} .01 .001"/>'
                          for y in (-0.045, -0.015, 0.015, 0.045))
        palm = f'<geom type="box" size="0.045 0.05 0.01" pos="0 0 0.005" friction="{MU_HAND} .01 .001" mass="0.6"/>'
        z0 += 0.04
    else:                 # booth_29: flat palm, straight fingers
        fingers = "".join(f'<geom type="capsule" fromto="0 {y:.3f} -0.008  0.085 {y:.3f} -0.012" size="0.008" friction="{MU_HAND} .01 .001"/>'
                          for y in (-0.03, -0.01, 0.01, 0.03))
        palm = f'<geom type="box" size="0.045 0.04 0.01" pos="-0.045 0 0" friction="{MU_HAND} .01 .001" mass="0.6"/>'
    return f"""<body name="hand" pos="{x0} 0 {z0}">
      <joint name="hx" type="slide" axis="1 0 0" damping="50"/><joint name="hy" type="slide" axis="0 1 0" damping="50"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="30"/>{palm}{fingers}</body>"""


def press_drag(p, shape="flat", press=20.0, drag=0.10, from_edge=0.06):
    floor = f'<geom type="plane" size="2 2 .1" friction="{MU_TRAY} .01 .001"/>'
    act = ('<motor joint="hz" ctrlrange="-200 200"/><position joint="hx" kp="4000" ctrlrange="-1 1"/>'
           '<position joint="hy" kp="4000" ctrlrange="-1 1"/>')
    m = build(p, floor + hand_xml(-W / 2 + from_edge, T + 0.03, shape), act)
    d = mujoco.MjData(m)
    g = 9.81 * m.body_subtreemass[m.body("hand").id]
    state = {"f": -g, "x": 0.0}

    def ctrl(d):
        d.ctrl[0], d.ctrl[1], d.ctrl[2] = -state["f"], state["x"], 0.0
    if not simulate(m, d, 0.6, ctrl):
        return {"stable": False}
    top0 = verts(m, d)[:, 2].max()
    for f in np.linspace(0, press, 20):
        state["f"] = f
        if not simulate(m, d, 0.02, ctrl):
            return {"stable": False}
    if not simulate(m, d, 0.4, ctrl):
        return {"stable": False}
    hz = m.body("hand").id
    sink = top0 - (d.xpos[hz][2] - (0.045 if shape == "claw" else 0.01))
    c1, hx1 = verts(m, d).mean(axis=0), d.qpos[m.joint("hx").qposadr[0]]
    for x in np.linspace(0, -drag, 50):
        state["x"] = x
        if not simulate(m, d, 0.02, ctrl):
            return {"stable": False}
    if not simulate(m, d, 0.3, ctrl):
        return {"stable": False}
    c2, hx2 = verts(m, d).mean(axis=0), d.qpos[m.joint("hx").qposadr[0]]
    hdx, sdx = hx2 - hx1, c2[0] - c1[0]
    return {"stable": True, "sink_cm": round(100 * sink, 1), "hand_cm": round(100 * hdx, 1), "slab_cm": round(100 * sdx, 1),
            "grip": round(sdx / hdx, 2) if abs(hdx) > 1e-3 else None}


DEFAULT = dict(count=[11, 25, 4], young=4e3, poisson=0.2, radius=0.004, solref=0.01, dt=0.001,
               skin_young=6.6e4, skin_thickness=0.005, vert_damping=0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calibrate", "grip", "both"])
    ap.add_argument("--set", default="{}", help='JSON overrides, e.g. \'{"skin_young": 1e5}\'')
    ap.add_argument("--sweep", default="{}", help='JSON {param: [values]} to sweep')
    a = ap.parse_args()
    base = {**DEFAULT, **json.loads(a.set)}
    sweep = json.loads(a.sweep)
    keys = list(sweep)
    combos = [dict(zip(keys, c)) for c in __import__("itertools").product(*sweep.values())] if keys else [{}]
    for over in combos:
        p = {**base, **over}
        t0 = time.time()
        row = {k: p[k] for k in ("young", "skin_young", "skin_thickness", "dt", "count")}
        with contextlib.redirect_stderr(io.StringIO()):
            if a.what in ("calibrate", "both"):
                row["bottle_cm"] = bottle(p)
                row["droop_cm"] = [droop(p, o) for o in (0.30, 0.40, 0.50)]
            if a.what in ("grip", "both"):
                row["flat"] = press_drag(p, "flat")
                row["claw"] = press_drag(p, "claw")
        row["wall_s"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
    if a.what in ("calibrate", "both"):
        print("rig:", json.dumps({"bottle_cm": RIG["bottle_center_cm"], "droop_cm": list(RIG["droop_cm"].values())}))


if __name__ == "__main__":
    main()
