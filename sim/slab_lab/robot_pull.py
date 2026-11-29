"""G1 + Inspire hands pull the soft sandwich slab across a timber table, through the real control path
(g1_arms.SimRobot joint law, press.py IK / collision checker / force guard). MuJoCo 4 (.venv-mj4).

    .venv-mj4/bin/python -m sim.slab_lab.robot_pull                       # two-hand claw pull, video in runs/videos/
    .venv-mj4/bin/python -m sim.slab_lab.robot_pull --curl 0.0            # flat palms (should slide)
    .venv-mj4/bin/python -m sim.slab_lab.robot_pull --depth 0.05 --gain 4

Scene: flat table with its top at the tray's rim height (0.798 m), slab lying on it with its near long edge at
tray-frame inward = `--edge` (m). Sequence: curl fingers -> above the grip points (`--inset` m inside the near edge,
along = +-`--x`) -> down until `--press` N or `--depth` below the slab top -> stiff arms, drag `--pull` m towards the
robot -> open, lift, back. Reports slab travel / hand travel.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

import g1_arms as g  # noqa: E402
import press  # noqa: E402
from sim.grasp import _guard, _line_pair, _set_fingers, _solve_pair  # noqa: E402
from sim.slab_lab import sandwich as S  # noqa: E402
from sim.tnijdam_primitives import ORGANIZER_MODEL, TnijdamPrimitives  # noqa: E402

P = dict(S.DEFAULT, count=[11, 25, 4], dt=0.002, vert_damping=0.0, damping=0.01)


def make_scene(cfg, p, edge_inward, table_up=0.0, table_front=None):
    """scene(root) for g1_arms.build_model: solver options, table, soft core and its skins."""
    x_near = cfg.standoff + press.TRAY["rim_width"] + edge_inward          # world x of the slab's near edge
    place = dict(p, x=x_near + S.W / 2, y=cfg.shift, z=cfg.rim_height + table_up + 0.002)
    standalone = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{S.core_xml(place)}</worldbody></mujoco>")
    skins = S.skins_xml(standalone, place)

    def scene(root):
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        for k, v in dict(timestep=str(p["dt"]), integrator="discrete", solver="CG", tolerance="1e-6", iterations="300",
                         cone="elliptic", impratio="10").items():
            opt.set(k, v)
        world = root.find("worldbody")
        x0 = cfg.standoff - 0.06 if table_front is None else cfg.standoff + press.TRAY["rim_width"] + table_front
        x1, top = cfg.standoff + 1.0, cfg.rim_height + table_up
        ET.SubElement(world, "geom", name="table", type="box", pos=f"{(x0 + x1) / 2:.4f} {cfg.shift} {top - 0.02:.4f}",
                      size=f"{(x1 - x0) / 2:.4f} 0.8 0.02", friction=f"{S.MU_TRAY} .01 .001",
                      rgba="0.86 0.74 0.52 1")
        world.append(ET.fromstring(S.core_xml(place)))
        if skins:
            root.append(ET.fromstring(skins))
    return scene


def set_hand_friction(sim, mu):
    """Sliding friction of every hand geom (model: 1.0). Contact uses the max of the two surfaces."""
    m = sim.robot.model
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name[:2] in ("L_", "R_"):
            m.geom_friction[i, 0] = mu


class SoftSlabSim(TnijdamPrimitives):
    """Same attributes as TnijdamPrimitives (so sim.grasp helpers, video and snapshots work), soft slab scene."""

    def __init__(self, p=P, edge_inward=0.0, face="palm", sim_fingers=0.35, seed=0, table_up=0.0, table_front=None):
        argv = ["sweep", "--face", face, "--fingers-up-deg", "-15", "5", "--sim-fingers", str(sim_fingers),
                "--model-dir", str(ORGANIZER_MODEL)]
        self.cfg = cfg = press.parse(argv)
        directory = g.model_directory(cfg.model_dir)
        self.wrist = g.Body(directory, cfg.face)
        self.hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
        self.checker = press.Checker(press.TrayScene(directory, cfg), cfg)
        self.layout = press.plan(self.wrist, self.checker, cfg)
        self.robot = g.SimRobot(directory, make_scene(cfg, p, edge_inward, table_up, table_front), fingers=cfg.sim_fingers, face=cfg.face)
        m = self.robot.model
        self.flex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "core")
        self.tray_centre = np.array([cfg.standoff + 0.3, cfg.shift])
        self.rng = np.random.default_rng(seed)
        self.dims, self.log = {}, []
        for _ in range(25):                       # let the slab settle on the table
            self.robot.tick()
        self.player = g.Player(self.robot, self.wrist, speed=cfg.speed)
        self.player.engage()
        self.player.move(self.layout["transit"], label="transit")

    def slab(self):
        m, d = self.robot.model, self.robot.data
        a, n = m.flex_vertadr[self.flex], m.flex_vertnum[self.flex]
        return d.flexvert_xpos[a:a + n]

    def hand_slab_force(self):
        """Sum of contact normal forces on hand geoms (N), by side."""
        m, d = self.robot.model, self.robot.data
        out = {"left": 0.0, "right": 0.0}
        w = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.flex[0] < 0 and c.flex[1] < 0:          # only contacts with the wool (flex), not finger-on-palm
                continue
            for gid in (c.geom[0], c.geom[1]):
                if gid < 0:
                    continue
                name = m.body(m.geom_bodyid[gid]).name
                if name[:2] in ("L_", "R_"):
                    mujoco.mj_contactForce(m, d, i, w)
                    out["left" if name[0] == "L" else "right"] += abs(w[0])
        return {k: round(v, 1) for k, v in out.items()}


def pull(sim, a):
    cfg, player = sim.cfg, sim.player
    soft = np.ones(17)
    soft[g.SIDES["left"]] = cfg.press_gain
    soft[g.SIDES["right"]] = cfg.press_gain
    stiff = np.ones(17)
    stiff[g.SIDES["left"]] = a.gain
    stiff[g.SIDES["right"]] = a.gain
    rng = np.random.default_rng(0)
    ready = sim.layout["transit"][-1].copy()
    top = getattr(a, "top", None) or S.T                 # slab top above the rim reference at the grip line
    grip_in = a.edge + a.inset
    res = {"args": vars(a).copy()}
    res["args"].pop("video", None)
    aih = lambda inward, h: ((+a.x, inward, h), (-a.x, inward, h))   # noqa: E731  (left, right)
    c0 = sim.slab().mean(axis=0).copy()
    try:
        sim.caption = f"1. curl fingers ({a.curl}) and go above the grip points"
        _set_fingers(sim, "both", a.curl, thumb_pitch=a.thumb_pitch, thumb_yaw=a.thumb_yaw, hold_s=0.3, gain=soft)
        l_up, r_up = aih(grip_in, top + 0.05)
        q_up = _solve_pair(sim, ready, l_up, r_up, rng)
        if q_up is None:
            return {**res, "error": "no IK above the grip points"}
        route = sim.checker.route(ready, q_up, slab=False) or [q_up]
        player.move(route, label="above", speed=cfg.speed, gain=soft, settle=0.2)
        sim.caption = f"2. press down (stop at {a.press:.0f} N or {100 * a.depth:.0f} cm deep)"
        l_dn, r_dn = aih(grip_in, top - a.depth)
        path, frac = _line_pair(sim, route[-1], l_up, l_dn, r_up, r_dn, rng, step=0.008)
        out = player.move(path, label="press", speed=cfg.press_speed, gain=(stiff if a.press_gain == a.gain else np.where(stiff > 1, a.press_gain, 1.0)), guard=_guard(sim, a.press), settle=0.3) if path else "no path"
        q = player.target.copy()
        hand_h = [float(sim.hand.contact(s, sim.robot.state()[0])[0][2] - cfg.rim_height) for s in ("left", "right")]
        m_, d_ = sim.robot.model, sim.robot.data
        tips = [float(d_.xpos[m_.body(f"{pre}_middle_intermediate").id][2] - cfg.rim_height) for pre in ("L", "R")]
        res["press"] = {"outcome": out, "covered": round(frac, 2), "hand_h_cm": [round(100 * h, 1) for h in hand_h],
                        "fingertip_h_cm": [round(100 * t, 1) for t in tips],
                        "contact_N": sim.hand_slab_force()}
        sim.caption = f"3. pull {100 * a.pull:.0f} cm towards the robot (arm gain x{a.gain})"
        h_now = min(hand_h)
        l_a, r_a = aih(grip_in, h_now)
        l_b, r_b = aih(grip_in - a.pull, h_now + a.lift_in_pull)
        path2, frac2 = _line_pair(sim, q, l_a, l_b, r_a, r_b, rng, step=0.01)
        c1 = sim.slab().mean(axis=0).copy()
        h1 = np.mean([sim.hand.contact(s, sim.robot.state()[0])[0] for s in ("left", "right")], axis=0)
        if path2:
            player.move(path2, label="pull", speed=cfg.press_speed * a.pull_speed, gain=stiff, settle=0.4)
            q = path2[-1]
        c2 = sim.slab().mean(axis=0).copy()
        h2 = np.mean([sim.hand.contact(s, sim.robot.state()[0])[0] for s in ("left", "right")], axis=0)
        hand_dx, slab_dx = float(h2[0] - h1[0]), float(c2[0] - c1[0])
        res["pull"] = {"covered": round(frac2, 2), "hand_cm": round(100 * hand_dx, 1), "slab_cm": round(100 * slab_dx, 1),
                       "grip": round(slab_dx / hand_dx, 2) if abs(hand_dx) > 0.005 else None, "contact_N": sim.hand_slab_force()}
        sim.caption = "4. open, lift, back"
        _set_fingers(sim, "both", 0.1, thumb_pitch=0.0, thumb_yaw=0.2, hold_s=0.2, gain=soft)
        l_c, r_c = aih(grip_in - a.pull, top + 0.06)
        path3, _ = _line_pair(sim, q, l_b, l_c, r_b, r_c, rng)
        if path3:
            player.move(path3, label="lift", speed=cfg.speed, gain=soft, settle=0.1)
            q = path3[-1]
        back = sim.checker.route(q, ready, slab=False) or [ready]
        player.move(back, label="back", speed=cfg.speed, gain=soft, settle=0.3)
    except g.Abort as exc:
        res["abort"] = str(exc)[:140]
    c3 = sim.slab().mean(axis=0)
    res["slab_total_cm"] = [round(100 * float(v), 1) for v in (c3 - c0)[:2]]
    sim.caption = f"slab moved {res['slab_total_cm'][0]} cm"
    for _ in range(25):
        sim.robot.tick()
    return res


def pinch_pull(sim, a):
    """Edge pinch: open hand in front of the slab's near edge (edge overhangs the table), forward so the fingers are
    over the top and the thumb under the bottom, close, pull back, open. One or both hands."""
    cfg, player = sim.cfg, sim.player
    soft, stiff = np.ones(17), np.ones(17)
    for sd in ("left", "right"):
        stiff[g.SIDES[sd]] = a.gain
    rng = np.random.default_rng(0)
    ready = sim.layout["transit"][-1].copy()
    mid = a.table_up + S.T / 2 + a.h_offset                 # slab mid-thickness above the rim reference
    pre_in, grip_in = a.edge - a.back_off, a.edge + a.reach
    res = {"args": {k: v for k, v in vars(a).items() if k != "video"}}
    aih = lambda inward, h: ((+a.x, inward, h), (-a.x, inward, h))   # noqa: E731
    c0 = sim.slab().mean(axis=0).copy()
    res["stages_cm"] = {}

    def mark(stage):                       # slab centroid shift along the pull axis since the start, cm (+ = away)
        res["stages_cm"][stage] = round(100 * float(sim.slab().mean(axis=0)[0] - c0[0]), 1)
    try:
        sim.caption = "1. open hands, thumbs down, in front of the edge"
        _set_fingers(sim, "both", 0.0, thumb_pitch=a.thumb_open, thumb_yaw=a.thumb_yaw, hold_s=0.3, gain=soft)
        l0, r0 = aih(pre_in, mid + 0.05)
        q0 = _solve_pair(sim, ready, l0, r0, rng)
        if q0 is None:
            return {**res, "error": "no IK above the pre-grasp"}
        route = sim.checker.route(ready, q0, slab=False) or [q0]
        player.move(route, label="above", speed=cfg.speed, gain=soft, settle=0.2)
        mark("above")
        if getattr(a, "on_ready", None):          # e.g. start the video here: hands already open in front of the slab
            a.on_ready()
        l1, r1 = aih(pre_in, mid)
        path, f1 = _line_pair(sim, route[-1], l0, l1, r0, r1, rng)
        if path:
            player.move(path, label="down", speed=cfg.press_speed, gain=stiff, settle=0.2)
            mark("down")
        q = path[-1] if path else route[-1]
        sim.caption = "2. forward: fingers over the top, thumb under the edge"
        l2, r2 = aih(grip_in, mid)
        path, f2 = _line_pair(sim, q, l1, l2, r1, r2, rng, step=0.008)
        if path:
            player.move(path, label="forward", speed=cfg.press_speed, gain=stiff, settle=0.2)
            mark("forward")
            q = path[-1]
        sim.caption = "3. close: squeeze the edge"
        if getattr(a, "thumb_first", False):      # thumb does the work: it comes up under the edge first and lifts it
            _set_fingers(sim, "both", 0.0, thumb_pitch=a.thumb_close, thumb_yaw=a.thumb_yaw, hold_s=0.4, gain=stiff)
            mark("thumb_up")                      # into the still-open fingers, which then only close down onto it
        _set_fingers(sim, "both", a.curl, thumb_pitch=a.thumb_close, thumb_yaw=a.thumb_yaw, hold_s=0.6, gain=stiff)
        mark("close")
        res["close"] = {"down": round(f1, 2), "forward": round(f2, 2), "contact_N": sim.hand_slab_force()}
        sim.caption = f"4. pull {100 * a.pull:.0f} cm towards the robot"
        l3, r3 = aih(grip_in - a.pull, mid + a.lift_in_pull)
        path, f3 = _line_pair(sim, q, l2, l3, r2, r3, rng, step=0.01)
        c1 = sim.slab().mean(axis=0).copy()
        h1 = np.mean([sim.hand.contact(sd, sim.robot.state()[0])[0] for sd in ("left", "right")], axis=0)
        if path:
            limit = player.error_limit
            if a.pull < 0:                     # push: the slab resists the wrists more than a pull; allow more lag
                player.error_limit = max(limit, getattr(a, "push_error_limit", 0.6))
            try:
                player.move(path, label="pull" if a.pull > 0 else "push", speed=cfg.press_speed * a.pull_speed,
                            gain=stiff, settle=0.4)
            finally:
                player.error_limit = limit
            mark("pull" if a.pull > 0 else "push")
            q = path[-1]
        c2 = sim.slab().mean(axis=0).copy()
        h2 = np.mean([sim.hand.contact(sd, sim.robot.state()[0])[0] for sd in ("left", "right")], axis=0)
        hand_dx, slab_dx = float(h2[0] - h1[0]), float(c2[0] - c1[0])
        res["pull"] = {"covered": round(f3, 2), "hand_cm": round(100 * hand_dx, 1), "slab_cm": round(100 * slab_dx, 1),
                       "hand_dz_cm": round(100 * float(h2[2] - h1[2]), 1),      # actual height change of the hands in the pull
                       "grip": round(slab_dx / hand_dx, 2) if abs(hand_dx) > 0.005 else None, "contact_N": sim.hand_slab_force()}
        sim.caption = "5. release: thumb off, lift straight up, then open"
        if a.release == "flick":                              # old: open everything in place (flicks the slab away)
            _set_fingers(sim, "both", 0.0, thumb_pitch=a.thumb_open, thumb_yaw=a.thumb_yaw, hold_s=0.4, gain=soft)
            mark("open")
        else:
            _set_fingers(sim, "both", a.curl, thumb_pitch=a.thumb_open, thumb_yaw=0.2, hold_s=0.4, gain=stiff)   # thumb away
            mark("thumb_off")
        l4, r4 = aih(grip_in - a.pull, mid + 0.05)           # straight up, clear of the slab top
        path, _ = _line_pair(sim, q, l3, l4, r3, r4, rng)
        if path:
            player.move(path, label="lift", speed=cfg.press_speed, gain=stiff, settle=0.2)
            mark("lift")
            q = path[-1]
        _set_fingers(sim, "both", 0.1, thumb_pitch=0.0, thumb_yaw=0.2, hold_s=0.3, gain=soft)
        mark("open_above")
        back = sim.checker.route(q, ready, slab=False) or [ready]
        player.move(back, label="back", speed=cfg.speed, gain=soft, settle=0.3)
        mark("back")
    except g.Abort as exc:
        res["abort"] = str(exc)[:140]
    c3 = sim.slab().mean(axis=0)
    res["slab_total_cm"] = [round(100 * float(v), 1) for v in (c3 - c0)[:2]]
    sim.caption = f"slab moved {res['slab_total_cm'][0]} cm"
    for _ in range(25):
        sim.robot.tick()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", type=float, default=0.02, help="slab near edge, tray-frame inward (m)")
    ap.add_argument("--inset", type=float, default=0.06, help="grip points this far inside the near edge")
    ap.add_argument("--x", type=float, default=0.22)
    ap.add_argument("--curl", type=float, default=1.0, help="finger closure 0 (flat) .. 1.7 (fist)")
    ap.add_argument("--thumb-pitch", type=float, default=0.0)
    ap.add_argument("--thumb-yaw", type=float, default=0.2)
    ap.add_argument("--press", type=float, default=25.0)
    ap.add_argument("--depth", type=float, default=0.05)
    ap.add_argument("--pull", type=float, default=0.10)
    ap.add_argument("--pull-speed", type=float, default=0.7)
    ap.add_argument("--lift-in-pull", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=4.0)
    ap.add_argument("--press-gain", type=float, default=4.0, help="arm gain multiplier while pressing in (1 = teleop-soft)")
    ap.add_argument("--pinch", action="store_true", help="edge pinch-pull instead of press-and-drag on top")
    ap.add_argument("--thickness", type=float, default=0.058,
                    help="slab thickness (m). Default 0.058: the batt cut in half through its thickness (29 Nov); full batt 0.116")
    ap.add_argument("--table-up", type=float, default=0.0, help="table top above the rim reference (m)")
    ap.add_argument("--table-front", type=float, default=None, help="table front edge, tray-frame inward (m)")
    ap.add_argument("--back-off", type=float, default=0.10, help="pinch: pre-grasp this far in front of the edge")
    ap.add_argument("--reach", type=float, default=0.0, help="pinch: commanded point ends this far past the edge")
    ap.add_argument("--h-offset", type=float, default=0.0, help="pinch: commanded height relative to the slab mid-thickness")
    ap.add_argument("--hand-mu", type=float, default=None, help="hand geom friction (model 1.0)")
    ap.add_argument("--release", default="lift", choices=["lift", "flick"], help="pinch: how to let go")
    ap.add_argument("--thumb-open", type=float, default=0.0)
    ap.add_argument("--thumb-close", type=float, default=0.5)
    ap.add_argument("--thumb-first", action="store_true", help="pinch: close the thumb under the edge before the fingers")
    ap.add_argument("--video", default="runs/videos/robot_soft_pull.mp4")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--closeup", action="store_true", help="video: side view at the right hand")
    a = ap.parse_args()
    if a.thickness and abs(a.thickness - S.T) > 1e-6:
        S.MASS, S.T = S.MASS * a.thickness / S.T, a.thickness          # mass scales with thickness (same wool)
    sim = SoftSlabSim(edge_inward=a.edge, table_up=a.table_up, table_front=a.table_front)
    if a.hand_mu:
        set_hand_friction(sim, a.hand_mu)
    if not a.no_video:
        if a.closeup:      # side view along the slab edge, at the right hand
            sim.start_video(a.video, distance=0.75, azimuth=90, elevation=-4,
                            lookat=(sim.cfg.standoff + 0.12, -a.x, sim.cfg.rim_height + a.table_up + 0.04))
        else:
            sim.start_video(a.video, distance=1.9, azimuth=215, elevation=-28,
                            lookat=(sim.cfg.standoff + 0.2, 0.0, sim.cfg.rim_height + 0.05))
    res = pinch_pull(sim, a) if a.pinch else pull(sim, a)
    sim.close()
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
