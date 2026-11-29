"""Simplest grasp test: a rigid wooden plank on the tray's near rim, overhanging towards the robot.

    .venv/bin/python -m sim.plank_grasp                         # right hand, default parameters, with video
    .venv/bin/python -m sim.plank_grasp --h 0.025 --forward 0.06 --close 1.3 --thumb-pitch 0.5

Sequence (one hand):
  1. pre-grasp: hand in front of the plank's near edge at plank height, palm down, fingers straight, thumb dropped
  2. forward `--forward` m, so the edge goes between fingers (on top) and thumb (underneath)
  3. close fingers + thumb
  4. back `--back` m (the pull)
  5. open, lift away
Reports how far the plank moved with the hand (grasp held = plank moved ~ the pull distance).
Frame: tray frame of press.py (along m, inward m from the near inner wall, height m above the rim top).
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import g1_arms as g
import press
from sim.grasp import _set_fingers

PLANK = dict(along=-0.22, size=(0.30, 0.20, 0.02), overhang=0.04)   # size = (inward extent, along extent, thickness)


def add_plank(along=-0.22, size=(0.30, 0.20, 0.02), overhang=0.04, mass=0.4, friction=0.9):
    def extra(root, cfg):
        world = root.find("worldbody")
        sx, sy, sz = size
        x, y, z = 2.0, 2.0, sz / 2 + 0.001                # parked on the floor; place_plank() moves it onto the rim
        b = ET.SubElement(world, "body", name="plank", pos=f"{x:.4f} {y:.4f} {z:.4f}")
        ET.SubElement(b, "freejoint", name="plank_free")
        ET.SubElement(b, "geom", name="plank_geom", type="box", size=f"{sx / 2:.4f} {sy / 2:.4f} {sz / 2:.4f}",
                      mass=f"{mass}", rgba="0.78 0.58 0.32 1", friction=f"{friction} 0.01 0.001",
                      contype="3", conaffinity="3", condim="4")
    return extra


def set_finger_strength(sim, kp=None, torque=None):
    """Scale the Inspire finger actuators: position gain kp (model: 2.0) and torque limit (model: +-1 Nm)."""
    m = sim.robot.model
    for i in range(m.nu):
        name = m.actuator(i).name
        if not any(k in name for k in ("thumb", "index", "middle", "ring", "pinky")):
            continue
        if kp is not None:
            m.actuator_gainprm[i, 0] = kp
            m.actuator_biasprm[i, 1] = -kp
        if torque is not None:
            m.actuator_forcerange[i] = (-torque, torque)
            m.actuator_forcelimited[i] = 1
            j = m.actuator_trnid[i, 0]
            m.jnt_actfrcrange[j] = (-torque, torque)
            m.jnt_actfrclimited[j] = 1
    if torque is not None:                       # coupled (unactuated) finger joints carry load too
        for j in range(m.njnt):
            n = m.joint(j).name
            if any(k in n for k in ("thumb", "index", "middle", "ring", "pinky")):
                m.jnt_actfrcrange[j] = (-torque, torque)


def place_plank(sim, along, overhang, size=(0.30, 0.20, 0.02), settle=200):
    import mujoco
    m, d, cfg = sim.robot.model, sim.robot.data, sim.cfg
    adr = m.joint("plank_free").qposadr[0]
    d.qpos[adr:adr + 7] = (cfg.standoff - overhang + size[0] / 2, cfg.shift + along, cfg.rim_height + size[2] / 2 + 0.002, 1, 0, 0, 0)
    d.qvel[m.joint("plank_free").dofadr[0]:][:6] = 0
    mujoco.mj_forward(m, d)
    for _ in range(settle):
        sim.robot.tick()


def line_one(sim, side, q0, p0, p1, step=0.01):
    """Straight-line path of one hand's contact point, warm-started IK; returns (poses, fraction)."""
    hand, checker, cfg = sim.hand, sim.checker, sim.cfg
    band, bank = np.radians(cfg.fingers_up_deg), np.radians(8)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    path, q = [], np.array(q0, float)
    for k in range(1, n + 1):
        target = press.tray_point(cfg, *(p0 + k / n * (p1 - p0)))
        pose, err, viol = hand.solve(side, target, q, fingers_up=band, bank=bank, heading=(1.0, 0.0), posture=q, iterations=80)
        qn = press.with_arm(q, pose, side)
        if err > press.REACHED or viol > 0.03:
            return path, (k - 1) / n
        path.append(qn)
        q = qn
    return path, 1.0


def cam_snap(sim, path, lookat, azimuth, elevation, distance=0.42, width=640, height=480):
    import mujoco
    from PIL import Image
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    vis = sim.robot.model.vis.global_
    vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
    with mujoco.Renderer(sim.robot.model, height, width) as r:
        r.update_scene(sim.robot.data, cam)
        Image.fromarray(r.render()).save(path)


def plank_state(sim):
    d, m = sim.robot.data, sim.robot.model
    bid = m.body("plank").id
    return d.xpos[bid].copy()


def finger_contacts(sim):
    """Which hand bodies touch the plank, with normal force (N)."""
    out = {}
    for a, _, b, _, f in sim.robot.contacts():
        if "plank" in (a, b) and abs(f) > 0.05:
            other = b if a == "plank" else a
            out[other] = round(out.get(other, 0) + abs(f), 1)
    return out


def run(a):
    from sim.tnijdam_primitives import TnijdamPrimitives
    side = "right" if a.along < 0 else "left"
    # spawn the plank out of the arms' way (the transit to the waiting pose would hit it), then place it
    sim = TnijdamPrimitives(0.0, 0.0, 0.0, scene_extra=add_plank(along=-0.50, overhang=a.overhang, friction=a.plank_friction))  # slab seated, flush
    m = sim.robot.model
    m.body_mass[m.body("plank").id] = a.mass
    place_plank(sim, a.along, a.overhang)
    set_finger_strength(sim, a.finger_kp, a.finger_torque)
    cfg, player = sim.cfg, sim.player
    soft = np.ones(17)
    soft[g.SIDES[side]] = cfg.press_gain if a.soft else 1.0
    edge_inward = -press.TRAY["rim_width"] - a.overhang                 # plank near edge, tray frame
    if a.video:
        x0 = plank_state(sim)
        sim.start_video(a.video, distance=0.75, azimuth=a.azimuth, elevation=-18, lookat=tuple(x0))
    log = []

    def note(stage, **kw):
        p = plank_state(sim)
        palm = sim.robot.data.xpos[sim.robot.model.body("R_hand_base_link" if side == "right" else "L_hand_base_link").id]
        row = {"stage": stage, "plank_xyz_cm": [round(100 * v, 1) for v in p], "palm_xyz_cm": [round(100 * v, 1) for v in palm],
               "contacts": finger_contacts(sim), **kw}
        log.append(row)
        print(json.dumps(row), flush=True)
        if a.snaps:
            a.snaps.mkdir(parents=True, exist_ok=True)
            for tag, az, el in (("side", 90, -2), ("robot", 200, -30)):
                sim.snapshot(a.snaps / f"{len(log):02d}_{stage}_{tag}.png", width=640, height=480, distance=0.45, azimuth=az, elevation=el) if False else None
                cam_snap(sim, a.snaps / f"{len(log):02d}_{stage}_{tag}.png", p, az, el)

    p_start = plank_state(sim)
    note("start")
    ready = sim.layout["transit"][-1].copy()
    if a.jaw:   # place by the measured jaw: closed-hand pinch centre is +6.5 cm inward, -0.5 cm down from the commanded point
        final = np.array([a.along, edge_inward + a.overhang / 2 - 0.065, a.plank_mid + 0.005])
        pre = final - np.array([0.0, a.forward, 0.0])
    else:
        pre = np.array([a.along, edge_inward - a.standoff_hand, a.h])
    grip = pre + np.array([0.0, a.forward, 0.0])
    back = grip + np.array([0.0, -a.back, a.lift_during_pull])
    try:
        sim.caption = "1. open hand, pre-grasp in front of the plank edge"
        _set_fingers(sim, side, 0.0, thumb_pitch=a.thumb_open_pitch, thumb_yaw=a.thumb_yaw, hold_s=0.2, gain=soft)
        above = pre + np.array([0.0, 0.0, a.approach_up])        # come in from above, in free air in front of the edge
        target = press.tray_point(cfg, *above)
        cands = press.candidates(sim.hand, sim.checker, cfg, side, target, ready, ready, np.random.default_rng(0), starts=24, twist=0.0)
        if not cands:
            note("pre-grasp", ok=False, why="no IK above the pre-grasp pose")
            return log
        route = sim.checker.route(ready, cands[0], slab=False) or [cands[0]]
        player.move(route, label="above", speed=cfg.speed, gain=soft, settle=0.2)
        down, frac = line_one(sim, side, route[-1], above, pre)
        if frac < 1.0:
            note("pre-grasp", ok=False, why=f"descent only {frac:.0%} reachable")
            return log
        player.move(down, label="pre-grasp", speed=cfg.press_speed, gain=soft, settle=0.2)
        route = route + down
        note("pre-grasp", ok=True)
        sim.caption = "2. forward: edge between fingers and thumb"
        path, frac = line_one(sim, side, route[-1], pre, grip)
        if path:
            player.move(path, label="forward", speed=cfg.press_speed, gain=soft, settle=0.2)
        note("forward", covered=round(frac, 2))
        sim.caption = "3. close fingers + thumb"
        _set_fingers(sim, side, a.close, thumb_pitch=a.thumb_pitch, thumb_yaw=a.thumb_yaw, hold_s=0.5, gain=soft)
        note("close")
        sim.caption = "4. pull back"
        q = path[-1] if path else route[-1]
        path2, frac2 = line_one(sim, side, q, grip, back)
        soft[g.SIDES[side]] = a.arm_gain                      # tense the arm for the pull
        p_before = plank_state(sim)
        if path2:
            player.move(path2, label="pull", speed=cfg.press_speed * 0.7, gain=soft, settle=0.3)
        p_after = plank_state(sim)
        note("pull", covered=round(frac2, 2), hand_moved_cm=round(100 * a.back * frac2, 1),
             plank_moved_cm=round(100 * float(np.linalg.norm((p_after - p_before)[:2])), 1))
        sim.caption = "5. open and lift"
        _set_fingers(sim, side, 0.0, thumb_pitch=a.thumb_open_pitch, thumb_yaw=a.thumb_yaw, hold_s=0.3, gain=soft)
        q = path2[-1] if path2 else q
        up, _ = line_one(sim, side, q, back, back + np.array([0, -0.03, 0.08]))
        if up:
            player.move(up, label="lift", speed=cfg.speed, gain=soft, settle=0.1)
        note("release")
    except g.Abort as exc:
        note("abort", why=str(exc)[:120])
    finally:
        p_end = plank_state(sim)
        sim.caption = f"plank moved {100 * np.linalg.norm((p_end - p_start)[:2]):.1f} cm"
        for _ in range(25):
            sim.robot.tick()
        sim.close()
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--along", type=float, default=-0.22, help="plank position along the tray; <0 = right hand")
    ap.add_argument("--overhang", type=float, default=0.04)
    ap.add_argument("--h", type=float, default=0.02, help="hand contact point height above the rim during the grasp")
    ap.add_argument("--standoff-hand", type=float, default=0.05, help="pre-grasp: this far in front of the plank edge")
    ap.add_argument("--forward", type=float, default=0.06)
    ap.add_argument("--back", type=float, default=0.10)
    ap.add_argument("--lift-during-pull", type=float, default=0.0)
    ap.add_argument("--close", type=float, default=1.2)
    ap.add_argument("--thumb-pitch", type=float, default=0.5)
    ap.add_argument("--thumb-open-pitch", type=float, default=0.0)
    ap.add_argument("--thumb-yaw", type=float, default=1.0)
    ap.add_argument("--soft", action="store_true", help="soft arm gains (press gain) instead of stiff")
    ap.add_argument("--azimuth", type=float, default=230)
    ap.add_argument("--video", type=Path, default=Path("runs/videos/plank_grasp.mp4"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--plank-friction", type=float, default=0.9)
    ap.add_argument("--arm-gain", type=float, default=1.0, help="arm gain multiplier during the pull")
    ap.add_argument("--jaw", action="store_true", help="place the hand from the measured jaw geometry (ignores --h/--standoff-hand)")
    ap.add_argument("--plank-mid", type=float, default=0.01, help="plank mid-thickness above the rim, m")
    ap.add_argument("--approach-up", type=float, default=0.08)
    ap.add_argument("--mass", type=float, default=1.48, help="plank mass, kg (sim slab: 1.48)")
    ap.add_argument("--finger-kp", type=float, default=None, help="finger position gain (model 2.0)")
    ap.add_argument("--finger-torque", type=float, default=None, help="finger torque limit Nm (model 1.0)")
    ap.add_argument("--snaps", type=Path, default=None, help="save side/robot-view images at every stage here")
    a = ap.parse_args()
    if a.no_video:
        a.video = None
    run(a)


if __name__ == "__main__":
    main()
