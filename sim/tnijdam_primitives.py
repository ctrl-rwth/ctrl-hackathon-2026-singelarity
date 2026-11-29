"""tnijdam primitives: the G1 standing at the tray with the slab on top, ready for one primitive at a time.

Same scene as sim/level_b_eval.py (PD-controlled G1 + Inspire hands, measured trays, deformable
slab) and the same planner/executor that drives the real robot (press.plan_sweep / run_sweep /
run_pass). No policy: you call the primitives yourself, from the CLI or from Python.

    # one push, headless, prints slab pose before/after
    .venv/bin/python -m sim.tnijdam_primitives --along-cm 0 --across-cm -8 --yaw-deg 0 \
        push --x 0.2 --y -0.72 --height 0.0 --heading-deg 90 --length 0.12

    # watch it (macOS needs mjpython for the window)
    .venv/bin/mjpython -m sim.tnijdam_primitives --viewer push --x 0.2 --y -0.72 --height 0.0

    # from Python / a notebook / an agent harness
    from sim.tnijdam_primitives import TnijdamPrimitives
    sb = TnijdamPrimitives(along_cm=0, across_cm=-8, yaw_deg=3)
    sb.pose()                                   # {'along_cm':..,'across_cm':..,'yaw_deg':..,'height_cm':..,'max_edge_cm':..}
    sb.push(x=0.2, y=-0.72, heading_deg=90, length=0.12, height=0.0)
    sb.press()                                  # finishing press pass along the near edge
    sb.snapshot("runs/tnijdam_primitives.png")

Frames (all from slab_env / press.py):
  slab pose: along = along the tray's long side (robot's left is negative x of the block frame),
             across = towards (-) / away from (+) the robot, relative to the target tray's centre.
  push (x, y): where the wrist comes down, in slab_env's tray-block frame; the target tray's outer
             (near) rail is at y = -0.64, heading 90 deg = straight away from the robot.
  height:    wrist underside above the rim; 0.03 = beside the slab (a push), lower/on top = a drag.
"""

import argparse
import json
import sys
from pathlib import Path

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import g1_arms as g  # noqa: E402
import press  # noqa: E402
from sim.level_b_eval import DEFAULT_FRICTION, add_level_b_scene  # noqa: E402
from sim.panel_scene import ASSETS  # noqa: E402

ORGANIZER_MODEL = REPO.parent / "ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq"


# The calibrated slab (slab_model.py, js/slab-calib) rests on the rails like the real one instead of sinking in by
# itself; arms that wait and travel at the default heights run into it (other session, sim/level_b_eval.py:
# elbow 14 N, aborted transits), so plan with the slab on top and approach from higher up.
SLAB_ON_TOP = ()


class TnijdamPrimitives:
    def __init__(self, along_cm=0.0, across_cm=-8.0, yaw_deg=0.0, *, slab_model="mix", friction=DEFAULT_FRICTION,
                 face="back", sim_fingers=0.35, model_dir=None, viewer=False, seed=0,
                 extra_args=None):
        model_dir = model_dir or (str(ORGANIZER_MODEL) if ORGANIZER_MODEL.is_dir() else None)
        argv = ["sweep", "--face", face, "--fingers-up-deg", "-15", "5", "--sim-fingers", str(sim_fingers)]
        if model_dir:
            argv += ["--model-dir", model_dir]
        argv += list(SLAB_ON_TOP if extra_args is None else extra_args)  # e.g. ["--lean-deg", "20", "--standoff", "0.15"]
        self.cfg = cfg = press.parse(argv)
        directory = g.model_directory(cfg.model_dir)
        self.wrist = g.Body(directory, cfg.face)
        self.hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
        self.checker = press.Checker(press.TrayScene(directory, cfg), cfg)
        self.layout = press.plan(self.wrist, self.checker, cfg)
        if self.layout is None:
            raise RuntimeError("no collision-free transit to the waiting pose")

        base_scene = add_level_b_scene(cfg, slab_model=slab_model, friction=friction)

        def scene(root):                     # plus a weld per hand to the slab: the grasp (off until gripping)
            base_scene(root)
            eq = root.find("equality")
            if eq is None:
                eq = ET.SubElement(root, "equality")
            for p in "LR":
                ET.SubElement(eq, "weld", name=f"grip_{p}", body1=f"{p}_hand_base_link", body2="slab", active="false",
                              solref="0.02 1")

        self.robot = g.SimRobot(directory, scene,
                                viewer=viewer, fingers=cfg.sim_fingers, face=cfg.face)
        m, d = self.robot.model, self.robot.data
        self.dims = json.loads((ASSETS / "dimensions.json").read_text())
        self.tray_centre = np.array([cfg.standoff + self.dims["outer_width"] / 2, cfg.shift])
        self.slab_id = m.body("slab").id
        self.slab_q = m.joint("slab_free").qposadr[0]
        self.base_geoms = [i for i in range(m.ngeom)
                           if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("base_")]
        self.rng = np.random.default_rng(seed)
        # as on the robot: arms out to the waiting pose first, then the slab is put down (a slab placed first,
        # too close and turned, sits beside the hanging hands, and the arm swinging out lifts its corner)
        joints = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == self.slab_id]
        self.slab_qpos = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + {0: 7, 1: 4}.get(m.jnt_type[j], 1))
                                         for j in joints])
        self.slab_dofs = np.concatenate([np.arange(m.jnt_dofadr[j], m.jnt_dofadr[j] + {0: 6, 1: 3}.get(m.jnt_type[j], 1))
                                         for j in joints])
        self.slab_rest = d.qpos[self.slab_qpos].copy()               # flat, undeformed
        d.qpos[self.slab_q:self.slab_q + 3] = (0.0, 5.0, 0.2)        # out of the way while the arms go out
        self.player = g.Player(self.robot, self.wrist, speed=cfg.speed)
        self.player.engage()
        self.player.move(self.layout["transit"], label="transit")   # arms to the waiting pose above the tray
        self.reset_slab(along_cm, across_cm, yaw_deg)
        self.log = []

    # ---- state -------------------------------------------------------------------------------
    def reset_slab(self, along_cm, across_cm, yaw_deg, settle_steps=250):
        """Put the slab on top of the tray at this offset and let it settle."""
        d = self.robot.data
        d.qpos[self.slab_qpos] = self.slab_rest
        d.qvel[self.slab_dofs] = 0.0
        yaw = np.pi / 2 + np.radians(yaw_deg)
        xy = self.tray_centre + np.array([across_cm / 100.0, -along_cm / 100.0])
        d.qpos[self.slab_q:self.slab_q + 7] = (*xy, self.cfg.rim_height + self.dims["cavity_depth"] / 2 + 0.01,
                                               np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        d.qvel[self.robot.model.joint("slab_free").dofadr[0]:][:6] = 0
        mujoco.mj_forward(self.robot.model, d)
        for _ in range(settle_steps):
            mujoco.mj_step(self.robot.model, d)

    def pose(self):
        """Slab pose relative to the target tray, plus how far it sits above seated."""
        d = self.robot.data
        pos = d.xpos[self.slab_id][:2] - self.tray_centre
        rot = d.xmat[self.slab_id].reshape(3, 3)
        yaw = (np.arctan2(rot[1, 0], rot[0, 0]) - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
        seated_z = self.cfg.rim_height - self.dims["cavity_depth"] / 2
        floor_z = self.cfg.rim_height - self.dims["cavity_depth"]
        top = -np.inf
        for gid in self.base_geoms:
            h = self.robot.model.geom_size[gid]
            corners = np.array([[sx * h[0], sy * h[1], -h[2]] for sx in (-1, 1) for sy in (-1, 1)])
            top = max(top, float((d.geom_xpos[gid][2] + corners @ d.geom_xmat[gid].reshape(3, 3)[2]).max()))
        return {"along_cm": round(float(-pos[1]) * 100, 2), "across_cm": round(float(pos[0]) * 100, 2),
                "yaw_deg": round(float(np.degrees(yaw)), 2),
                "height_cm": round((float(d.xpos[self.slab_id][2]) - seated_z) * 100, 2),
                "max_edge_cm": round((top - floor_z) * 100, 2) if self.base_geoms else None}

    # ---- primitives --------------------------------------------------------------------------
    def push(self, x, y, heading_deg=90.0, length=0.10, height=0.03, bimanual=False):
        """One sweep: wrist down at (x, y), then `length` metres along `heading_deg`. Returns a result dict."""
        before = self.pose()
        sweep = (x, y, height, np.radians(heading_deg), length)
        try:
            planner = press.plan_bimanual_sweep if bimanual else press.plan_sweep
            res = press.run_sweep(self.player, self.hand, self.cfg, planner(self.hand, self.checker, self.cfg,
                                                                               self.layout, sweep, self.rng))
        except g.Abort as exc:
            res = {"aborted": str(exc)}
            self._recover()
        out = {"primitive": "push", "args": dict(x=x, y=y, heading_deg=heading_deg, length=length, height=height,
                                                 bimanual=bimanual), "before": before, "after": self.pose(), **res}
        self.log.append(out)
        return out

    def _grip(self, side, on):
        """Close (on) or open the simulated grasp: a weld that holds the slab where it is relative to the hand.
        The real Inspire edge grasp can slip (robot, 29 Nov); this one cannot, so sim pulls are optimistic."""
        m, d = self.robot.model, self.robot.data
        eq = m.equality(f"grip_{side[0].upper()}").id
        if on:
            b1, b2 = m.eq_obj1id[eq], m.eq_obj2id[eq]
            r1 = d.xmat[b1].reshape(3, 3)
            m.eq_data[eq, 0:3] = 0.0                                   # anchor at body2's origin
            m.eq_data[eq, 3:6] = r1.T @ (d.xpos[b2] - d.xpos[b1])     # body2 position in body1's frame
            q1inv = np.zeros(4)
            mujoco.mju_negQuat(q1inv, d.xquat[b1])
            rel = np.zeros(4)
            mujoco.mju_mulQuat(rel, q1inv, d.xquat[b2])
            m.eq_data[eq, 6:10] = rel
            m.eq_data[eq, 10] = 1.0                                     # torquescale
        d.eq_active[eq] = 1 if on else 0

    def pull(self, x, distance=0.08, height=0.0, lift=0.03, y=-0.58, reach=0.18):
        """Edge grasp and pull: the hand comes down in front of the slab's near edge at `height` above the rim,
        moves in (up to `reach`) until it meets the edge, grips, pulls `distance` towards the robot while lifting
        `lift`, lets go and goes back. Returns a result dict."""
        before = self.pose()
        side = "right" if x > 0 else "left"
        res = {"side": side, "gripped": False, "pulled_cm": 0.0}
        sweep = (x, y, height, np.radians(90.0), reach)
        try:
            plan_ = press.plan_sweep(self.hand, self.checker, self.cfg, self.layout, sweep, self.rng)
            waiting = self.player.target.copy()
            if self.player.move(plan_["enter"], label="grasp down", speed=self.cfg.press_speed, settle=0.3) == "guard":
                raise g.Abort("met resistance on the way down")
            body, direction = self.hand, plan_["direction"]
            m, d = self.robot.model, self.robot.data
            hand_bodies = {i for i in range(m.nbody) if (m.body(i).name or "").startswith(side[0].upper() + "_")}
            slab_bodies = {i for i in range(m.nbody) if m.body_rootid[i] == self.slab_id}

            def meets_edge(q, q_des, kp):
                # the hand touches the slab (on the robot the operator confirms this at the nudge prompt)
                for i in range(d.ncon):
                    b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
                    if (b1 in hand_bodies and b2 in slab_bodies) or (b2 in hand_bodies and b1 in slab_bodies):
                        return 1.0, True
                return 0.0, False
            start = body.contact(side, self.robot.state()[0])[0]
            met = self.player.move(plan_["along"], label="grasp in", speed=self.cfg.press_speed, guard=meets_edge,
                                   settle=0.3) == "guard"
            res["moved_in_cm"] = round(100 * float(np.linalg.norm((body.contact(side, self.robot.state()[0])[0] - start)[:2])), 1)
            if not met:
                res["stopped"] = "did not meet the slab's edge within reach"
            else:
                self._grip(side, True)
                res["gripped"] = True
                here = self.robot.state()[0]
                point = body.contact(side, here)[0]
                knots, pose = [], self.player.target.copy()
                count = max(1, int(np.ceil(distance / 0.01)))
                back = -np.array([np.cos(np.radians(self.cfg.yaw_deg)), np.sin(np.radians(self.cfg.yaw_deg)), 0.0])
                for k in range(1, count + 1):
                    target = point + back * distance * k / count + np.array([0, 0, lift * k / count])
                    q, error, _ = body.solve(side, target, pose, fingers_up=np.radians(self.cfg.fingers_up_deg),
                                             bank=np.radians(8), posture=pose, iterations=60)
                    if error > 0.01:
                        break
                    pose = press.with_arm(pose, q, side)
                    knots.append(pose)
                if knots:
                    self.player.move(knots, label="pull", speed=self.cfg.press_speed, settle=0.5)
                res["pulled_cm"] = round(100 * float(np.linalg.norm((body.contact(side, self.robot.state()[0])[0] - point)[:2])), 1)
                self._grip(side, False)
            self.player.back_to(waiting, label="grasp back")
        except g.Abort as exc:
            self._grip(side, False)
            res["aborted"] = str(exc)
            self._recover()
        for _ in range(300):                                            # let the slab settle after letting go
            mujoco.mj_step(self.robot.model, self.robot.data)
        out = {"primitive": "pull", "args": dict(x=x, distance=distance, height=height, lift=lift),
               "before": before, "after": self.pose(), **res}
        self.log.append(out)
        return out

    def press(self, force=20.0):
        """Finishing press pass along the near edge (the routine Jakob ran on the robot)."""
        before = self.pose()
        try:
            res = {"points": press.run_pass(self.player, self.wrist, self.cfg,
                                            {**self.layout, "transit": [self.layout["transit"][-1]]},
                                            pause=lambda _: None, limit=force, hold=self.cfg.hold)}
        except g.Abort as exc:
            res = {"aborted": str(exc)}
            self._recover()
        out = {"primitive": "press", "args": {"force": force}, "before": before, "after": self.pose(), **res}
        self.log.append(out)
        return out

    def _recover(self):
        try:
            self.player.target = self.robot.state()[0].copy()
            self.player.move([self.layout["transit"][-1]], label="recover")
        except g.Abort:
            pass

    # ---- output ------------------------------------------------------------------------------
    def snapshot(self, path, width=960, height=720, distance=2.6, azimuth=200, elevation=-35):
        """Offscreen render of the current state (no window needed)."""
        from PIL import Image
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (*self.tray_centre, self.cfg.rim_height)
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        vis = self.robot.model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, width), max(vis.offheight, height)
        with mujoco.Renderer(self.robot.model, height, width) as r:
            r.update_scene(self.robot.data, cam)
            if isinstance(path, (str, Path)):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(r.render()).save(path, format="PNG")  # path or file-like
        return path

    def close(self):
        self.player.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--along-cm", type=float, default=0.0)
    ap.add_argument("--across-cm", type=float, default=-8.0, help="negative = towards the robot (near edge on the rim)")
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--slab-model", default="mix")
    ap.add_argument("--face", choices=("palm", "back"), default="back")
    ap.add_argument("--viewer", action="store_true", help="open a MuJoCo window (macOS: run with mjpython)")
    ap.add_argument("--snapshot", type=Path, default=REPO / "runs/tnijdam_primitives")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("push")
    p.add_argument("--x", type=float, default=0.2, help="|x| >= 0.1: the area in front of the pelvis is out of reach")
    p.add_argument("--y", type=float, default=-0.72)
    p.add_argument("--heading-deg", type=float, default=90.0)
    p.add_argument("--length", type=float, default=0.10)
    p.add_argument("--height", type=float, default=0.03)
    p.add_argument("--bimanual", action="store_true")
    q = sub.add_parser("press")
    q.add_argument("--force", type=float, default=20.0)
    a = ap.parse_args()

    sb = TnijdamPrimitives(a.along_cm, a.across_cm, a.yaw_deg, slab_model=a.slab_model, face=a.face, viewer=a.viewer)
    print("start:", sb.pose(), flush=True)
    sb.snapshot(a.snapshot / "before.png")
    if a.cmd == "push":
        r = sb.push(a.x, a.y, a.heading_deg, a.length, a.height, a.bimanual)
    elif a.cmd == "press":
        r = sb.press(a.force)
    else:
        r = None
    if r:
        print(json.dumps({k: v for k, v in r.items() if k != "points"}, indent=1, default=str))
    sb.snapshot(a.snapshot / "after.png")
    print(f"snapshots: {a.snapshot}/before.png, after.png")
    if a.viewer and sb.robot.viewer is not None:
        input("viewer open: press Enter to quit ")
    sb.close()


if __name__ == "__main__":
    main()
