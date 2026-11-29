"""Edge pinch-pull (robot_pull.pinch_pull) in the real task geometry: the timber tray (rails around a cavity, as in
sim/level_b_eval.py::add_level_b_scene) instead of a flat table, soft sandwich slab lying shifted away from the robot
so its far edge rests on the far rail and its near edge hangs over the cavity. MuJoCo 4 (.venv-mj4).

    .venv-mj4/bin/python -m sim.slab_lab.tray_pull --across-cm 6 --no-video
    .venv-mj4/bin/python -m sim.slab_lab.tray_pull --across-cm 10 --video runs/videos/tray_pinch_overview.mp4
    .venv-mj4/bin/python -m sim.slab_lab.tray_pull --across-cm 10 --closeup --video runs/videos/tray_pinch_closeup.mp4
    .venv-mj4/bin/python -m sim.slab_lab.tray_pull --across-cm 6 --measure-only      # settle, print the edge, stop

The grasp point is not a constant: after the slab has settled, the near edge is measured from the flex vertices
(inward and top/bottom height at along = +-x) and the pinch is commanded at that edge (`--reach` past it) and at its
mid-thickness (`--h-offset` above it). Frames: tray frame of press.py (along, inward from the near inner wall, height
above the rim top).
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import g1_arms as g
import press
from sim.slab_lab import robot_pull as R
from sim.slab_lab import sandwich as S
from sim.tnijdam_primitives import ORGANIZER_MODEL

TRAY = press.TRAY
TRAY_FRICTION = 1.3


def make_tray_scene(cfg, p, across, friction=TRAY_FRICTION):
    """scene(root): solver options, both trays (rails + backing, as add_level_b_scene) and the soft slab, lying flat
    on the rim plane with its centre `across` m beyond the cavity centre (+ = away from the robot)."""
    place = dict(p, x=cfg.standoff + TRAY["outer_width"] / 2 + across, y=cfg.shift, z=cfg.rim_height + 0.002)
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
        yaw = np.radians(cfg.yaw_deg)
        frame = ET.SubElement(world, "body", name="trays", pos=f"{cfg.standoff} {cfg.shift} 0",
                              quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
        width, length, rim = TRAY["outer_width"], TRAY["outer_length"], TRAY["rim_width"]
        depth, back = TRAY["cavity_depth"], TRAY["backing_thickness"]

        def box(name, centre, size, rgba):
            ET.SubElement(frame, "geom", name=name, type="box", pos=" ".join(f"{v:.4f}" for v in centre),
                          size=" ".join(f"{v / 2:.4f}" for v in size), rgba=rgba, priority="1",
                          friction=f"{friction} .01 .001")

        for index, offset in enumerate((0.0, width + cfg.tray_gap), start=1):
            timber, osb, rail_z = "0.86 0.74 0.52 1", "0.80 0.70 0.45 1", cfg.rim_height - depth / 2
            box(f"tray{index}_backing", (offset + width / 2, 0, cfg.rim_height - depth - back / 2), (width, length, back), osb)
            box(f"tray{index}_near_rail", (offset + rim / 2, 0, rail_z), (rim, length, depth), timber)
            box(f"tray{index}_far_rail", (offset + width - rim / 2, 0, rail_z), (rim, length, depth), timber)
            for sign, end in ((-1, "right"), (1, "left")):
                box(f"tray{index}_end_rail_{end}", (offset + width / 2, sign * (length - rim) / 2, rail_z),
                    (TRAY["inner_width"], rim, depth), timber)
        world.append(ET.fromstring(S.core_xml(place)))
        if skins:
            root.append(ET.fromstring(skins))
    return scene


class TraySlabSim(R.SoftSlabSim):
    """SoftSlabSim, but the slab lies on the real tray. Adds edge / pose / fingertip measurements."""

    def __init__(self, p=R.P, across=0.08, face="palm", sim_fingers=0.35, seed=0, settle_s=4.0, standoff=None):
        argv = ["sweep", "--face", face, "--fingers-up-deg", "-15", "5", "--sim-fingers", str(sim_fingers),
                "--model-dir", str(ORGANIZER_MODEL)] + (["--standoff", str(standoff)] if standoff else [])
        self.cfg = cfg = press.parse(argv)
        directory = g.model_directory(cfg.model_dir)
        self.wrist = g.Body(directory, cfg.face)
        self.hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)
        self.checker = press.Checker(press.TrayScene(directory, cfg), cfg)      # robot vs itself and the trays
        self.layout = press.plan(self.wrist, self.checker, cfg)
        if self.layout is None:        # press.plan only solves near its default standoff: plan the waiting pose with the
            near = press.parse(argv[:-2] + ["--standoff", "0.20"])      # tray closer (stricter), poses are joint space
            self.layout = press.plan(self.wrist, press.Checker(press.TrayScene(directory, near), near), near)
        self.robot = g.SimRobot(directory, make_tray_scene(cfg, p, across, TRAY_FRICTION), fingers=cfg.sim_fingers, face=cfg.face)
        m = self.robot.model
        self.flex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "core")
        self.tray_centre = np.array([cfg.standoff + TRAY["outer_width"] / 2, cfg.shift])
        self.rng = np.random.default_rng(seed)
        self.dims, self.log = {}, []
        v0 = self.slab().copy()                                    # rest grid: which vertex is where in the slab
        if not v0.any():
            mujoco.mj_forward(m, self.robot.data)
            v0 = self.slab().copy()
        self.v0 = v0
        self.is_top = v0[:, 2] > v0[:, 2].max() - 1e-4
        self.is_bottom = v0[:, 2] < v0[:, 2].min() + 1e-4
        self.is_near = v0[:, 0] < v0[:, 0].min() + 1e-4
        self.settle_s = 0.0
        for k in range(int(settle_s / self.robot.dt)):              # let the slab drop / tilt / sag into place
            before = self.slab().copy()
            self.robot.tick()
            self.settle_s = (k + 1) * self.robot.dt
            if k > 25 and np.abs(self.slab() - before).max() / self.robot.dt < 0.003:
                break
        self.player = g.Player(self.robot, self.wrist, speed=cfg.speed)
        self.player.engage()
        self.player.move(self.layout["transit"], label="transit")

    # ---- measurements (tray frame, metres) ------------------------------------------------------
    def inward(self, x):
        return x - self.cfg.standoff - TRAY["rim_width"]

    def edge(self, x_along):
        """Near edge of the slab as it lies now, at along = +-x_along: inward of the edge and height of its top and
        bottom corner above the rim (mean of both sides), plus the per-side values."""
        v = self.slab()
        out = {}
        for side, y in (("left", +x_along), ("right", -x_along)):
            col = np.abs(self.v0[:, 1] - (self.cfg.shift + y))
            sel = self.is_near & (col < col[self.is_near].min() + 1e-4)
            top, bot = v[sel & self.is_top][0], v[sel & self.is_bottom][0]
            out[side] = {"inward": float(self.inward(min(top[0], bot[0]))), "top_inward": float(self.inward(top[0])),
                         "bottom_inward": float(self.inward(bot[0])),
                         "top": float(top[2] - self.cfg.rim_height), "bottom": float(bot[2] - self.cfg.rim_height)}
        for k in ("inward", "top", "bottom"):
            out[k] = float(np.mean([out[s][k] for s in ("left", "right")]))
        out["mid"] = (out["top"] + out["bottom"]) / 2
        return out

    def profile(self, x_along=0.22):
        """(inward, top height, bottom height) in cm across the slab at along = -x_along (right hand)."""
        v = self.slab()
        col = np.abs(self.v0[:, 1] - (self.cfg.shift - x_along))
        sel = col < col.min() + 1e-4
        top, bot = v[sel & self.is_top], v[sel & self.is_bottom]
        order = np.argsort(top[:, 0])
        return [[round(100 * float(self.inward(top[i, 0])), 1), round(100 * float(top[i, 2] - self.cfg.rim_height), 1),
                 round(100 * float(bot[i, 2] - self.cfg.rim_height), 1)] for i in order]

    def pose(self):
        """Final slab pose: centre offset from the cavity centre (cm), top-surface height range above the rim, seated."""
        v, cfg, r = self.slab(), self.cfg, S.DEFAULT["radius"]
        c = v.mean(axis=0)
        top = v[self.is_top][:, 2] - cfg.rim_height
        inw = self.inward(v[:, 0])
        flat_top = S.T - TRAY["cavity_depth"]                     # top height when lying flat on the cavity floor
        inside = bool(inw.min() > -r - 0.005 and inw.max() < TRAY["inner_width"] + r + 0.005)
        low = bool(top.max() < flat_top + 0.025 + r)
        return {"across_cm": round(100 * float(c[0] - self.tray_centre[0]), 1),
                "along_cm": round(100 * float(c[1] - self.tray_centre[1]), 1),
                "top_max_cm": round(100 * float(top.max()), 1), "top_min_cm": round(100 * float(top.min()), 1),
                "near_edge_inward_cm": round(100 * float(inw.min()), 1),
                "far_edge_inward_cm": round(100 * float(inw.max()), 1),
                "flat_top_cm": round(100 * flat_top, 1), "inside_cavity": inside, "seated": inside and low}

    def _surface(self, layer, xy):
        """Height (world z) of the top / bottom vertex layer at world xy: inverse-distance mean of the 4 nearest."""
        v = self.slab()[layer]
        d = np.linalg.norm(v[:, :2] - xy, axis=1)
        i = np.argsort(d)[:4]
        w = 1.0 / (d[i] + 1e-3) ** 2
        return float((w * v[i, 2]).sum() / w.sum())

    def _tip(self, body):
        """World position of the mesh vertex of `body` farthest from its joint (the finger tip)."""
        m, d = self.robot.model, self.robot.data
        b = m.body(body).id
        best, far = d.xpos[b].copy(), 0.0
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] != b or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = m.geom_dataid[gi]
            verts = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            world = d.geom_xpos[gi] + verts @ d.geom_xmat[gi].reshape(3, 3).T
            dist = np.linalg.norm(world - d.xpos[b], axis=1)
            if dist.max() > far:
                far, best = float(dist.max()), world[int(dist.argmax())].copy()
        return best

    def grasp_check(self):
        """Per hand, cm: thumb tip and middle fingertip relative to the slab as it is now. past_edge > 0: beyond the
        near edge (over / under the slab). thumb below_underside > 0: tip lower than the slab's bottom surface there.
        finger into_top > 0: tip lower than the slab's top surface there (dent); < 0: still above it."""
        r, out = S.DEFAULT["radius"], {}
        for side, pre in (("left", "L"), ("right", "R")):
            thumb, finger = self._tip(f"{pre}_thumb_distal"), self._tip(f"{pre}_middle_intermediate")
            v = self.slab()
            col = np.abs(self.v0[:, 1] - thumb[1])
            sel = self.is_near & (col < col[self.is_near].min() + 1e-4)
            edge_x = float(v[sel][:, 0].min()) - r
            out[side] = {
                "thumb_past_edge": round(100 * float(thumb[0] - edge_x), 1),
                "thumb_below_underside": round(100 * (self._surface(self.is_bottom, thumb[:2]) - r - float(thumb[2])), 1),
                "thumb_h_above_rim": round(100 * float(thumb[2] - self.cfg.rim_height), 1),
                "finger_past_edge": round(100 * float(finger[0] - edge_x), 1),
                "finger_into_top": round(100 * (self._surface(self.is_top, finger[:2]) + r - float(finger[2])), 1),
                "finger_h_above_rim": round(100 * float(finger[2] - self.cfg.rim_height), 1)}
        return out


def reach_probe(sim, a, waypoints):
    """Is each waypoint (inward, height) reachable with both hands (IK + collision checker), seeded from the waiting
    pose? For a waypoint that is not, how much higher / nearer would be."""
    rng = np.random.default_rng(1)
    ready = sim.layout["transit"][-1].copy()
    ok = lambda i, h: R._solve_pair(sim, ready, (+a.x, i, h), (-a.x, i, h), rng) is not None   # noqa: E731
    out = {}
    for name, (inw, h) in waypoints.items():
        row = {"inward_cm": round(100 * inw, 1), "height_cm": round(100 * h, 1), "ik": ok(inw, h)}
        if not row["ik"]:
            row["lowest_ok_height_cm"] = next((round(100 * (h + dh), 1) for dh in np.arange(0.01, 0.20, 0.01) if ok(inw, h + dh)), None)
            row["nearest_ok_inward_cm"] = next((round(100 * (inw - di), 1) for di in np.arange(0.01, 0.20, 0.01) if ok(inw - di, h)), None)
        out[name] = row
    return out


def press_down(sim, a, inward, force, depth=0.06):
    """Finish: flat palms above the slab at `inward` (both hands, along +-x), press down until `force` N (guard) or
    `depth` below the current top, hold, lift, back to the waiting pose. Returns heights / slab pose at the bottom."""
    cfg, player = sim.cfg, sim.player
    stiff = np.ones(17)
    for sd in ("left", "right"):
        stiff[g.SIDES[sd]] = a.press_gain
    rng = np.random.default_rng(2)
    ready = sim.layout["transit"][-1].copy()
    prof = sim.profile(a.x)
    top = float(np.interp(100 * inward, [r[0] for r in prof], [r[1] for r in prof])) / 100
    aih = lambda h: ((+a.x, inward, h), (-a.x, inward, h))   # noqa: E731
    res = {"inward_cm": round(100 * inward, 1), "top_cm": round(100 * top, 1)}
    try:
        sim.caption = f"5. palm press at {100 * inward:.0f} cm (stop at {force:.0f} N)"
        R._set_fingers(sim, "both", 0.1, thumb_pitch=0.0, thumb_yaw=0.2, hold_s=0.2, gain=np.ones(17))
        up, dn = aih(top + 0.05), aih(top - depth)
        q_up = R._solve_pair(sim, ready, *up, rng)
        if q_up is None:
            return {**res, "error": "no IK above the press line"}
        player.move(sim.checker.route(ready, q_up, slab=False) or [q_up], label="above", speed=cfg.speed, settle=0.2)
        path, frac = R._line_pair(sim, player.target.copy(), up[0], dn[0], up[1], dn[1], rng, step=0.008)
        out = player.move(path, label="press", speed=cfg.press_speed, gain=stiff, guard=R._guard(sim, force),
                          settle=0.6) if path else "no path"
        res.update(outcome=out, covered=round(frac, 2), contact_N=sim.hand_slab_force(), pose_pressed=sim.pose())
        q = player.target.copy()
        back, _ = R._line_pair(sim, q, dn[0], up[0], dn[1], up[1], rng)
        if back:
            player.move(back, label="lift", speed=cfg.speed, settle=0.1)
            q = back[-1]
        player.move(sim.checker.route(q, ready, slab=False) or [ready], label="back", speed=cfg.speed, settle=0.3)
    except g.Abort as exc:
        res["abort"] = str(exc)[:140]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--across-cm", type=float, default=8.0, help="slab centre beyond the cavity centre, cm (+ = away)")
    ap.add_argument("--thickness", type=float, default=0.058, help="slab thickness (m); full batt 0.116")
    ap.add_argument("--length-clearance", type=float, default=0.012,
                    help="slab is this much shorter than the cavity (m), so its ends do not hang on the end rails")
    ap.add_argument("--standoff", type=float, default=None, help="robot to tray outer wall (m); default 0.20")
    ap.add_argument("--x", type=float, default=0.22)
    ap.add_argument("--curl", type=float, default=1.2)
    ap.add_argument("--thumb-yaw", type=float, default=1.0)
    ap.add_argument("--thumb-open", type=float, default=0.0)
    ap.add_argument("--thumb-close", type=float, default=0.5)
    ap.add_argument("--thumb-first", action="store_true", help="close the thumb under the edge before the fingers")
    ap.add_argument("--back-off", type=float, default=0.11, help="pre-grasp this far in front of the measured edge")
    ap.add_argument("--reach", type=float, default=-0.035, help="commanded point ends this far past the measured edge")
    ap.add_argument("--h-offset", type=float, default=0.0, help="commanded height relative to the measured edge mid-thickness")
    ap.add_argument("--pull", type=float, default=0.08)
    ap.add_argument("--pull-speed", type=float, default=0.7)
    ap.add_argument("--lift-in-pull", type=float, default=0.0)
    ap.add_argument("--gain", type=float, default=4.0)
    ap.add_argument("--release", default="lift", choices=["lift", "flick"])
    ap.add_argument("--settle", type=float, default=4.0, help="max settle time before measuring the edge (s)")
    ap.add_argument("--claw", action="store_true",
                    help="slab too far (near edge down in the cavity): claw the top surface --inset m inside the near edge, "
                         "press --depth into the wool, drag --pull towards the robot so the far edge slides off the far rim")
    ap.add_argument("--inset", type=float, default=0.12)
    ap.add_argument("--depth", type=float, default=0.025)
    ap.add_argument("--press", type=float, default=25.0)
    ap.add_argument("--thumb-pitch", type=float, default=0.0)
    ap.add_argument("--press-gain", type=float, default=4.0)
    ap.add_argument("--press-after", type=float, default=0.0, help="claw: then palm-press down with this force limit (N)")
    ap.add_argument("--press-at", type=float, default=0.18, help="claw: press line, inward (m); arms reach <= ~0.22")
    ap.add_argument("--tray-mu", type=float, default=None, help="TEST: tray friction (realistic 1.3)")
    ap.add_argument("--wool-mu", type=float, default=None, help="TEST: wool flex friction (realistic 0.8); contact uses the max")
    ap.add_argument("--view", default="overview", choices=["overview", "top"], help="top: above/behind the robot, down at the tray")
    ap.add_argument("--width-clearance", type=float, default=0.0,
                    help="TEST: slab this much narrower across (m); 0 = exactly the cavity width")
    ap.add_argument("--strokes", type=int, default=1, help="claw: number of claw-drag strokes (re-grip in between)")
    ap.add_argument("--look-inward", type=float, default=None, help="closeup: camera target inward (m); 0.52 = far wall")
    ap.add_argument("--hand-mu", type=float, default=None, help="TEST: hand geom friction (model 1.0)")
    ap.add_argument("--fingers-up", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                    help="pinch IK: allowed finger pitch above level, deg (default -15 5); negative = fingers down")
    ap.add_argument("--no-tray-check", action="store_true",
                    help="TEST: the planner's collision checker ignores the trays (physics still collides)")
    ap.add_argument("--start-ready", action="store_true", help="video starts once the hands are open in front of the slab")
    ap.add_argument("--measure-only", action="store_true", help="settle, print the edge and the reach probe, stop")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--clamp-reach", action="store_true",
                    help="if the measured edge is below what the arms can reach, raise the commanded height to the lowest "
                         "reachable one and run anyway (shows what the reach limit does)")
    ap.add_argument("--video", default="runs/videos/tray_pinch_overview.mp4")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--closeup", action="store_true", help="video: side view at the right hand")
    a = ap.parse_args()
    if abs(a.thickness - S.T) > 1e-6:
        S.MASS, S.T = S.MASS * a.thickness / S.T, a.thickness          # mass scales with thickness (same wool)
    if a.length_clearance:
        S.MASS, S.L = S.MASS * (S.L - a.length_clearance) / S.L, S.L - a.length_clearance
    if a.width_clearance:      # TEST: narrower slab (flex vertex radius makes the default one 8 mm wider than the cavity)
        S.MASS, S.W = S.MASS * (S.W - a.width_clearance) / S.W, S.W - a.width_clearance
    global TRAY_FRICTION
    if a.tray_mu is not None:      # TEST (not realistic): slippery tray / wool so the drag visibly slides the slab
        TRAY_FRICTION = a.tray_mu
    if a.wool_mu is not None:
        S.MU_WOOL = a.wool_mu
    sim = TraySlabSim(across=a.across_cm / 100.0, settle_s=a.settle, standoff=a.standoff)
    if a.fingers_up:
        sim.cfg.fingers_up_deg = list(a.fingers_up)
    if a.no_tray_check:        # TEST: planner may put the arm against the rails; the simulated robot still hits them
        touching = sim.checker.touching
        sim.checker.touching = lambda pose, slab=False: {p for p in touching(pose, slab) if "trays" not in p}
    cm = lambda d: {k: (cm(v) if isinstance(v, dict) else round(100 * v, 1)) for k, v in d.items()}   # noqa: E731
    e = sim.edge(a.x)
    out = {"across_cm": a.across_cm, "thickness_cm": round(100 * S.T, 1), "settle_s": round(sim.settle_s, 2),
           "edge_cm": cm(e), "profile_right_cm(inward,top,bottom)": sim.profile(a.x), "start_pose": sim.pose()}
    # pinch_pull computes: mid = table_up + T/2 + h_offset, pre = edge - back_off, grip = edge + reach
    a.edge, a.table_up = e["inward"], e["mid"] - S.T / 2
    mid = e["mid"] + a.h_offset
    out["commanded_cm"] = {"edge_inward": round(100 * a.edge, 1), "mid_height": round(100 * mid, 1),
                           "pre_inward": round(100 * (a.edge - a.back_off), 1), "grip_inward": round(100 * (a.edge + a.reach), 1)}
    if not a.no_probe:
        out["reach_probe"] = reach_probe(sim, a, {
            "above": (a.edge - a.back_off, mid + 0.05), "down": (a.edge - a.back_off, mid),
            "forward": (a.edge + a.reach, mid), "pull_end": (a.edge + a.reach - a.pull, mid + a.lift_in_pull),
            "lift": (a.edge + a.reach - a.pull, mid + 0.05)})
        if a.clamp_reach:
            short = [r["lowest_ok_height_cm"] - r["height_cm"] for r in out["reach_probe"].values()
                     if not r["ik"] and r["lowest_ok_height_cm"] is not None]
            if short:
                a.h_offset += max(short) / 100.0
                mid = e["mid"] + a.h_offset
                out["clamped"] = {"raised_by_cm": round(max(short), 1), "mid_height_cm": round(100 * mid, 1)}
    if a.measure_only:
        print(json.dumps(out, indent=1, default=str))
        return
    def _start_video():
        if a.no_video:
            return
        if a.closeup:      # side view along the slab edge, at the right hand
            sim.start_video(a.video, distance=0.75, azimuth=90, elevation=-4,
                            lookat=(sim.cfg.standoff + TRAY["rim_width"] + (a.edge + 0.02 if a.look_inward is None else a.look_inward),
                                    -a.x, sim.cfg.rim_height + (mid if a.look_inward is None else 0.0)))
        elif a.view == "top":      # above / behind the robot's right shoulder, looking down across the tray
            sim.start_video(a.video, distance=1.55, azimuth=-25, elevation=-52,
                            lookat=(sim.cfg.standoff + TRAY["rim_width"] + 0.26, -0.15, sim.cfg.rim_height - 0.05))
        else:
            sim.start_video(a.video, distance=1.9, azimuth=215, elevation=-28,
                            lookat=(sim.cfg.standoff + 0.25, 0.0, sim.cfg.rim_height))

    if a.start_ready:              # video starts with the hands already open in front of the slab
        a.on_ready = _start_video
    else:
        _start_video()
    if a.claw:                                                  # top claw-drag instead of the edge pinch
        grip = a.edge + a.inset
        prof = sim.profile(a.x)                                 # (inward, top, bottom) cm, right hand column
        a.top = float(np.interp(100 * grip, [r[0] for r in prof], [r[1] for r in prof])) / 100
        sim.cfg.press_gain = a.press_gain
        out["claw_cm"] = {"grip_inward": round(100 * grip, 1), "top_there": round(100 * a.top, 1)}
        if a.hand_mu:
            R.set_hand_friction(sim, a.hand_mu)
        res = R.pull(sim, a)
        for _ in range(50):
            sim.robot.tick()
        strokes = [res]
        for k in range(1, a.strokes):                          # re-grip: re-measure the edge / top, claw-drag again
            a.edge = sim.edge(a.x)["inward"]
            grip = a.edge + a.inset
            prof = sim.profile(a.x)
            a.top = float(np.interp(100 * grip, [r[0] for r in prof], [r[1] for r in prof])) / 100
            r_k = R.pull(sim, a)
            for _ in range(50):
                sim.robot.tick()
            r_k.pop("args", None)
            r_k["pose"] = sim.pose()
            strokes.append(r_k)
        if a.strokes > 1:
            out["strokes"] = strokes[1:]
        if a.press_after:
            out["after_pull_pose"] = sim.pose()
            out["press_after"] = press_down(sim, a, a.press_at, a.press_after)
            for _ in range(50):
                sim.robot.tick()
        sim.close()
        res.pop("args", None)
        out.update(claw=res, final_pose=sim.pose(), final_edge_cm=cm(sim.edge(a.x)))
        out["moved_towards_robot_cm"] = round(out["start_pose"]["across_cm"] - out["final_pose"]["across_cm"], 1)
        print(json.dumps(out, indent=1, default=str))
        return
    grasp = {}
    set_fingers = R._set_fingers

    def spy(sim_, side, value, thumb_pitch=None, **kw):       # measure the grasp right after the close
        set_fingers(sim_, side, value, thumb_pitch=thumb_pitch, **kw)
        if not grasp and value == a.curl and thumb_pitch == a.thumb_close:
            grasp.update(sim.grasp_check())
    R._set_fingers = spy
    try:
        res = R.pinch_pull(sim, a)
    finally:
        R._set_fingers = set_fingers
    for _ in range(50):                                         # let the slab come to rest after the release
        sim.robot.tick()
    if a.press_after:                                           # finish with a palm press
        out["after_pull_pose"] = sim.pose()
        out["press_after"] = press_down(sim, a, a.press_at, a.press_after)
        for _ in range(50):
            sim.robot.tick()
    sim.close()
    res.pop("args", None)
    out.update(pinch=res, grasp_after_close_cm=grasp, final_pose=sim.pose(), final_edge_cm=cm(sim.edge(a.x)))
    out["moved_towards_robot_cm"] = round(out["start_pose"]["across_cm"] - out["final_pose"]["across_cm"], 1)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
