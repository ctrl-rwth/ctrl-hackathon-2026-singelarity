"""Scoop-pull: the slab lies shifted away from the robot, far side on the far rim, near edge down on the cavity floor
with a gap to the near wall. Each hand goes fingers-down into that gap (palm facing the slab), down to the cavity
floor, then the fingers curl forward UNDER the slab's near edge, the hands lift and pull towards the robot, and the
fingers open: the far side slides off the far rim and the slab drops into the cavity. MuJoCo 4 (.venv-mj4).

    .venv-mj4/bin/python -m sim.slab_lab.tray_scoop --probe                 # reach map of the fingertip, no physics
    .venv-mj4/bin/python -m sim.slab_lab.tray_scoop --across-cm 6 --width-clearance 0.015 --video runs/videos/tray_scoop_pull.mp4

IK here is not press.py's (palm-down, fingers within -15..+5 deg of level): the controlled point is the middle
fingertip and the hand orientation is fixed: fingers pitched `--pitch` deg below level, pointing away from the robot,
palm facing away from the robot (towards the slab edge). Every pose is checked with press.Checker (robot vs itself
and the trays; the slab ignored).
"""
from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np

import g1_arms as g
import press
from sim.slab_lab import sandwich as S
from sim.slab_lab import tray_pull as T
from sim.slab_lab.robot_pull import set_hand_friction
from sim.grasp import _set_fingers

TIP_ALONG = 0.205          # m from the hand base towards the fingertips (middle tip ends at 0.218)


class TipIK:
    """Fingertip position + full hand orientation, damped least squares over one arm (waist fixed)."""

    def __init__(self, directory, checker, cfg):
        self.body = g.Body(directory, "palm", along=0.0)
        m = self.body.model
        for side in g.SIDES:                                 # move the contact site to the fingertip, on the hand axis
            fingers, palm = self.body.axes[side]
            m.site_pos[self.body.sites[side]] = TIP_ALONG * fingers + 0.0 * palm
        self.checker, self.cfg = checker, cfg

    def frame(self, pitch_deg, yaw_deg=0.0):
        """Desired (fingers, palm-normal) in world: fingers pitch below level towards +x, palm faces forward/up."""
        p, y = np.radians(pitch_deg), np.radians(yaw_deg)
        fingers = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
        palm = np.array([np.sin(p) * np.cos(y), np.sin(p) * np.sin(y), np.cos(p)])
        return fingers, palm

    def solve(self, side, target, seed, pitch_deg, yaw_deg=0.0, iterations=150, tol_deg=6.0):
        b = self.body
        cols = np.arange(17)[g.SIDES[side]]
        q = b.clamp(np.array(seed, float))
        lower, upper = b.lower + 0.02, b.upper - 0.02
        f_des, n_des = self.frame(pitch_deg, yaw_deg)
        posture = q.copy()
        for _ in range(iterations):
            point, fingers, palm, jacp, jacr = b.contact(side, q)
            rot = 0.5 * (np.cross(fingers, f_des) + np.cross(palm, n_des))        # small-angle orientation error
            e = np.concatenate([target - point, 0.25 * rot])
            J = np.vstack([jacp, 0.25 * jacr])[:, cols]
            pinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            step = pinv @ e + (np.eye(len(cols)) - pinv @ J) @ (0.1 * (posture[cols] - q[cols]))
            q[cols] = np.clip(q[cols] + np.clip(step, -0.2, 0.2), lower[cols], upper[cols])
        point, fingers, palm, _, _ = b.contact(side, q)
        err = float(np.linalg.norm(target - point))
        ang = float(np.degrees(np.arccos(np.clip(fingers @ f_des, -1, 1))) + np.degrees(np.arccos(np.clip(palm @ n_des, -1, 1))))
        return q, err, ang

    def why(self, q):
        return sorted(self.checker.touching(q))

    def pose(self, side, aih, seed, pitch, rng, starts=12, verbose=False):
        """Collision-free arm pose for one hand; None + reasons if not found."""
        target = press.tray_point(self.cfg, *aih)
        reasons = []
        for k in range(starts + 1):
            s = np.array(seed, float)
            if k:
                s[g.SIDES[side]] += rng.normal(0, 0.4, 7)
            q, err, ang = self.solve(side, target, s, pitch)
            if err > 0.004 or ang > 8.0:
                reasons.append(f"ik err {100 * err:.1f} cm ang {ang:.0f} deg")
                continue
            hits = self.why(q)
            if hits:
                reasons.append("hits " + ",".join(f"{a}/{b}" for a, b in hits))
                continue
            return q, None
        return None, reasons

    def pair(self, seed, aih_l, aih_r, pitch, rng, starts=12):
        out = np.array(seed, float)
        why = {}
        for side, aih in (("left", aih_l), ("right", aih_r)):
            q, r = self.pose(side, aih, out, pitch, rng, starts)
            if q is None:
                why[side] = r
                continue
            out[g.SIDES[side]] = q[g.SIDES[side]]
        if why:
            return None, why
        hits = self.why(out)
        return (out, None) if not hits else (None, {"both": hits})

    def line(self, q0, a0, a1, x, pitch0, pitch1, rng, step=0.008):
        """Straight fingertip line for both hands (along +-x), pitch blended; returns (path, fraction, why)."""
        a0, a1 = np.asarray(a0, float), np.asarray(a1, float)
        n = max(1, int(np.ceil(np.linalg.norm(a1 - a0) / step)))
        path, q = [], np.array(q0, float)
        for k in range(1, n + 1):
            t = k / n
            p = a0 + t * (a1 - a0)
            qn, why = self.pair(q, (+x, *p), (-x, *p), pitch0 + t * (pitch1 - pitch0), rng, starts=4)
            if qn is None:
                return path, (k - 1) / n, why
            if np.abs(qn - q).max() > 0.35:                    # IK jumped to another branch: not a smooth line
                return path, (k - 1) / n, {"jump": float(np.abs(qn - q).max())}
            path.append(qn)
            q = qn
        return path, 1.0, None


def checker_for(standoff):
    argv = ["sweep", "--face", "palm", "--fingers-up-deg", "-15", "5", "--sim-fingers", "0.35",
            "--model-dir", str(T.ORGANIZER_MODEL)] + (["--standoff", str(standoff)] if standoff else [])
    cfg = press.parse(argv)
    directory = g.model_directory(cfg.model_dir)
    return directory, cfg, press.Checker(press.TrayScene(directory, cfg), cfg)


def probe(a):
    directory, cfg, checker = checker_for(a.standoff)
    ik = TipIK(directory, checker, cfg)
    wrist = g.Body(directory, cfg.face)
    layout = press.plan(wrist, checker, cfg)
    ready = layout["transit"][-1].copy()
    rng = np.random.default_rng(0)
    rows = []
    for pitch in a.pitches:
        for inw in a.inwards:
            line = []
            for h in (0.05, 0.0, -0.04, -0.07, -0.09, -0.105):
                q, why = ik.pair(ready, (+a.x, inw, h), (-a.x, inw, h), pitch, rng, starts=10)
                line.append("ok" if q is not None else ("IK" if all("ik" in r for v in why.values() if isinstance(v, list) for r in v)
                                                         else "hit"))
                if q is None and a.verbose:
                    print(pitch, inw, h, json.dumps(why)[:400])
            rows.append((pitch, inw, line))
            print(f"pitch {pitch:4.0f}  inward {100 * inw:5.1f} cm  h 5,0,-4,-7,-9,-10.5 cm: {line}", flush=True)
    return rows


def scoop(sim, ik, a, out):
    """The scoop sequence with both hands at along +-a.x."""
    player, cfg = sim.player, sim.cfg
    rng = np.random.default_rng(0)
    stiff = np.ones(17)
    for sd in ("left", "right"):
        stiff[g.SIDES[sd]] = a.gain
    ready = sim.layout["transit"][-1].copy()
    e = sim.edge(a.x)
    gap_in = a.tip_inward if a.tip_inward is not None else 0.5 * e["top_inward"] if "top_inward" in e else 0.5 * e["inward"]
    floor = -T.TRAY["cavity_depth"]
    h_low = floor + a.tip_floor
    c0 = sim.slab().mean(axis=0).copy()
    st = out.setdefault("stages_cm", {})

    def mark(k):
        c = sim.slab().mean(axis=0)
        e_ = sim.edge(a.x)
        st[k] = {"slab_dx": round(100 * float(c[0] - c0[0]), 1), "edge_top": round(100 * e_["top"], 1),
                 "edge_bottom": round(100 * e_["bottom"], 1), "edge_inward": round(100 * e_["inward"], 1)}

    plan = {"gap_inward_cm": round(100 * gap_in, 1), "tip_low_cm": round(100 * h_low, 1)}
    out["plan"] = plan
    sim.caption = "1. fingers down, palm to the slab, above the gap"
    _set_fingers(sim, "both", 0.0, thumb_pitch=0.0, thumb_yaw=a.thumb_yaw, hold_s=0.3)
    above = (gap_in, a.above)
    q_up, why = ik.pair(ready, (+a.x, *above), (-a.x, *above), a.pitch, rng, starts=30)
    if q_up is None:
        out["error"] = {"above": why}
        return
    route = sim.checker.route(ready, q_up, slab=False)
    if route is None:
        out["error"] = "no collision-free route to above the gap"
        return
    player.move(route, label="above", speed=cfg.speed, settle=0.3)
    mark("above")
    sim.caption = "2. down into the gap to the cavity floor"
    path, f, why = ik.line(q_up, above, (gap_in, h_low), a.x, a.pitch, a.pitch, rng)
    plan["down"] = round(f, 2)
    if why:
        plan["down_why"] = why
    if path:
        player.move(path, label="down", speed=cfg.press_speed * 2, gain=stiff, settle=0.3)
    q = player.target.copy()
    mark("down")
    if a.push_in:
        sim.caption = "3. tips forward along the floor, under the edge"
        p0, p1 = (gap_in, h_low), (gap_in + a.push_in, h_low)
        path, f, why = ik.line(q, p0, p1, a.x, a.pitch, a.pitch_in, rng)
        plan["push_in"] = round(f, 2)
        if why:
            plan["push_in_why"] = why
        if path:
            player.move(path, label="push_in", speed=cfg.press_speed, gain=stiff, settle=0.3)
            q = path[-1]
        mark("push_in")
        lo = (gap_in + a.push_in * f, h_low)
        pitch_lo = a.pitch + f * (a.pitch_in - a.pitch)
    else:
        lo, pitch_lo = (gap_in, h_low), a.pitch
    sim.caption = "4. curl the fingers under the edge"
    _set_fingers(sim, "both", a.curl, thumb_pitch=a.thumb_close, thumb_yaw=a.thumb_yaw, hold_s=0.8, gain=stiff)
    mark("curl")
    out["grasp_after_curl_cm"] = sim.grasp_check()
    out["contact_after_curl_N"] = sim.hand_slab_force()
    sim.caption = f"5. lift {100 * a.lift:.0f} cm and pull {100 * a.pull:.0f} cm towards the robot"
    hi = (lo[0] - a.pull, lo[1] + a.lift)
    path, f, why = ik.line(q, lo, hi, a.x, pitch_lo, a.pitch_out, rng, step=0.01)
    plan["lift_pull"] = round(f, 2)
    if why:
        plan["lift_pull_why"] = why
    h1 = sim.slab().mean(axis=0).copy()
    if path:
        player.move(path, label="lift_pull", speed=cfg.press_speed * a.pull_speed, gain=stiff, settle=0.5)
        q = path[-1]
    mark("lift_pull")
    out["contact_after_pull_N"] = sim.hand_slab_force()
    reached = (lo[0] + f * (hi[0] - lo[0]), lo[1] + f * (hi[1] - lo[1]))
    pitch_r = pitch_lo + f * (a.pitch_out - pitch_lo)
    sim.caption = "6. open: let the slab drop into the cavity"
    _set_fingers(sim, "both", 0.0, thumb_pitch=0.0, thumb_yaw=a.thumb_yaw, hold_s=1.0, gain=stiff)
    mark("open")
    sim.caption = "7. hands up and out"
    path, f, why = ik.line(q, reached, (reached[0], a.above + 0.03), a.x, pitch_r, a.pitch, rng, step=0.01)
    if path:
        player.move(path, label="out", speed=cfg.speed, settle=0.3)
        q = path[-1]
    back = sim.checker.route(player.target.copy(), ready, slab=False)
    if back:
        player.move(back, label="back", speed=cfg.speed, settle=0.5)
    mark("back")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true", help="reach map only (no physics)")
    ap.add_argument("--pitches", type=float, nargs="+", default=[60, 75, 85])
    ap.add_argument("--inwards", type=float, nargs="+", default=[0.015, 0.03, 0.05])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--across-cm", type=float, default=6.0)
    ap.add_argument("--thickness", type=float, default=0.058, help="slab thickness (m); half batt 0.058")
    ap.add_argument("--width-clearance", type=float, default=0.015, help="TEST: slab narrower across (m)")
    ap.add_argument("--length-clearance", type=float, default=0.012)
    ap.add_argument("--standoff", type=float, default=None)
    ap.add_argument("--x", type=float, default=0.22)
    ap.add_argument("--pitch", type=float, default=80.0, help="fingers below level going down the gap, deg")
    ap.add_argument("--pitch-in", type=float, default=80.0, help="pitch at the end of --push-in")
    ap.add_argument("--pitch-out", type=float, default=80.0, help="pitch at the end of the lift/pull")
    ap.add_argument("--tip-inward", type=float, default=None, help="fingertip line in the gap (default: middle of it)")
    ap.add_argument("--tip-floor", type=float, default=0.012, help="fingertip this high above the cavity floor")
    ap.add_argument("--above", type=float, default=0.06)
    ap.add_argument("--push-in", type=float, default=0.0)
    ap.add_argument("--curl", type=float, default=1.2)
    ap.add_argument("--thumb-yaw", type=float, default=1.0)
    ap.add_argument("--thumb-close", type=float, default=0.0)
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--pull", type=float, default=0.03)
    ap.add_argument("--pull-speed", type=float, default=1.0)
    ap.add_argument("--gain", type=float, default=4.0)
    ap.add_argument("--hand-mu", type=float, default=None, help="TEST: hand friction")
    ap.add_argument("--tray-mu", type=float, default=None, help="TEST: tray friction (realistic 1.3)")
    ap.add_argument("--wool-mu", type=float, default=None, help="TEST: wool friction (realistic 0.8)")
    ap.add_argument("--settle", type=float, default=4.0)
    ap.add_argument("--view", default="top", choices=["top", "overview", "front"])
    ap.add_argument("--video", default="runs/videos/tray_scoop_pull.mp4")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    if a.probe:
        probe(a)
        return
    if abs(a.thickness - S.T) > 1e-6:
        S.MASS, S.T = S.MASS * a.thickness / S.T, a.thickness          # mass scales with thickness (same wool)
    if a.length_clearance:
        S.MASS, S.L = S.MASS * (S.L - a.length_clearance) / S.L, S.L - a.length_clearance
    if a.width_clearance:
        S.MASS, S.W = S.MASS * (S.W - a.width_clearance) / S.W, S.W - a.width_clearance
    if a.tray_mu is not None:
        T.TRAY_FRICTION = a.tray_mu
    if a.wool_mu is not None:
        S.MU_WOOL = a.wool_mu
    sim = T.TraySlabSim(across=a.across_cm / 100.0, settle_s=a.settle, standoff=a.standoff)
    if a.hand_mu:
        set_hand_friction(sim, a.hand_mu)
    ik = TipIK(g.model_directory(sim.cfg.model_dir), sim.checker, sim.cfg)
    e = sim.edge(a.x)
    cm = lambda d: {k: (cm(v) if isinstance(v, dict) else round(100 * v, 1)) for k, v in d.items()}   # noqa: E731
    out = {"args": {k: v for k, v in vars(a).items() if k not in ("pitches", "inwards")}, "edge_cm": cm(e),
           "start_pose": sim.pose()}
    if not a.no_video:
        x0 = sim.cfg.standoff + T.TRAY["rim_width"]
        if a.view == "top":
            sim.start_video(a.video, distance=1.45, azimuth=-35, elevation=-55, lookat=(x0 + 0.15, -0.12, sim.cfg.rim_height - 0.06))
        elif a.view == "front":     # from beyond the far side of the tray, looking back at the near wall and the hands
            sim.start_video(a.video, distance=1.2, azimuth=180 + 25, elevation=-40, lookat=(x0 + 0.05, -0.15, sim.cfg.rim_height - 0.06))
        else:
            sim.start_video(a.video, distance=1.9, azimuth=215, elevation=-28, lookat=(sim.cfg.standoff + 0.25, 0.0, sim.cfg.rim_height))
    try:
        scoop(sim, ik, a, out)
    except g.Abort as exc:
        out["abort"] = str(exc)[:200]
    for _ in range(150):
        sim.robot.tick()
    sim.close()
    out["final_pose"] = sim.pose()
    out["final_edge_cm"] = cm(sim.edge(a.x))
    out["moved_towards_robot_cm"] = round(out["start_pose"]["across_cm"] - out["final_pose"]["across_cm"], 1)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
