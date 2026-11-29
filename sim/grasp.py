"""Grasp primitives for the G1 + Inspire hands on the insulation slab (privileged slab state).

    from sim.tnijdam_primitives import TnijdamPrimitives
    from sim.grasp import SlabGeometry, edge_grab
    sb = TnijdamPrimitives(-2.4, -5.2, 7.0)
    geo = SlabGeometry(sb)            # robot-side / far edges per section, in the tray frame
    edge_grab(sb)                     # grab the robot-side edge with both hands, square it into the cavity

Frames: tray frame of press.py: `along` (m, robot's left +), `inward` (m from the target tray's near inner wall,
into the tray), `height` (m above the rim top). The seated slab's robot-side edge lies on inward = 0.
Helpers `_set_fingers`, `_solve_pair`, `_line_pair` are ported from Derck's sim/motion_primitives.py.
"""
from __future__ import annotations

import numpy as np

import g1_arms as g
import press

SLAB_HALF_THICK = 0.058          # 11.6 cm slab
SLAB_HALF_LEN = 0.605


# ---------------------------------------------------------------------------------------------- perception
class SlabGeometry:
    """Where the slab's long edges are, per section (13 along its length), from the sim state."""

    def __init__(self, sim):
        m, d, cfg = sim.robot.model, sim.robot.data, sim.cfg
        sim.bench_metrics()                                   # builds sim._edge_reader
        mode, items, hw = sim._edge_reader
        rows = []
        for it in items:
            b0, b2 = it if mode == "split" else (it, it)
            for bid, sgn in ((b0, -1), (b2, +1)):
                p = d.xpos[bid] + sgn * hw * d.xmat[bid].reshape(3, 3)[:, 1]
                rows.append(self._to_tray(cfg, p))
        pts = np.array(rows).reshape(-1, 2, 3)                # [section, edge, (along, inward, z_mid)]
        robot_side = np.argmin(pts[:, :, 1].mean(axis=0))      # edge with the smaller inward faces the robot
        self.near = pts[:, robot_side]                         # (along, inward, mid-height above rim)
        self.far = pts[:, 1 - robot_side]
        self.near_top = self.near.copy()
        self.near_top[:, 2] += SLAB_HALF_THICK
        self.far_top = self.far.copy()
        self.far_top[:, 2] += SLAB_HALF_THICK
        p = sim.pose()
        self.along_cm, self.across_cm, self.yaw_deg = p["along_cm"], p["across_cm"], p["yaw_deg"]

    @staticmethod
    def _to_tray(cfg, p):
        yaw = np.radians(cfg.yaw_deg)
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        local = rot.T @ (np.asarray(p[:2]) - np.array([cfg.standoff, cfg.shift]))
        return np.array([local[1], local[0] - press.TRAY["rim_width"], p[2] - cfg.rim_height - cfg.height_offset])

    def near_at(self, along):
        """Robot-side edge at `along` (m): (inward, top height above rim), interpolated over the sections."""
        a = self.near_top[:, 0]
        order = np.argsort(a)
        return (float(np.interp(along, a[order], self.near_top[order, 1])),
                float(np.interp(along, a[order], self.near_top[order, 2])))

    def summary(self):
        ni = self.near[:, 1]
        return {"pose": (self.along_cm, self.across_cm, self.yaw_deg),
                "near_inward_cm": (round(100 * ni.min(), 1), round(100 * ni.max(), 1)),
                "near_top_cm": (round(100 * self.near_top[:, 2].min(), 1), round(100 * self.near_top[:, 2].max(), 1)),
                "far_top_cm": (round(100 * self.far_top[:, 2].min(), 1), round(100 * self.far_top[:, 2].max(), 1))}


# ---------------------------------------------------------------------------------------------- helpers
def _set_fingers(sim, side, value, thumb_pitch=None, thumb_yaw=None, hold_s=0.0, gain=None):
    """All 6 Inspire motors on one or both hands (0 = open/straight, 1.7 = closed)."""
    m, d = sim.robot.model, sim.robot.data
    v = float(np.clip(value, 0.0, 1.7))
    targets = {"thumb_proximal_yaw": float(np.clip(v * 0.70 if thumb_yaw is None else thumb_yaw, -0.1, 1.3)),
               "thumb_proximal_pitch": float(np.clip(v * 0.40 if thumb_pitch is None else thumb_pitch, -0.1, 0.6)),
               "index_proximal": v, "middle_proximal": v, "ring_proximal": v, "pinky_proximal": v}
    for s in (("left", "right") if side == "both" else (side,)):
        for motor in g.FINGER_MOTORS:
            try:
                d.ctrl[m.actuator(f"{'L' if s == 'left' else 'R'}_{motor}").id] = targets[motor]
            except KeyError:
                pass
    if hold_s:
        sim.player.hold(float(hold_s), label="fingers", gain=gain)


def _solve_pair(sim, seed_q, left_aih, right_aih, rng):
    """Collision-free 17-DOF pose with each hand's contact point at its (along, inward, height)."""
    hand, checker, cfg = sim.hand, sim.checker, sim.cfg
    band, bank = np.radians(cfg.fingers_up_deg), np.radians(8)
    q = np.array(seed_q, float)
    arms = {}
    for side, aih in (("left", left_aih), ("right", right_aih)):
        target = press.tray_point(cfg, *aih)
        pose, err, viol = hand.solve(side, target, q, fingers_up=band, bank=bank, heading=(1.0, 0.0), posture=q, iterations=80)
        if err <= press.REACHED and viol <= 0.025 and checker.clear(press.with_arm(q, pose, side)):
            arms[side] = pose[g.SIDES[side]]
            continue
        cands = press.candidates(hand, checker, cfg, side, target, q, q, rng, starts=20, twist=0.0)
        if not cands:
            return None
        arms[side] = cands[0][g.SIDES[side]]
    out = q.copy()
    out[:3] = seed_q[:3]
    out[g.SIDES["left"]], out[g.SIDES["right"]] = arms["left"], arms["right"]
    return out if checker.clear(out) else None


def _line_pair(sim, q0, l0, l1, r0, r1, rng, step=0.012, partial=True):
    """Warm-started straight-line path for both hands; returns (poses, fraction covered)."""
    l0, l1, r0, r1 = (np.asarray(v, float) for v in (l0, l1, r0, r1))
    n = max(1, int(np.ceil(max(np.linalg.norm(l1 - l0), np.linalg.norm(r1 - r0)) / step)))
    path, q = [], np.array(q0, float)
    for k in range(1, n + 1):
        t = k / n
        qn = _solve_pair(sim, q, l0 + t * (l1 - l0), r0 + t * (r1 - r0), rng)
        if qn is None:
            if partial:
                return path, (k - 1) / n
            return None, 0.0
        path.append(qn)
        q = qn
    return path, 1.0


def _guard(sim, limit_n):
    touches = [press.Touch(sim.hand, sim.cfg, s, float(limit_n)) for s in ("left", "right")]

    def guard(q, q_des, kp):
        res = [t(q, q_des, kp) for t in touches]
        return max(r[0] for r in res), any(r[1] for r in res)
    return guard


# ---------------------------------------------------------------------------------------------- primitive
def edge_grab(sim, x=0.22, target_inward=0.015, along_shift=0.0, approach_out=0.03, engage=0.035, grip_depth=0.02,
              close=1.15, lift=0.08, seed=0, log=None):
    """Grab the slab's robot-side edge with both hands and carry it to a squared line.

    1. read the edge (inward, top height) at along = +x (left hand) and -x (right hand)
    2. open fingers, go above a point `approach_out` in front of the edge, descend to `grip_depth` below the edge top
       (force-guarded), slide `engage` onto the edge so the palm is over the top and the fingers hang in front
    3. close the fingers (thumb over, fingers curl under/around the edge face)
    4. move both hands so the edge ends at `target_inward` on both sides (squares yaw, pushes or pulls across),
       plus `along_shift` (m) along the tray
    5. open, lift `lift`, back to the waiting pose
    Returns a dict with what happened at each stage.
    """
    rng = np.random.default_rng(seed)
    cfg, player = sim.cfg, sim.player
    soft = np.ones(17)
    soft[g.SIDES["left"]] = cfg.press_gain
    soft[g.SIDES["right"]] = cfg.press_gain
    geo = SlabGeometry(sim)
    out = {"geometry": geo.summary(), "stages": []}
    note = lambda stage, **kw: out["stages"].append({"stage": stage, **kw})  # noqa: E731
    ready = sim.layout["transit"][-1].copy()

    pts = {}
    for side, along in (("left", +abs(x)), ("right", -abs(x))):
        inward, top = geo.near_at(along)
        pts[side] = (along, inward, top)
    note("perceive", left=[round(v, 3) for v in pts["left"]], right=[round(v, 3) for v in pts["right"]])

    def aih(side, d_in=0.0, h=None, d_al=0.0):
        a, i, t = pts[side]
        return (a + d_al, i + d_in, t if h is None else h)

    # reach band (IK map at |x| = 0.22): 0..13 cm above the rim at inward -6..+6 cm, up to 16-20 cm further in
    H_MAX = 0.13
    h_grip = {s: float(np.clip(pts[s][2] - grip_depth, 0.01, H_MAX - 0.01)) for s in pts}
    h_above = float(min(max(h_grip.values()) + 0.04, H_MAX))
    try:
        _set_fingers(sim, "both", 0.05, thumb_pitch=0.0, thumb_yaw=0.10, hold_s=0.1, gain=soft)
        # above the edge
        l_up, r_up = aih("left", -approach_out, h_above), aih("right", -approach_out, h_above)
        q_up = _solve_pair(sim, ready, l_up, r_up, rng)
        if q_up is None:
            note("approach", ok=False, why="no IK above the edge")
            return out
        route = sim.checker.route(ready, q_up, slab=False) or [q_up]
        player.move(route, label="grab approach", speed=cfg.speed, gain=soft, settle=0.05)
        note("approach", ok=True)
        # down in front of the edge
        l_dn, r_dn = aih("left", -approach_out, h_grip["left"]), aih("right", -approach_out, h_grip["right"])
        path, frac = _line_pair(sim, route[-1], l_up, l_dn, r_up, r_dn, rng)
        res = player.move(path, label="grab down", speed=cfg.press_speed, gain=soft, guard=_guard(sim, 30.0), settle=0.05) if path else "no path"
        note("descend", covered=round(frac, 2), outcome=res)
        q = player.robot.state()[0].copy() if res == "guard" else (path[-1] if path else route[-1])
        # slide onto the edge
        l_en, r_en = aih("left", -approach_out + engage, h_grip["left"]), aih("right", -approach_out + engage, h_grip["right"])
        path, frac = _line_pair(sim, q, l_dn, l_en, r_dn, r_en, rng)
        if path:
            player.move(path, label="grab engage", speed=cfg.press_speed, gain=soft, settle=0.05)
            q = path[-1]
        note("engage", covered=round(frac, 2))
        # close
        _set_fingers(sim, "both", close, thumb_pitch=0.45, thumb_yaw=0.80, hold_s=0.25, gain=soft)
        note("close", value=close)
        # carry: each hand moves by (target - current edge) so the edge lands squared on target_inward
        moves = {s: target_inward - pts[s][1] for s in pts}
        l_to = (l_en[0] + along_shift, l_en[1] + moves["left"], l_en[2] + 0.01)
        r_to = (r_en[0] + along_shift, r_en[1] + moves["right"], r_en[2] + 0.01)
        path, frac = _line_pair(sim, q, l_en, l_to, r_en, r_to, rng, step=0.01)
        before = sim.pose()
        if path:
            player.move(path, label="grab carry", speed=cfg.press_speed * 0.8, gain=soft, settle=0.15)
            q = path[-1]
        after = sim.pose()
        note("carry", covered=round(frac, 2), d_in_cm={s: round(100 * v, 1) for s, v in moves.items()},
             slab_d_across_cm=round(after["across_cm"] - before["across_cm"], 2), slab_d_yaw=round(after["yaw_deg"] - before["yaw_deg"], 2))
        # release + lift
        _set_fingers(sim, "both", 0.15, thumb_pitch=0.05, thumb_yaw=0.15, hold_s=0.12, gain=soft)
        l_lf, r_lf = (l_to[0], l_to[1] - 0.02, l_to[2] + lift), (r_to[0], r_to[1] - 0.02, r_to[2] + lift)
        path, _ = _line_pair(sim, q, l_to, l_lf, r_to, r_lf, rng)
        if path:
            player.move(path, label="grab lift", speed=cfg.speed * 0.8, gain=soft, settle=0.03)
            q = path[-1]
        back = sim.checker.route(q, ready, slab=False) or [ready]
        player.move(back, label="grab back", speed=cfg.speed, gain=soft, settle=0.05)
        note("release", ok=True)
    except g.Abort as exc:
        note("abort", why=str(exc)[:120])
        sim._recover()
    finally:
        _set_fingers(sim, "both", sim.cfg.sim_fingers)
    out["end"] = sim.pose()
    if log is not None:
        log.append(out)
    return out
