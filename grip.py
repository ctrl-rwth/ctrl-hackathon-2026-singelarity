"""Grip test: can the G1's hand hold the slab well enough to pull or push it?

    python grip.py fingers --robot IF [--pose fist|open]             both hands into fists (thumbs folded in last) and leave
                                                                     them, as press.py assumes for presses on a slab
    python grip.py hands --robot IF                                  fingers only: open, claw, hold, open
    python grip.py run --robot IF [--side right] [--distance -0.08]  the full test, below
    python grip.py run                                               the same in simulation (motion check only)

`run`: the arm(s) go over the tray (press.py's way out and transit), then each gripping hand to a hover
pose: palm down, fingers open and pointing into the tray, --hover above the rim at --along / --inward.
The operator places the slab under the hand(s) and presses Enter. Each hand comes down until it presses on
the slab with --press newtons (press.py's touch guard), the fingers close into the grip (--fingers,
--thumb-bend, --thumb-rotation; default a claw: four fingers curled, thumb open), and after Enter the arm(s)
move --distance along the tray's depth (negative = towards the robot, a pull) at constant height, stopping
if the slab holds back more than --pull-limit newtons per hand. Then the fingers open, the hand lifts and the
arms go back the way they came. The operator is asked how far the slab moved; with the arm's force trace
that says how much a grip can pull. Ctrl-C at any point: the fingers open first, then the arms retrace.

Inspire hands on rt/inspire/{cmd,state} (as deployment/g1/backends.py): 12 motors. On the robot on 29 Nov 0-5 drove
the LEFT hand and 6-11 the right (commands and state alike), the reverse of deployment/g1/joints.py; the service reads
the two hands from two USB serial ports, whose order may change at boot, so check with `fingers` and flip with
--hands-order if a run moves the wrong hand. Per hand 6 motors
in the order pinky, ring, middle, index, thumb bend, thumb rotation; q from 0 (closed) to 1 (open). The
hand service must be running on the robot, as for the deployment loop.

Settings of press.py (--standoff, --lean-deg, --speed, --press-speed, --press-gain, --robot, ...) apply;
the same stance rules hold: run press.py stance first and do not move the feet.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

import g1_arms as g
import press as P

FINGERS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rotation")
OFFSET = {"left": 0, "right": 6}       # measured on the robot 2026-11-29 (see --hands-order); team code says the reverse
OPEN = np.ones(6)


def grip_pose(args):
    return np.array([args.fingers] * 4 + [args.thumb_bend, args.thumb_rotation], float)


class RealHands:
    """Commands and reads the Inspire hands over DDS (the channel factory is already up from RealRobot)."""

    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        self.q = np.ones(12)
        self.msg = MotorCmds_()
        self.msg.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(12)]
        self.pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
        self.pub.Init()
        self.state, self.stamp = None, 0.0
        self.sub = ChannelSubscriber("rt/inspire/state", MotorStates_)
        self.sub.Init(self._on_state, 10)
        deadline = time.monotonic() + 3.0
        while self.state is None:
            if time.monotonic() > deadline:
                raise g.Abort("no rt/inspire/state within 3 s: is the hand service running on the robot?")
            time.sleep(0.05)

    def _on_state(self, msg):
        states = list(msg.states)[:12]
        self.state = (np.array([s.q for s in states]), np.array([getattr(s, "tau_est", np.nan) for s in states]))
        self.stamp = time.monotonic()

    def set(self, side, q6):
        self.q[OFFSET[side]:OFFSET[side] + 6] = np.clip(q6, 0.0, 1.0)
        for i in range(12):
            self.msg.cmds[i].q = float(self.q[i])
        self.pub.Write(self.msg)

    def read(self):
        if self.state is None or time.monotonic() - self.stamp > 0.5:
            return np.full(12, np.nan), np.full(12, np.nan)
        return self.state


class SimHands:
    """The same interface on the simulated hand: Inspire q (1 open .. 0 closed) to the model's finger motors."""

    def __init__(self, scene):
        self.scene = scene
        self.q = np.ones(12)

    def set(self, side, q6):
        self.q[OFFSET[side]:OFFSET[side] + 6] = np.clip(q6, 0.0, 1.0)
        prefix = "L" if side == "left" else "R"
        pinky, ring, middle, index, bend, rotation = self.q[OFFSET[side]:OFFSET[side] + 6]
        targets = {"pinky_proximal": pinky, "ring_proximal": ring, "middle_proximal": middle, "index_proximal": index,
                   "thumb_proximal_pitch": bend, "thumb_proximal_yaw": rotation}
        for motor, value in targets.items():
            self.scene.data.ctrl[self.scene.model.actuator(f"{prefix}_{motor}").id] = 1.7 * (1.0 - value)

    def read(self):
        return self.q.copy(), np.full(12, np.nan)


class HandLog:
    def __init__(self):
        self.rows = []

    def add(self, t, label, hands):
        q, tau = hands.read()
        self.rows.append((t, label, hands.q.copy(), q, tau))

    def save(self, path):
        if self.rows:
            t, label, cmd, q, tau = zip(*self.rows)
            np.savez_compressed(path, time=np.array(t), label=np.array(label), command=np.array(cmd), q=np.array(q),
                                tau=np.array(tau), names=np.array([f"{s}_{f}" for s in ("right", "left") for f in FINGERS]))


def ramp(player, hands, log, sides, start, goal, seconds, label, gain=None):
    """Move the fingers of `sides` from `start` to `goal` (6 values each) while the arms hold their pose."""
    steps = max(1, int(seconds / player.robot.dt))
    for step in range(steps):
        a = (step + 1) / steps
        for side in sides:
            hands.set(side, start + a * (goal - start))
        player.hold(player.robot.dt, label=label, gain=gain)
        log.add(player.clock, label, hands)


class SteerDone(Exception):
    """The operator finished a steered press: go back the way the arm came."""


def steer(player, palm, checker, hands, log, side, cfg, args, soft, robot, result):
    """Operator-steered press: the fist is moved in small steps; moving down into the slab is the press, at the arm's
    normal stiffness, stopping when the force passes --steer-force."""
    yaw = np.radians(cfg.yaw_deg)
    inward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    ramp(player, hands, log, [side], OPEN, np.zeros(6), 1.0, "fist", gain=soft)
    presses = result.setdefault("steer", [])
    while True:
        typed = input(f"Steer the {side} fist: +2 / -1 = in / out (cm), l+3 / l-3 = along (+ = robot's left), h-3 / h+1 = "
                      f"down / up (down into the slab presses, stops at {args.steer_force:.0f} N). Enter = done, go back. ").strip().lower()
        if not typed:
            raise SteerDone()
        axis = {"l": left, "h": np.array([0.0, 0.0, 1.0])}.get(typed[0], inward)
        try:
            cm = float(typed.lstrip("lh").replace(",", "."))
        except ValueError:
            print("e.g. +2, -1, l+3, h-3, or Enter")
            continue
        pose = player.target.copy()
        knots = line_knots(palm, checker, side, pose, palm.contact(side, pose)[0], axis * cm / 100, cfg, args, step=0.005, trays=False)
        if not knots:
            continue
        zero, peak = [], [0.0]

        def pressing(q, q_des, kp):
            f = -palm.push_force(side, q, (kp * (q_des - q))[g.SIDES[side]], np.array([0.0, 0.0, -1.0]))
            if len(zero) < 10:
                zero.append(f)
                return 0.0, False
            net = f - float(np.median(zero))
            peak[0] = max(peak[0], net)
            return net, net > args.steer_force
        down = typed.startswith("h") and cm < 0
        outcome = player.move(knots, label="steer press" if down else "steer", speed=cfg.press_speed, gain=None,
                              guard=pressing if down else None, settle=0.3)
        if down:
            player.hold(args.steer_hold, label="steer hold")
            print(f"  pressed: up to {peak[0]:.0f} N" + (" (force limit: stopped there)" if outcome == "guard" else ""))
            presses.append({"cm": cm, "peak_n": round(peak[0], 1), "stopped_by_force": outcome == "guard"})


def line_knots(palm, checker, side, base, start_point, delta, cfg, args, step=0.01, fingers_up=None, trays=True):
    """Arm poses that move the palm point from `start_point` by `delta` (metres, robot frame) in `step` pieces,
    keeping the hand palm down; stops early where the arm cannot follow or would touch the tray."""
    knots, pose = [], base.copy()
    count = max(1, int(np.ceil(np.linalg.norm(delta) / step)))
    for k in range(1, count + 1):
        q, error, _ = palm.solve(side, start_point + delta * k / count, pose,
                                 fingers_up=np.radians(args.fingers_up if fingers_up is None else fingers_up),
                                 bank=np.radians(8), heading=np.array([1.0, 0.0]), posture=pose)
        candidate = P.with_arm(pose, q, side)
        if trays:
            clear = checker.clear_line(pose, candidate, slab=False)
        else:                     # operator-steered: the model's tray height is not trusted, only self-contact counts
            clear = not {pair for pair in checker.touching(candidate)
                         if tuple(sorted(pair)) not in checker.neighbours and not any("tray" in name for name in pair)}
        if error > 0.01 or not clear:
            why = f"out of reach ({100 * error:.1f} cm off)" if error > 0.01 else \
                  "would touch " + ", ".join(" / ".join(pair) for pair in sorted(checker.touching(candidate)))
            print(f"  {side} hand: the straight move stops after {100 * np.linalg.norm(delta) * (k - 1) / count:.0f} of "
                  f"{100 * np.linalg.norm(delta):.0f} cm: {why}")
            break
        knots.append(candidate)
        pose = candidate
    return knots


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=True)
    parser.add_argument("command", choices=("hands", "run", "fingers"))
    parser.add_argument("--side", choices=("left", "right", "both"), default=None,
                        help="hand(s) to use: right by default for hands/run, both for fingers")
    parser.add_argument("--hands-order", choices=("left-first", "right-first"), default="left-first",
                        help="which hand motors 0-5 drive (left-first measured on 29 Nov; may change after a reboot)")
    parser.add_argument("--pose", choices=("fist", "open"), default="fist", help="fingers: the pose to leave the hands in")
    parser.add_argument("--along", type=float, default=0.20, help="metres from the tray centre along its near edge; "
                        "the left hand goes to +along (robot's left), the right hand to -along")
    parser.add_argument("--inward", type=float, default=0.10, help="metres from the near inner face into the tray")
    parser.add_argument("--hover", type=float, default=0.22, help="palm height above the rim while waiting, metres")
    parser.add_argument("--floor", type=float, default=0.0, help="lowest the palm goes looking for the slab, metres above the rim")
    parser.add_argument("--edge-inward", type=float, default=None, help="EDGE GRASP: the slab's near edge, metres from the near "
                        "inner face (from tools/gm461/gm461.py); the hand comes down in front of it and moves into it")
    parser.add_argument("--edge-top", type=float, default=None, help="edge grasp: the slab's top at its near edge, metres above the rim")
    parser.add_argument("--approach", type=float, default=0.08, help="edge grasp: palm point this far in front of the edge on the way down")
    parser.add_argument("--insert", type=float, default=0.04, help="edge grasp: palm point this far past the edge after moving in")
    parser.add_argument("--in-limit", type=float, default=12.0, help="edge grasp: stop moving in when the slab pushes back this hard, N")
    parser.add_argument("--palm-gap", type=float, default=0.01, help="edge grasp: palm this far above the slab's top while moving in")
    parser.add_argument("--press", type=float, default=8.0, help="downward force that ends the descent (on the slab), N")
    parser.add_argument("--distance", type=float, default=-0.08, help="metres to move along the tray's depth while gripping; "
                        "negative = towards the robot (pull)")
    parser.add_argument("--pull-fingers-up", type=float, nargs=2, default=(-10.0, 30.0), metavar=("LOW", "HIGH"),
                        help="degrees the fingers may point above level while pulling and lifting (the wrist may straighten)")
    parser.add_argument("--pull-lift", type=float, default=0.0, help="raise the hand this much over the move (metres): a pull "
                        "that lifts the edge (as people do) also keeps the forearm off the near rail")
    parser.add_argument("--steer", action="store_true", help="run: operator-steered press with a fist (nudges; down presses)")
    parser.add_argument("--steer-force", type=float, default=40.0, help="steer: a downward move stops at this force, N")
    parser.add_argument("--steer-hold", type=float, default=1.0, help="steer: seconds to keep pressing after a downward move")
    parser.add_argument("--pull-limit", type=float, default=30.0, help="stop the move when the slab holds back this hard, N per hand")
    parser.add_argument("--fingers", type=float, default=0.3, help="grip: pinky..index position, 0 closed .. 1 open")
    parser.add_argument("--thumb-bend", type=float, default=1.0, help="grip: thumb bend, 0 closed .. 1 open")
    parser.add_argument("--thumb-rotation", type=float, default=1.0, help="grip: thumb rotation, 0 .. 1")
    parser.add_argument("--grip-time", type=float, default=1.5, help="seconds to close the fingers")
    parser.add_argument("--palm-along", type=float, default=0.06, help="the hand's reference point, metres from the hand base "
                        "towards the fingers (mid palm)")
    parser.add_argument("--fingers-up", type=float, nargs=2, default=(-5.0, 10.0), metavar=("LOW", "HIGH"),
                        help="degrees the fingers may point above level at the grip")
    own, rest = parser.parse_known_args(argv)
    cfg = P.parse(["ready"] + rest)
    return own, cfg


def main(argv=None):
    args, cfg = parse(sys.argv[1:] if argv is None else argv)
    OFFSET.update({"left": 0, "right": 6} if args.hands_order == "left-first" else {"right": 0, "left": 6})
    on_robot = cfg.robot is not None
    if args.side is None and args.command != "fingers":
        args.side = "right"
    sides = ("left", "right") if args.side == "both" else (args.side,)
    goal = grip_pose(args)

    if args.command == "fingers":
        # Put the fingers in a pose and leave them there (the Inspire fingers hold their last position).
        # fist: the four fingers close first, then the thumb rotates in and bends over them, as press.py's
        # plan assumes for every press on a slab. open: the reverse order.
        if not on_robot:
            raise SystemExit("fingers needs --robot INTERFACE")
        g.RealRobot(cfg.robot, cfg.domain)
        hands = RealHands()
        sides = ("left", "right") if args.side in ("both", None) else (args.side,)
        current = {side: hands.read()[0][OFFSET[side]:OFFSET[side] + 6] for side in sides}
        for side in sides:
            if np.isnan(current[side]).any():
                current[side] = hands.q[OFFSET[side]:OFFSET[side] + 6].copy()
        if args.pose == "fist":
            stages = [("fingers", [0, 1, 2, 3], 0.0, 1.5), ("thumb in", [5], 0.0, 1.0), ("thumb bend", [4], 0.0, 1.0)]
        else:
            stages = [("thumb bend", [4], 1.0, 1.0), ("thumb out", [5], 1.0, 1.0), ("fingers", [0, 1, 2, 3], 1.0, 1.5)]
        input(f"The {' and '.join(sides)} hand(s) will go to '{args.pose}'. Nothing in or near the hands? Enter. ")
        for name, motors, value, seconds in stages:
            start = {side: current[side].copy() for side in sides}
            steps = max(1, int(seconds / 0.02))
            for step in range(steps):
                for side in sides:
                    current[side][motors] = start[side][motors] + (step + 1) / steps * (value - start[side][motors])
                    hands.set(side, current[side])
                time.sleep(0.02)
        time.sleep(0.5)
        q, _ = hands.read()
        for side in sides:
            print(f"{side}: commanded {np.round(current[side], 2)}  measured {np.round(q[OFFSET[side]:OFFSET[side] + 6], 2)}  "
                  f"({', '.join(FINGERS)}; 1 open, 0 closed)")
        return 0

    if args.command == "hands":
        if not on_robot:
            raise SystemExit("hands needs --robot INTERFACE")
        g.RealRobot(cfg.robot, cfg.domain)                     # brings up DDS; the arms are not touched
        hands = RealHands()
        log = HandLog()
        input(f"The {' and '.join(sides)} hand(s) will open, close into the grip and open again. Hands clear? Enter. ")
        for label, target, seconds in (("open", OPEN, 1.0), ("grip", goal, args.grip_time), ("hold", goal, 2.0), ("open", OPEN, 1.5)):
            start = hands.q[OFFSET[sides[0]]:OFFSET[sides[0]] + 6].copy()
            steps = max(1, int(seconds / 0.02))
            for step in range(steps):
                for side in sides:
                    hands.set(side, start + (step + 1) / steps * (target - start))
                time.sleep(0.02)
                log.add(time.monotonic(), label, hands)
            q, tau = hands.read()
            for side in sides:
                part = slice(OFFSET[side], OFFSET[side] + 6)
                print(f"{label:5s} {side:5s} command {np.round(hands.q[part], 2)}  state {np.round(q[part], 2)}  tau {np.round(tau[part], 2)}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log.save(g.REPO / "runs" / f"{stamp}-grip-hands-robot-hands.npz")
        return 0

    cfg.face = "palm"                                          # the hands travel palm down the whole way
    cfg.sim_fingers = 0.0                                      # ... and open: check clearances with the fingers as they are
    directory = g.model_directory(cfg.model_dir)
    body = g.Body(directory, cfg.face)
    scene = P.TrayScene(directory, cfg, viewer=cfg.viewer and not on_robot)
    checker = P.Checker(scene, cfg)
    # A strongly bent wrist brings its roll and yaw links within the checker's 8 mm margin; they are two joints apart
    # and the joint limits keep them from colliding, so (as for neighbours at rest) the pair is ignored here.
    checker.neighbours |= {tuple(sorted((f"{s}_wrist_roll_link", f"{s}_wrist_yaw_link"))) for s in ("left", "right")}
    layout = P.plan(body, checker, cfg)
    if layout is None:
        raise SystemExit("No clear way to bring the arms over the tray from here (see press.py).")
    palm = g.Body(directory, "palm", along=args.palm_along)
    transit = layout["transit"]
    base = transit[-1]
    along = {side: (abs(args.along) if side == "left" else -abs(args.along)) for side in sides}
    edge = args.edge_inward is not None
    if edge and args.edge_top is None:
        raise SystemExit("--edge-inward needs --edge-top")
    if edge:                                                  # come down in front of the edge, then move into it
        args.inward = max(0.02, args.edge_inward - args.approach)
        args.floor = args.edge_top + args.palm_gap
    hover = base.copy()
    for side in sides:
        q, error, _ = palm.solve(side, P.tray_point(cfg, along[side], args.inward, args.hover), hover,
                                 fingers_up=np.radians(args.fingers_up), bank=np.radians(8), heading=np.array([1.0, 0.0]),
                                 posture=base)
        if error > P.REACHED:
            raise SystemExit(f"The {side} hand cannot reach the hover point at {along[side]:+.2f} m along, {args.inward:.2f} m in, "
                             f"{args.hover:.2f} m above the rim (error {100 * error:.1f} cm). Try a smaller --inward or --along.")
        hover = P.with_arm(hover, q, side)
    to_hover = checker.route(base, hover, slab=False)
    if to_hover is None:
        raise SystemExit("No clear way from the transit pose to the hover pose.")
    downs = {}
    for side in sides:
        start = palm.contact(side, hover)[0]
        drop = P.tray_point(cfg, along[side], args.inward, args.floor)[2] - start[2]
        downs[side] = line_knots(palm, checker, side, hover, start, np.array([0.0, 0.0, drop]), cfg, args, step=0.02)
        if not downs[side]:
            raise SystemExit(f"The {side} hand cannot go down from the hover pose.")
        print(f"{side} hand: hover {100 * args.hover:.0f} cm above the rim, {100 * args.inward:.0f} cm in, can go down to "
              f"{100 * (palm.contact(side, downs[side][-1])[0][2] - cfg.rim_height - cfg.height_offset):+.0f} cm")

    robot = g.RealRobot(cfg.robot, cfg.domain) if on_robot else scene
    hands = RealHands() if on_robot else SimHands(scene)
    player = g.Player(robot, body, speed=cfg.speed)
    log = HandLog()
    soft = np.ones(17)
    for side in sides:
        soft[g.SIDES[side]] = cfg.press_gain

    def pause(message):
        if on_robot:
            input(f"{message} Enter to go on, Ctrl-C to go back and stop. ")

    result, problem = {"sides": list(sides), "distance_cm": 100 * args.distance}, None
    try:
        pause("About to take over the arms. They swing back, then out sideways: 0.75 m free on both sides, 0.5 m behind?")
        player.engage()
        for side in sides:
            hands.set(side, OPEN)
        player.move(transit, label="transit")
        player.move(to_hover, label="hover")
        log.add(player.clock, "hover", hands)
        pause("Hand(s) over the tray, palm down, fingers open. " + ("Slab in place for the edge grasp? Step back." if edge else
              "Place the slab under the hand(s) now, then step back."))
        if args.steer:
            steer(player, palm, checker, hands, log, sides[0], cfg, args, soft, robot, result)
        for side in (sides if edge else ()):
            touch = P.Touch(palm, cfg, side, 10.0)               # only a guard: nothing should be met on the way down
            knots = [P.with_arm(player.target, k, side) for k in downs[side]]
            if player.move(knots, label=f"down {side}", speed=cfg.press_speed, gain=soft, guard=touch, settle=0.3) == "guard":
                raise g.Abort(f"the {side} hand met something on the way down in front of the edge ({touch.peak:.0f} N)")
            steered = False
            while on_robot:                                # the operator sets the height before the hand moves in
                typed = input(f"{side} hand is down in front of the edge. Height right (palm level with the edge's top, "
                              "thumb low enough to go under it)? Enter to move in, a number (cm, e.g. -2 lower, +1 higher) "
                              "to change the height first, Ctrl-C to go back and stop. ")
                if not typed.strip():
                    break
                try:
                    dz = float(typed.replace(",", ".")) / 100
                except ValueError:
                    print("Enter, or a number of cm like -2 or +1")
                    continue
                pose = player.target.copy()
                knots = line_knots(palm, checker, side, pose, palm.contact(side, pose)[0], np.array([0.0, 0.0, dz]), cfg, args,
                                   step=0.005, trays=False)
                if knots:
                    player.move(knots, label="height", speed=cfg.press_speed, gain=soft)
                    steered = True
                result.setdefault("height_nudges_cm", []).append(round(100 * dz, 1))
            yaw0 = np.radians(cfg.yaw_deg)
            inward_dir = np.array([np.cos(yaw0), np.sin(yaw0), 0.0])
            start = palm.contact(side, player.target)[0]
            forward = line_knots(palm, checker, side, player.target, start, inward_dir * (args.approach + args.insert), cfg, args,
                                 trays=not steered)
            if not forward:
                raise g.Abort(f"the {side} hand cannot move forward into the edge from here")
            zero_f = []

            def pushing_in(q, q_des, kp, side=side):
                f = -palm.push_force(side, q, (kp * (q_des - q))[g.SIDES[side]], inward_dir)
                if len(zero_f) < 10:
                    zero_f.append(f)
                    return 0.0, False
                return f - float(np.median(zero_f)), f - float(np.median(zero_f)) > args.in_limit
            moved_in = player.move(forward, label=f"in {side}", speed=cfg.press_speed, gain=soft, guard=pushing_in, settle=0.3)
            result[f"{side}_moved_in_cm"] = round(100 * float((palm.contact(side, robot.state()[0])[0] - start) @ inward_dir), 1)
            result[f"{side}_stopped_moving_in"] = moved_in == "guard"
        again = False                                      # 'a' after a pull: keep the hand closed and pull again
        while True:                                        # pulls: grip, pull; on 'a' pull again without letting go
            while not again:                                   # nudge, grip; on 'r' reopen and nudge again
                while edge and on_robot:                               # nudge in/out until the operator is happy
                    typed = input("Edge grasp: is the slab's edge in the palm, on the thumb? Enter to close the fingers, a number "
                                  "(cm, e.g. +2 or -1) to move the hand(s) that much further in first, h-3 / h+1 to lower / raise, Ctrl-C to go back and stop. ")
                    if not typed.strip():
                        break
                    vertical = typed.strip().lower().startswith("h")         # h-3: lower 3 cm, h+1: raise 1 cm
                    try:
                        nudge = float(typed.strip().lstrip("hH").replace(",", ".")) / 100
                    except ValueError:
                        print("Enter, a number of cm like +2 or -1 (in/out), or h-3 / h+1 (lower/raise)")
                        continue
                    yaw0 = np.radians(cfg.yaw_deg)
                    inward_dir = np.array([np.cos(yaw0), np.sin(yaw0), 0.0])
                    pose = player.target.copy()
                    for side in sides:
                        step_vec = np.array([0.0, 0.0, nudge]) if vertical else inward_dir * nudge
                        if vertical:
                            result.setdefault("height_nudges_cm", []).append(round(100 * nudge, 1))
                        knots = line_knots(palm, checker, side, pose, palm.contact(side, pose)[0], step_vec, cfg, args, step=0.005,
                                           trays=not result.get("height_nudges_cm"))
                        if knots:
                            pose = knots[-1]
                    player.move([pose], label="nudge", speed=cfg.press_speed, gain=soft)
                    result.setdefault("nudges_cm", []).append(round(100 * nudge, 1))
                for side in (() if edge else sides):
                    touch = P.Touch(palm, cfg, side, args.press)
                    # the knots were planned from the hover pose: take only this arm from them, so that a hand that is
                    # already down on the slab stays there while the other one comes down
                    knots = [P.with_arm(player.target, k, side) for k in downs[side]]
                    outcome = player.move(knots, label=f"down {side}", speed=cfg.press_speed, gain=soft, guard=touch, settle=0.3)
                    if outcome != "guard" and touch.contact is None:
                        if not on_robot:
                            raise g.Abort(f"the {side} hand went all the way down without touching anything (no reading above "
                                          f"{cfg.contact_force:.0f} N)")
                        # The force estimate of a palm-down arm is close to its noise at these forces (no free-air reference
                        # for this pose): let the operator, who can see the hand, decide.
                        pause(f"The {side} hand reached the end of its travel without a clear contact reading ({touch.peak:.1f} N). "
                              f"Is it resting ON the slab? If yes: Enter to grip anyway.")
                    if outcome != "guard":                             # met the slab, but the soft arm ran out of travel first
                        print(f"{side} hand: on the slab at the end of its travel ({touch.peak:.1f} N, less than --press {args.press:.0f} N)")
                    result[f"{side}_contact_cm"] = None if touch.contact is None else round(100 * touch.contact, 1)
                    result[f"{side}_press_n"] = round(touch.peak, 1)
                ramp(player, hands, log, sides, OPEN, goal, args.grip_time, "grip", gain=soft)
                q, _ = hands.read()
                result["fingers_after_grip"] = {side: [round(float(v), 2) for v in q[OFFSET[side]:OFFSET[side] + 6]] for side in sides}
                player.hold(0.5, label="grip hold", gain=soft)
                msg = f"Gripped. Next: move {100 * abs(args.distance):.0f} cm {'towards the robot' if args.distance < 0 else 'away from the robot'}."
                if not (edge and on_robot):
                    pause(msg)
                    break
                typed = input(msg + " Enter to go on, 'r' to open the fingers and nudge again, Ctrl-C to go back and stop. ")
                if typed.strip().lower() != "r":
                    break
                ramp(player, hands, log, sides, goal, OPEN, 1.0, "reopen", gain=soft)
                result.setdefault("regrips", 0)
                result["regrips"] += 1

            yaw = np.radians(cfg.yaw_deg)
            direction = np.array([np.cos(yaw), np.sin(yaw), 0.0]) * np.sign(args.distance)   # robot frame
            moves, pose = [], player.target.copy()
            for side in sides:                                     # both arms move together: plan them on one pose list
                start = palm.contact(side, pose)[0]
                knots = line_knots(palm, checker, side, pose, start, direction * abs(args.distance) + np.array([0, 0, 0.0 if again else args.pull_lift]), cfg, args,
                                   fingers_up=args.pull_fingers_up, trays=not result.get("height_nudges_cm"))
                moves.append(knots)
            count = min(len(k) for k in moves)
            if count == 0:
                raise g.Abort("the arm(s) cannot move the hand that way from here")
            path = []
            for i in range(count):
                pose_i = player.target.copy()
                for side, knots in zip(sides, moves):
                    pose_i = P.with_arm(pose_i, knots[i], side)
                path.append(pose_i)
            zero, peak, trace = [], [0.0], []

            def holding_back(q, q_des, kp):
                force = sum(-palm.push_force(s, q, (kp * (q_des - q))[g.SIDES[s]], direction) for s in sides)
                if len(zero) < 10:
                    zero.append(force)
                    return 0.0, False
                net = force - float(np.median(zero))
                trace.append(net)
                peak[0] = max(peak[0], net)
                return net, net > args.pull_limit * len(sides)

            before = {side: palm.contact(side, robot.state()[0])[0] for side in sides}
            # the arm's normal stiffness: at the soft press gain (~4.5 N per cm of lag) the hand stays behind its target
            # until the lag builds the 15-20 N it takes to drag a slab, which can be all of a short pull
            outcome = player.move(path, label="pull" if args.distance < 0 else "push", speed=cfg.press_speed, gain=None,
                                  guard=holding_back, settle=0.3)
            after = {side: palm.contact(side, robot.state()[0])[0] for side in sides}
            depth = np.array([np.cos(yaw), np.sin(yaw)])           # + away from the robot
            result["hand_moved_cm"] = {side: round(100 * float((after[side] - before[side])[:2] @ depth), 1) for side in sides}
            steps_total = max(1, int(np.ceil(np.linalg.norm([args.distance, args.pull_lift]) / 0.01)))
            result["planned_cm"] = round(100 * count * abs(args.distance) / steps_total, 1)
            result["stopped_by_force"] = outcome == "guard"
            result["peak_holding_back_n"] = round(peak[0], 1)
            log.add(player.clock, "moved", hands)
            if on_robot:
                typed = input("How far did the SLAB move, in cm (as measured, + away from the robot)? Enter to skip. ")
                try:
                    result["slab_moved_cm"] = float(typed.replace(",", "."))
                except ValueError:
                    pass
            result.setdefault("pulls", []).append({k: result.get(k) for k in ("hand_moved_cm", "slab_moved_cm", "planned_cm",
                                                                         "peak_holding_back_n")})
            if not (edge and on_robot):
                break
            typed = input("Pull again? 'a' = keep the hand closed and pull again (no further lift); "
                          "Enter = open the fingers and lift. ")
            if typed.strip().lower() != "a":
                break
            again = True
            result.pop("slab_moved_cm", None)
        pause("Next: the fingers open and the hand(s) lift.")
        ramp(player, hands, log, sides, goal, OPEN, 1.0, "open", gain=soft)
        lifted = player.target.copy()
        for side in sides:
            up = line_knots(palm, checker, side, lifted, palm.contact(side, lifted)[0], np.array([0, 0, 0.08]), cfg, args, step=0.02,
                            fingers_up=args.pull_fingers_up)
            if up:
                lifted = up[-1]
        player.move([lifted], label="lift", gain=soft)
        back = checker.route(lifted, hover, slab=False)
        if back is not None:
            player.move(back, label="back to hover")
    except SteerDone:
        print("Steered press done: opening the fingers, then going back the way the arm came.")
    except (g.Abort, KeyboardInterrupt) as stop:
        problem = str(stop) or "stopped from the keyboard"
        print(f"\nSTOPPED: {problem}\nOpening the fingers, then going back the way the arms came.")
    finally:
        try:
            for side in sides:
                hands.set(side, OPEN)
            if player.target is not None:
                player.hold(0.8, label="open")
        except BaseException:
            pass
        player.release()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_path = g.REPO / "runs" / f"{stamp}-grip-{'robot' if on_robot else 'sim'}"
        player.save(base_path.with_suffix(".npz"))
        log.save(base_path.parent / (base_path.name + "-hands.npz"))
    summary = {"grip": {k: v for k, v in vars(args).items()}, "settings": {k: str(v) for k, v in vars(cfg).items()},
               "result": result, "stopped": problem}
    base_path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(result, indent=1))
    print(f"Run saved: {base_path.with_suffix('.npz').relative_to(g.REPO)}")
    if not on_robot:
        print("Simulation: touched the slab with " + (", ".join(sorted(scene.touched)) or "nothing") + ".")
        if scene.unwanted:
            print("Contacts that should not happen:")
            for pair, label in scene.unwanted.items():
                print(f"  {pair[0]}  with  {pair[1]}  (first during '{label}')")
            problem = problem or "unwanted contacts in simulation"
        else:
            print("No contact other than hands on the slab.")
        scene.close()
    return 1 if problem else 0


if __name__ == "__main__":
    sys.exit(main())
