"""Paired randomized G1 trials. Each strategy sees the same settled starts."""
import argparse
import json
from contextlib import nullcontext

import mujoco
import numpy as np

from .edge_pat import push_or_pat
from .front_alignment import FrontGym, KINDS
from .joint_guard import JointStop
from .front_edge_push import front_edge_push, preshaped_hands
from .palm_sweep import palm_sweep
from .panel_scene import set_rim_test_solver

MOTIONS = ("park", "press", "sweep", "pivot")
PALM_MOTIONS = ("palm-sweep", "surface-drag", "palm-first", "palm-slide", "palm-tuck")
FRONT_MOTIONS = (*PALM_MOTIONS, "front-edge-push", "front-edge-glide", "front-face-glide")
END_GLIDES = ("end-edge-glide", "end-edge-steer")
END_FIXTURES = ("caught-end", "caught-both-ends")
END_MOTIONS = ("push-only", "push-or-pat", "push-and-tuck", "end-palm-tap", *END_GLIDES)


def attempt(gym, renderer, motion, decisions):
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    for _ in range(decisions):
        if motion == "park":
            gym.advance(500)
            continue
        center, yaw, points, heights = gym.survey(renderer)
        c, s = np.cos(yaw), np.sin(yaw)
        if motion == "pivot":
            # The high-leverage hand works farther out along the yawed edge.
            local = np.array([[-.30, -.18], [.16, -.12]])
            if yaw < 0:
                local = local[::-1].copy()
                local[:,0] *= -1
        elif motion == "sweep":
            local = np.array([[-.19, -.21], [.19, -.21]])
        else:
            local = np.array([[-.21, -.17], [.21, -.17]])
        xy = center + local @ np.array([[c, s], [-s, c]])
        goals = []
        for side, point in enumerate(xy):
            near = np.linalg.norm(points-point, axis=1) < .05
            if near.sum() < 8:
                goals.append(None)
                continue
            surface = np.median(heights[near])
            palm = gym.data.site_xpos[gym.palms[side]]
            close = np.linalg.norm(palm[:2]-point) < .07
            goal = np.r_[point, surface + (-.008 if close else .09)]
            if close and palm[2] < surface+.035 and motion != "press":
                correction = gym.target + local[side] - point
                if motion == "sweep" or side == int(yaw < 0):
                    goal[:2] += np.clip(correction, -.04, .04)
            goals.append(goal)
        gym.move(goals, ticks=500, increment=.18)


def trial(seed, kind, motion, decisions, stance=None, standing=True, wide=False, matched_idle=False, front_distance=.60625, end_distance=.98):
    stance = stance or ("left-end" if kind in END_FIXTURES or motion in END_MOTIONS else "front")
    gym = FrontGym(1.4, camera_background=True, gentle=stance!="front" and motion not in (*END_GLIDES, "palm-slide", "end-palm-tap"), stance=stance, end_distance=end_distance, standing=standing, front_distance=front_distance)
    set_rim_test_solver(gym.model)
    row = dict(seed=seed, family=kind, stance=stance, base="standing" if standing else "fixed", motion=motion, start_range="wide" if wide else "standard", completed=False)
    if stance == "front":
        row["front_distance_m"] = front_distance
    else:
        row["end_distance_m"] = end_distance
    try:
        gym.reset_case(np.random.default_rng(seed), kind, wide=wide)
        row["start"] = gym.score()
        start_time = gym.data.time
        with mujoco.Renderer(gym.model, height=360, width=540) as renderer:
            if motion in (*FRONT_MOTIONS, *END_GLIDES, "end-palm-tap"):
                row["actions"] = []
                if motion in (*PALM_MOTIONS, "end-palm-tap"):
                    drag = motion != "palm-sweep"
                    encoder_slide = motion in ("palm-slide", "palm-tuck", "end-palm-tap")
                    with preshaped_hands(gym, flat=encoder_slide) if drag else nullcontext():
                        palm_sweep(gym, renderer, decisions, row["actions"], follow_surface=drag,
                                   plan_clearance=encoder_slide or motion=="palm-first",
                                   encoder_slide=encoder_slide, finish_tuck=motion=="palm-tuck",
                                   finish_end_tap=motion=="end-palm-tap")
                else:
                    front_edge_push(gym, renderer, decisions, row["actions"],
                                    incremental_approach=motion in ("front-edge-glide", "front-face-glide", *END_GLIDES),
                                    steer_laterally=motion=="end-edge-steer", plan_face=motion=="front-face-glide")
            elif motion in ("push-only", "push-or-pat", "push-and-tuck"):
                row["actions"] = []
                tuck = motion == "push-and-tuck"
                push_or_pat(gym, renderer, decisions, allow_pat=motion!="push-only",
                            tuck=tuck, trace=row["actions"])
            else:
                attempt(gym, renderer, motion, decisions)
        # Return gradually to the parked posture, then observe five seconds hands off.
        def arms_parked():
            arms = np.concatenate(gym.arm)
            return np.allclose(gym.data.ctrl[arms], gym.park[arms], atol=1e-7)

        for _ in range(40):
            if arms_parked():
                break
            gym.move([None, None], ticks=500, increment=.18)
        gym.advance(2500)
        parked = arms_parked()
        clear = not any(gym.touching())
        row.update(completed=bool(parked and clear), parked=bool(parked),
                   hands_clear=clear, final=gym.score())
    except JointStop as exc:
        row["stop"] = str(exc)
    row["first_hand_contact"] = gym.joint_guard.first_hand_contact.copy()
    row["accepted_palm_Ns"] = gym.joint_guard.contact_impulse[1].round(3).tolist()
    row["accepted_thumb_Ns"] = gym.joint_guard.contact_impulse[2].round(3).tolist()
    final = row.get("final", {})
    row["in_cavity"] = bool(row["completed"] and final.get("outcome") in ("seated","near edge up"))
    row["seated_after_release"] = bool(row["completed"] and final.get("strict_seat"))
    ready = any(action.get("result") == "ready to press" for action in row.get("actions", []))
    row["ready_on_rails"] = bool(row["completed"] and ready and final.get("aligned") and final.get("outcome") == "on top")
    if standing:
        row["balance"] = gym.joint_guard.standing.report()
    if "start" in row:
        ticks = round((gym.data.time - start_time)/gym.model.opt.timestep)
        row["elapsed_ticks"] = ticks
        if matched_idle:
            try:
                gym.reset_case(np.random.default_rng(seed), kind, wide=wide)
                if gym.score() != row["start"]:
                    raise RuntimeError("Passive comparison did not reproduce the initial pose")
                gym.advance(ticks)
                row["matched_idle"] = gym.score()
                row["seat_gained_vs_idle"] = bool(row["seated_after_release"] and not row["matched_idle"]["strict_seat"])
            except JointStop as exc:
                row["matched_idle_stop"] = str(exc)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--decisions", type=int, default=12)
    parser.add_argument("--motions", choices=(*MOTIONS, *FRONT_MOTIONS, *END_MOTIONS), nargs="+", default=MOTIONS)
    parser.add_argument("--families", choices=(*KINDS, *END_FIXTURES, "caught-near"), nargs="+", default=KINDS)
    parser.add_argument("--stance", choices=("front", "left-end", "right-end"))
    parser.add_argument("--matched-idle", action="store_true", help="Replay each start with hands parked for the same number of accepted physics ticks")
    parser.add_argument("--wide-starts", action="store_true", help="Use the RL any-stance training ranges with the selected G1 stance")
    parser.add_argument("--fixed-base", action="store_true", help="Run the isolated hand-contact benchmark")
    parser.add_argument("--front-distance", type=float, default=.60625, help="Initial pelvis distance from target tray centre in metres")
    parser.add_argument("--end-distance", type=float, default=.98, help="Initial pelvis distance from tray centre at a short end in metres")
    args = parser.parse_args()
    if not np.isfinite(args.end_distance) or args.end_distance <= 0:
        parser.error("End distance must be positive and finite")
    if not np.isfinite(args.front_distance) or args.front_distance <= 0:
        parser.error("Front distance must be positive and finite")
    end_motion = any(m in END_MOTIONS for m in args.motions)
    end_fixture = any(family in END_FIXTURES for family in args.families)
    if (set(FRONT_MOTIONS)-{"palm-slide"}).intersection(args.motions) and (
            end_motion or end_fixture or args.stance in ("left-end","right-end")):
        parser.error("Run long-side palm skills from the front stance")
    if args.stance == "front" and (end_motion or end_fixture):
        parser.error("Short-end skills and fixtures require an end stance")
    if "caught-near" in args.families and (args.stance in ("left-end", "right-end") or end_motion):
        parser.error("The caught near-edge fixture requires the front stance")
    if args.seed < 0 or min(args.seeds, args.decisions) < 1:
        parser.error("Require a nonnegative seed and positive trial counts")
    for seed in range(args.seed, args.seed+args.seeds):
        for family in args.families:
            for motion in args.motions:
                stance = args.stance or ("left-end" if family in END_FIXTURES or end_motion else "front")
                print(json.dumps(trial(seed, family, motion, args.decisions, stance, standing=not args.fixed_base, wide=args.wide_starts, matched_idle=args.matched_idle, front_distance=args.front_distance, end_distance=args.end_distance)), flush=True)


if __name__ == "__main__":
    main()
