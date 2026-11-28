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
END_FIXTURE = "caught-end"
TAP_FIXTURE = "caught-both-ends"
TAP_MOTION = "end-palm-tap"
END_PATS = ("push-only", "push-or-pat", "push-and-tuck", "push-and-press")
END_MOTIONS = (*END_PATS, *END_GLIDES)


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


def trial(seed, kind, motion, decisions, stance=None, standing=True, wide=False,
          matched_idle=False, front_distance=.60625, end_distance=.98, front_offset=0.,
          centered_release=.025, end_lateral_offset=0., heading_offset_deg=0.):
    at_end = kind in (END_FIXTURE, TAP_FIXTURE) or motion in (*END_MOTIONS, TAP_MOTION)
    stance = stance or ("left-end" if at_end else "front")
    gentle = stance != "front" and motion not in (*END_GLIDES, "palm-slide", TAP_MOTION)
    gym = FrontGym(1.4, camera_background=True, gentle=gentle, stance=stance, end_distance=end_distance,
                   standing=standing, front_distance=front_distance, front_offset=front_offset,
                   damp_slab=kind != TAP_FIXTURE, end_lateral_offset=end_lateral_offset,
                   heading_offset_deg=heading_offset_deg)
    set_rim_test_solver(gym.model)
    row = dict(seed=seed, family=kind, stance=stance, base="standing" if standing else "fixed", motion=motion, start_range="wide" if wide else "standard", completed=False)
    row["heading_offset_deg"] = heading_offset_deg
    if stance == "front":
        row["front_distance_m"] = front_distance
        row["front_offset_m"] = front_offset
    else:
        row["end_distance_m"] = end_distance
        row["end_lateral_offset_m"] = end_lateral_offset
    if kind == TAP_FIXTURE:
        row["centered_release_height_m"] = centered_release
    try:
        gym.reset_case(np.random.default_rng(seed), kind, wide=wide, centered_release=centered_release)
        row["start"] = gym.score()
        start_time = gym.data.time
        with mujoco.Renderer(gym.model, height=360, width=540) as renderer:
            if motion in (*FRONT_MOTIONS, *END_GLIDES, TAP_MOTION):
                row["actions"] = []
                if motion in (*PALM_MOTIONS, TAP_MOTION):
                    drag = motion != "palm-sweep"
                    encoder_slide = motion in ("palm-slide", "palm-tuck", TAP_MOTION)
                    with preshaped_hands(gym, flat=encoder_slide) if drag else nullcontext():
                        palm_sweep(gym, renderer, decisions, row["actions"], follow_surface=drag,
                                   plan_clearance=encoder_slide or motion=="palm-first",
                                   encoder_slide=encoder_slide, finish_tuck=motion=="palm-tuck",
                                   finish_end_tap=motion==TAP_MOTION)
                else:
                    front_edge_push(gym, renderer, decisions, row["actions"],
                                    incremental_approach=motion in ("front-edge-glide", "front-face-glide", *END_GLIDES),
                                    steer_laterally=motion=="end-edge-steer", plan_face=motion=="front-face-glide")
            elif motion in END_PATS:
                row["actions"] = []
                tuck = motion == "push-and-tuck"
                press = motion == "push-and-press"

                def observe_release(action):
                    action["release_tick"] = round((gym.data.time-start_time)/gym.model.opt.timestep)
                    action["released"] = gym.score()
                    action["hands_clear_at_release"] = not any(gym.touching())

                push_or_pat(gym, renderer, decisions, allow_pat=motion!="push-only",
                            tuck=tuck, press=press, trace=row["actions"],
                            observe_release=observe_release if press else None)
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
                gym.reset_case(np.random.default_rng(seed), kind, wide=wide, centered_release=centered_release)
                if gym.score() != row["start"]:
                    raise RuntimeError("Passive comparison did not reproduce the initial pose")
                idle_ticks = 0
                for action in row.get("actions", []):
                    if "release_tick" in action:
                        gym.advance(action["release_tick"]-idle_ticks)
                        idle_ticks = action["release_tick"]
                        action["released_idle"] = gym.score()
                gym.advance(ticks-idle_ticks)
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
    parser.add_argument("--motions", choices=(*MOTIONS, *FRONT_MOTIONS, *END_MOTIONS, TAP_MOTION), nargs="+", default=MOTIONS)
    parser.add_argument("--families", choices=(*KINDS, END_FIXTURE, "caught-near", TAP_FIXTURE), nargs="+", default=KINDS)
    parser.add_argument("--stance", choices=("front", "left-end", "right-end"))
    parser.add_argument("--matched-idle", action="store_true", help="Replay each start with hands parked for the same number of accepted physics ticks")
    parser.add_argument("--wide-starts", action="store_true", help="Use the RL any-stance training ranges with the selected G1 stance")
    parser.add_argument("--fixed-base", action="store_true", help="Run the isolated hand-contact benchmark")
    parser.add_argument("--front-distance", type=float, default=.60625, help="Initial pelvis distance from target tray centre in metres")
    parser.add_argument("--end-distance", type=float, default=.98, help="Initial pelvis distance from tray centre at a short end in metres")
    parser.add_argument("--front-offset", type=float, default=0.,
                        help="Standing position along the long edge relative to tray centre in metres")
    parser.add_argument("--centered-release-height", type=float, default=.025,
                        help="Release height above the rim for the caught-both-ends fixture, in metres")
    parser.add_argument("--end-lateral-offset", type=float, default=0.,
                        help="Initial pelvis offset across the tray at a short end, in metres")
    parser.add_argument("--heading-offset-deg", type=float, default=0.,
                        help="Initial counterclockwise rotation from the selected stance heading")
    args = parser.parse_args()
    if not np.isfinite([args.end_lateral_offset, args.heading_offset_deg]).all():
        parser.error("End lateral offset and heading offset must be finite")
    if not np.isfinite(args.centered_release_height) or args.centered_release_height <= 0:
        parser.error("Centered release height must be positive and finite")
    if not np.isfinite(args.front_offset):
        parser.error("Front offset must be finite")
    if not np.isfinite(args.end_distance) or args.end_distance <= 0:
        parser.error("End distance must be positive and finite")
    if not np.isfinite(args.front_distance) or args.front_distance <= 0:
        parser.error("Front distance must be positive and finite")
    end_motion = any(m in END_MOTIONS for m in args.motions)
    end_fixture = END_FIXTURE in args.families
    default_end_stance = end_motion or TAP_MOTION in args.motions
    explicit_end_stance = args.stance in ("left-end", "right-end")
    mixed_end_stance = args.stance is None and default_end_stance
    if (set(FRONT_MOTIONS)-{"palm-slide"}).intersection(args.motions) and (
            mixed_end_stance or end_fixture or explicit_end_stance):
        parser.error("Run long-side palm skills from the front stance")
    if args.stance == "front" and (end_motion or end_fixture):
        parser.error("Short-end skills and fixtures require an end stance")
    if "caught-near" in args.families and (explicit_end_stance or mixed_end_stance):
        parser.error("The caught near-edge fixture requires the front stance")
    if args.seed < 0 or min(args.seeds, args.decisions) < 1:
        parser.error("Require a nonnegative seed and positive trial counts")
    for seed in range(args.seed, args.seed+args.seeds):
        for family in args.families:
            for motion in args.motions:
                stance = args.stance or ("left-end" if family in (END_FIXTURE, TAP_FIXTURE) or default_end_stance else "front")
                result = trial(seed, family, motion, args.decisions, stance,
                               standing=not args.fixed_base, wide=args.wide_starts,
                               matched_idle=args.matched_idle, front_distance=args.front_distance,
                               end_distance=args.end_distance, front_offset=args.front_offset,
                               centered_release=args.centered_release_height,
                               end_lateral_offset=args.end_lateral_offset,
                               heading_offset_deg=args.heading_offset_deg)
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
