"""Reusable camera-guided skills for the fixed-stance G1 alignment harness."""

import numpy as np



def measured_retry(gym, renderer, budget):
    """Reobserve after each drag and change contact locations when progress stalls."""
    history = []
    observation = gym.survey(renderer)
    attempts = ((.17, -.215), (.25, -.16), (.13, -.195))
    contact = 0
    for step in range(budget):
        center, yaw = observation[:2]
        along, across = center - gym.target
        if abs(along) < .015 and -.035 < across < 0 and abs(np.degrees(yaw)) < 2.5:
            gym.advance((budget-step)*900)
            break
        command = gym.drag(renderer, observation=observation, contact=attempts[contact])
        observation = gym.survey(renderer)
        next_center, next_yaw = observation[:2]
        target = gym.target + [0, -.012]
        # Convert angular error to approximate displacement at the slab end.
        before = np.linalg.norm(center-target) + .605*abs(yaw)
        after = np.linalg.norm(next_center-target) + .605*abs(next_yaw)
        command.update(after_offset_mm=((next_center-gym.target)*1000).round(1).tolist(),
                       after_yaw_deg=round(np.degrees(next_yaw),1), contact_index=contact)
        history.append(command)
        if before-after < .008:
            contact = (contact+1) % len(attempts)
    return history


def repeated_drag(gym, renderer, budget):
    return [gym.drag(renderer) for _ in range(budget)]


def rising_drag(gym, renderer, budget):
    """Move the open palms upward 35 mm during the lateral stroke."""
    history = []
    for step in range(budget):
        observation = gym.survey(renderer)
        offset = observation[0] - gym.target
        if abs(offset[0]) < .015 and -.035 < offset[1] < 0 and abs(observation[1]) < .04:
            gym.advance((budget-step)*900)
            break
        history.append(gym.drag(renderer, observation=observation, contact=(.19, -.19),
                                lift=.035, indentation=.04))
    return history


def offset_correction(gym, renderer, budget):
    """Alternate end loading for large along errors, or translate with both hands."""
    history = []
    alternating = False
    for step in range(budget):
        observation = gym.survey(renderer)
        along, across = observation[0] - gym.target
        yaw = observation[1]
        if step == 0:
            alternating = abs(along) > .06 and abs(along) > abs(across)
        if abs(along) < .013 and -.028 < across < -.005 and abs(np.degrees(yaw)) < 2:
            gym.advance((budget-step)*900)
            break
        side = step % 2 if alternating else None
        span = .28 if alternating else .19
        history.append(gym.drag(renderer, observation=observation, contact=(span, -.19),
                                indentation=.04, lift=.035, travel_gain=1.8, active_side=side))
    return history


def press_high_patches(gym, renderer, count, *, roll=-12.):
    """Press the highest visible patch in reach on each half of the near edge."""
    history = []
    rotations = gym.orientation.copy()
    for side, sign in enumerate((1, -1)):
        angle = np.radians(sign * roll)
        c, s = np.cos(angle), np.sin(angle)
        rotations[side] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ rotations[side]
    for _ in range(count):
        _, _, points, heights = gym.survey(renderer)
        goals = []
        for sign in (-1, 1):
            candidates = []
            for span in (.12, .22, .32):
                for across in (-.09, -.16, -.21):
                    xy = gym.target + [sign * span, across]
                    nearby = np.linalg.norm(points - xy, axis=1) < .035
                    if nearby.sum() >= 6:
                        candidates.append(np.r_[xy, np.median(heights[nearby])])
            goals.append(max(candidates, key=lambda p: p[2], default=None))
        gym.peak_hand = np.zeros(2)
        gym.peak_tray = 0.
        for dz in (.085, -.035, -.035, .085):
            gym.move([p + [0, 0, dz] if p is not None else None for p in goals], orientation=rotations)
        gym.move([None, None])
        history.append(dict(roll_deg=roll, hand_targets_m=[p.tolist() if p is not None else None for p in goals],
                            peak_hand_N=gym.peak_hand.round(1).tolist(),
                            peak_tray_N=round(gym.peak_tray, 1)))
    return history


def end_push(gym, renderer, budget, *, error_limit=None):
    """Bring both hands against the exposed short face from a fixed end stance."""
    sign = -1 if gym.stance == "left-end" else 1
    max_travel = .055 if gym.gentle else .14
    contact_height = .09 if gym.gentle else .062
    contacts = np.array([[sign*.596, -sign*.095], [sign*.596, sign*.095]])
    history = []
    for _ in range(budget):
        center, yaw, _, _ = gym.survey(renderer)
        c, s = np.cos(yaw), np.sin(yaw)
        start = center + contacts @ np.array([[c, s], [-s, c]])
        travel = np.clip(1.6*(gym.target + contacts + [0, -.012] - start), -max_travel, max_travel)
        gym.peak_hand = np.zeros(2)
        gym.peak_tray = 0.
        elapsed = 0
        interrupted = False
        for fraction, height in ((0., .18), (0., contact_height), (1., contact_height), (1., .17)):
            guarded = error_limit if height == contact_height else None
            ticks = gym.move([np.r_[p, gym.rim+height] for p in start + fraction*travel], error_limit=guarded)
            elapsed += ticks
            if guarded is not None and ticks < gym.waypoint_ticks:
                interrupted = True
                break
        elapsed += gym.move([None, None])
        if interrupted:
            gym.advance(5*gym.waypoint_ticks-elapsed)
        history.append(dict(interrupted=interrupted, camera_offset_mm=((center-gym.target)*1000).round(1).tolist(),
                            camera_yaw_deg=round(np.degrees(yaw), 1),
                            peak_hand_N=gym.peak_hand.round(1).tolist(),
                            peak_tray_N=round(gym.peak_tray, 1)))
    return history


def guarded_end_push(gym, renderer, budget):
    """Unload both arms on sustained tracking error during descent or translation."""
    return end_push(gym, renderer, budget, error_limit=.14)


SKILLS = {
    "guarded-end-push": guarded_end_push,
    "end-push": end_push,
    "offset-correction": offset_correction,
    "rising-drag": rising_drag,
    "repeated-drag": repeated_drag,
    "measured-retry": measured_retry,
}
