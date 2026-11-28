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


SKILLS = {"rising-drag": rising_drag, "repeated-drag": repeated_drag, "measured-retry": measured_retry}
