"""Push the exposed long face using the measured depth edge at each hand."""
from contextlib import contextmanager

import mujoco
import numpy as np


def front_edge_push(gym, renderer, budget, trace, *, incremental_approach=False):
    with preshaped_hands(gym):
        _push(gym, renderer, budget, trace, incremental_approach)


@contextmanager
def preshaped_hands(gym):
    """Keep fingers curled during the maneuver, reopening after safe return."""
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    open_posture = gym.park.copy()
    preshape = open_posture.copy()
    for motor in gym.fingers:
        name = gym.model.actuator(motor).name
        if "thumb" in name:
            preshape[motor] = .65 if "yaw" in name else .15
        else:
            preshape[motor] = .55
    # Give the coupled finger joints time to follow the motor references.
    for _ in range(6):
        gym.move_joints(preshape, 400, increment=.15)
    gym.park = preshape
    try:
        yield
    finally:
        gym.park = open_posture
    for _ in range(6):
        gym.move_joints(open_posture, 400, increment=.15)


def _plan_wrist(gym, hand, targets):
    """Check the complete measured stroke in the robot kinematic model."""
    sign = (1, -1)[hand]
    best = None
    for pitch, roll, yaw in ((-1., -1., -1.5), (-.7, -.6, -1.2),
                             (-.5, -.35, -.85), (-.4, -.35, -.45)):
        rotation = gym.orientation[hand].copy()
        for axis, angle in ((1, sign*roll), (0, pitch), (2, sign*yaw)):
            matrix = np.eye(3)
            plane = [(axis+1)%3, (axis+2)%3]
            c, s = np.cos(angle), np.sin(angle)
            matrix[np.ix_(plane, plane)] = [[c,-s],[s,c]]
            rotation = matrix @ rotation
        gym.ik.qpos[:] = gym.data.qpos
        errors = []
        for target in targets:
            gym.solve_palm(hand, target, rotation)
            mujoco.mj_kinematics(gym.model, gym.ik)
            errors.append(np.linalg.norm(gym.ik.site_xpos[gym.palms[hand]]-target))
        if best is None or max(errors) < max(best[1]):
            best = (rotation, errors, (pitch, sign*roll, sign*yaw))
        if max(errors) < .022:
            break
    return best


def _approach_segment(gym, target, rotations):
    """Limit each Cartesian move to 45 mm and each wrist turn to 0.25 rad."""
    palms = gym.data.site_xpos[gym.palms]
    current = gym.data.site_xmat[gym.palms].reshape(2, 3, 3)
    next_rotation = current.copy()
    max_error = 0.
    for hand, desired in enumerate(rotations):
        quat, axis_angle = np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(quat, (desired @ current[hand].T).ravel())
        mujoco.mju_quat2Vel(axis_angle, quat, 1.)
        angle = np.linalg.norm(axis_angle)
        max_error = max(max_error, angle)
        if angle > 1e-8:
            mujoco.mju_axisAngle2Quat(quat, axis_angle/angle, min(.25, angle))
            delta = np.empty(9)
            mujoco.mju_quat2Mat(delta, quat)
            next_rotation[hand] = delta.reshape(3, 3) @ current[hand]
    distance = target-palms
    fraction = np.minimum(1., .045/np.maximum(1e-8, np.linalg.norm(distance, axis=1)))
    gym.move(palms + distance*fraction[:, None], ticks=280, orientation=next_rotation, increment=.11)
    return max_error <= .25


def _push(gym, renderer, budget, trace, incremental_approach):
    previous = None
    for _ in range(budget):
        center, yaw, points, heights = gym.survey(renderer)
        along, across = center-gym.target
        if abs(along)<=.02 and -.04<=across<=.005 and abs(np.degrees(yaw))<=3:
            trace.append(dict(result="ready to press"))
            break
        if across >= -.025 or (previous is not None and across-previous < .003):
            trace.append(dict(result="no further inward stroke"))
            break
        previous = across
        row = dict(across_mm=round(across*1000, 1), phase="approach")
        trace.append(row)
        travel = min(.030, -across-.012)
        plans = []
        for hand, sign in enumerate((-1, 1)):
            best = None
            # Each shoulder has its own reach envelope. Move a hand along the
            # observed face when its first contact patch would be unreachable.
            for x in (center[0]+sign*.20, sign*.20, sign*.16, sign*.24, sign*.12):
                patch = abs(points[:,0]-x) < .025
                if patch.sum() < 30:
                    continue
                y = np.percentile(points[patch,1], 2)
                top = np.median(heights[patch & (points[:,1]<y+.09)])
                contact = np.array([x, y-.035, top-.048])
                outside = contact + [0.,-.085,0.]
                targets = (outside+[0.,0.,.15], outside, contact, contact+[0.,travel,0.])
                rotation, errors, angles = _plan_wrist(gym, hand, targets)
                if best is None or max(errors) < max(best[2]):
                    best = (contact, rotation, errors, angles)
                if max(errors) < .022:
                    break
            if best is None:
                row["result"] = "edge obscured"
                return
            plans.append(best)

        face = np.array([p[0] for p in plans])
        rotations = [p[1] for p in plans]
        residuals = np.max([p[2] for p in plans], axis=0)
        row["wrist_rotations_rad"] = [p[3] for p in plans]
        row["patch_x_m"] = face[:,0].round(3).tolist()
        row["ik_error_mm"] = (residuals*1000).round(1).tolist()
        if max(residuals) >= .022:
            row["result"] = "stroke outside reach"
            break
        path = []

        def go(target, steps):
            incremental = incremental_approach and row["phase"] == "approach"
            for _ in range(3*steps if incremental else steps):
                path.append(gym.data.ctrl.copy())
                if incremental:
                    if not _approach_segment(gym, target, rotations):
                        continue
                else:
                    gym.move(target, ticks=400, orientation=rotations, increment=.18)
                if np.max(np.linalg.norm(gym.data.site_xpos[gym.palms]-target, axis=1)) < .022:
                    return True
            return False

        outside = face + [0.,-.085,0.]
        clearance = outside + [0., 0., .15]
        if go(clearance,10) and go(outside,10):
            row["phase"] = "push"
            before = gym.joint_guard.contact_impulse.copy()
            gym.peak_hand[:] = 0.
            for offset in np.arange(-.055, travel+.001,.015):
                row["requested_offset_mm"] = round(1000*offset,1)
                if not go(face+[0.,offset,0.],2):
                    break
            impulse = gym.joint_guard.contact_impulse-before
            row.update(peak_hand_N=gym.peak_hand.round(2).tolist(),
                       palm_Ns=impulse[1].round(2).tolist(), thumb_Ns=impulse[2].round(2).tolist())
        else:
            row["result"] = "outside waypoint unreachable"
        row["phase"] = "withdraw"
        for command in reversed(path):
            gym.move_joints(command,400,increment=.18)
        gym.advance(250)
        if "result" in row:
            break
