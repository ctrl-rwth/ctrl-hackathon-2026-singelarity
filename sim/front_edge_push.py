"""Push an exposed slab face using the measured depth edge at each hand."""
from contextlib import contextmanager
import json
from dataclasses import dataclass

import mujoco
import numpy as np

from .edge_approach import approach_face
from .palm_clearance import SlabClearance
from .panel_scene import ASSETS
from .palm_slide import slide_palms


def front_edge_push(gym, renderer, budget, trace, *, incremental_approach=False, steer_laterally=False, plan_face=False):
    with preshaped_hands(gym, flat=plan_face):
        _push(gym, renderer, budget, trace, incremental_approach, steer_laterally, plan_face)


@contextmanager
def preshaped_hands(gym, *, flat=False):
    """Hold a task-specific hand posture, then return to the initial finger pose."""
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    open_posture = gym.park.copy()
    preshape = open_posture.copy()
    thumb_yaw, thumb_pitch, finger_flex = (-.06, .36, 0.) if flat else (.65, .15, .55)
    for motor in gym.fingers:
        name = gym.model.actuator(motor).name
        if "thumb" in name:
            preshape[motor] = thumb_yaw if "yaw" in name else thumb_pitch
        else:
            preshape[motor] = finger_flex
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


@dataclass
class WristPlan:
    contact: np.ndarray
    rotation: np.ndarray
    errors: list
    angles: tuple
    cost: float
    lead: float | None
    outside_joints: np.ndarray
    clear_approach: bool
    obstruction: str | None
    surface: np.ndarray


def _plan_wrist(gym, hand, contact, targets, frame, grid=None, surface_contact=False, face_top=None):
    """Check the complete measured stroke in the robot kinematic model."""
    meshes = grid.hands[hand] if grid is not None else None
    fixture = []
    if meshes:
        obstacles = sorted(gym.tray_geoms | {g for g in range(gym.model.ngeom)
                                            if gym.model.geom(g).name.startswith("stand")})
        fixture = [(geom, obstacle) for geom, _, _ in meshes for obstacle in obstacles]
    # A target on the exposed face describes the leading palm surface.
    # Recover its offset from the wrist site using the measured hand pose.
    if surface_contact:
        site = gym.palms[hand]
        geom, _, hull = next(shape for shape in meshes if shape[1].endswith("hand_base_link"))
        world = hull @ gym.data.geom_xmat[geom].reshape(3,3).T + gym.data.geom_xpos[geom]
        local_hull = (world-gym.data.site_xpos[site]) @ gym.data.site_xmat[site].reshape(3,3)
    sign = (1, -1)[hand]
    best = None
    angles = [(-1., -1., -1.5), (-.7, -.6, -1.2), (-.5, -.35, -.85), (-.4, -.35, -.45)]
    if meshes:
        angles.extend((pitch, roll, yaw) for pitch in (-1., 0., 1.)
                      for roll in (-1.4, 0., 1.4) for yaw in (-1.4, 0., 1.4))

    def wrist_rotation(pitch, roll, yaw):
        rotation = np.array([[0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]])
        for axis, angle in ((1, sign*roll), (0, pitch), (2, sign*yaw)):
            matrix = np.eye(3)
            plane = [(axis+1)%3, (axis+2)%3]
            c, s = np.cos(angle), np.sin(angle)
            matrix[np.ix_(plane, plane)] = [[c,-s],[s,c]]
            rotation = matrix @ rotation
        return frame @ rotation

    if surface_contact:
        site_rotation = gym.data.site_xmat[site].reshape(3,3)
        fingers = []
        for geom, name, hull in meshes:
            if not name.startswith(("L_", "R_")) or name.endswith("hand_base_link"):
                continue
            world = hull @ gym.data.geom_xmat[geom].reshape(3,3).T + gym.data.geom_xpos[geom]
            fingers.extend((world-gym.data.site_xpos[site]) @ site_rotation)
        fingers = np.array(fingers)
        # Screen the hand geometry cheaply before solving full-arm IK.
        candidates = []
        for pitch in np.linspace(-np.pi, np.pi, 8, endpoint=False):
            for roll in np.linspace(-1.5, 1.5, 7):
                for yaw in np.linspace(-np.pi, np.pi, 8, endpoint=False):
                    orientation = wrist_rotation(pitch, roll, yaw)
                    axis = orientation.T @ frame[:,1]
                    lead = (local_hull @ axis).max() - (fingers @ axis).max()
                    if lead >= .008:
                        candidates.append((lead, (pitch, roll, yaw)))
        if face_top is None:
            candidates = sorted(candidates, reverse=True)[:32]
        else:
            # Try each palm-leading orientation for this face. Maximum lead
            # alone can select a wrist rotation outside the standing arm's reach.
            candidates.sort(reverse=True)
        angles = [angleset for _, angleset in candidates] + angles

    if face_top is not None:
        angles = [(-1.+pitch, -1.+roll, -1.5+yaw) for pitch in (0., -.35, .35, .7)
                  for roll in (0., -.4, .4) for yaw in (0., -.4, .4)] + angles

    for pitch, roll, yaw in angles:
        rotation = wrist_rotation(pitch, roll, yaw)
        offset = np.zeros(3)
        if surface_contact:
            hull_offsets = local_hull @ rotation.T
            lead = hull_offsets @ frame[:,1]
            offset = -np.mean(hull_offsets[lead > lead.max()-.003], axis=0)
        gym.ik.qpos[:] = gym.data.qpos
        errors = []
        outside_joints = None
        outside_gap = np.inf
        rail_gap = np.inf
        obstruction = None
        for index, target in enumerate(targets):
            target = target + offset
            gym.solve_palm(hand, target, rotation)
            mujoco.mj_kinematics(gym.model, gym.ik)
            errors.append(np.linalg.norm(gym.ik.site_xpos[gym.palms[hand]]-target))
            if face_top is not None and index >= 1:
                obstruction = obstruction or grid.face_obstruction(gym.ik, hand)
            if index >= 1:
                for geom, obstacle in fixture:
                    gap = mujoco.mj_geomDistance(gym.model, gym.ik, geom, obstacle, .04, None)
                    rail_gap = min(rail_gap, gap)
            if index == 1:
                if grid is not None:
                    outside_gap = min(grid.gaps(gym.ik, hand)[:2])
                    outside_gap = min(outside_gap, rail_gap)
                outside_joints = gym.ik.qpos[gym.qpos_addresses[gym.arm[hand]]].copy()
        cost = max(errors) + 4*max(.025-outside_gap, 0.) + 4*max(.012-rail_gap, 0.)
        palm_lead = None
        if meshes:
            # At the end of the stroke, project the encoder-conditioned hand
            # meshes onto the inward normal of the observed face.
            palm = other = -np.inf
            for geom, name, hull in meshes:
                world = hull @ gym.ik.geom_xmat[geom].reshape(3,3).T + gym.ik.geom_xpos[geom]
                if face_top is not None and not name.endswith("hand_base_link"):
                    # Links above the slab top cannot strike this vertical face.
                    # Keep the whole hull when it crosses the padded top plane.
                    if world[:,2].min() > face_top + .018:
                        continue
                projection = np.max(world @ frame[:,1])
                if name.endswith("hand_base_link"):
                    palm = projection
                else:
                    other = max(other, projection)
            palm_lead = palm-other
            cost += (12 if surface_contact else 2)*max(.008-palm_lead, 0.)
        clear_approach = outside_gap >= .025 and rail_gap >= .012 and obstruction is None
        if face_top is not None and (max(errors) >= .022 or palm_lead < .008 or not clear_approach):
            cost += 1.
        if best is None or cost < best.cost:
            best = WristPlan(contact+offset@frame, rotation, errors, (pitch, sign*roll, sign*yaw),
                             cost, palm_lead, outside_joints, clear_approach, obstruction, contact.copy())
        if max(errors) < .022 and clear_approach and (palm_lead is None or palm_lead > .008):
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


def _far_edge_center(center, yaw, points, stance, length):
    """Recover the centre along the slab axis when the near lip is occluded."""
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    delta = points - center
    along = delta @ axis
    cross = delta @ np.array([-axis[1], axis[0]])
    edges = []
    bounds = np.linspace(-.18, .18, 13)
    left_end = stance == "left-end"
    for a, b in zip(bounds, bounds[1:]):
        strip = along[(cross >= a) & (cross < b)]
        if len(strip) >= 20 and np.ptp(strip) > .9*length:
            edges.append(np.percentile(strip, 99.95 if left_end else .05))
    if len(edges) < 6:
        return center
    offset = np.median(edges) + (-.5 if left_end else .5)*length
    return center + axis*offset


def _probe_front_face(gym, renderer, plans, active, path, row):
    # The slab creeps during a standing approach. Observe its face
    # again before choosing the direction of the loaded stroke.
    _, view_yaw, view, view_z = gym.survey(renderer)
    grid = SlabClearance(gym, view, view_z, pad_cells=2, include_shoulders=True)
    slope = np.tan(view_yaw)
    outline = np.percentile(view[:,1]-slope*view[:,0], 1.)
    finish = gym.data.site_xpos[gym.palms].copy()
    row["face_updates_mm"] = [None, None]
    for side in np.flatnonzero(active):
        surface = plans[side].surface.copy()
        patch = abs(view[:,0]-surface[0]) < .025
        if patch.sum() < 30:
            continue
        edge_y = np.percentile(view[patch,1], .5)
        if abs(edge_y-outline-slope*surface[0]) > .025:
            continue
        surface[1:] = [edge_y, np.median(view_z[patch & (view[:,1]<edge_y+.09)])-.015]
        row["face_updates_mm"][side] = (1000*(surface-plans[side].surface)).round(1).tolist()
        geom, _, hull = next(shape for shape in grid.hands[side] if shape[1].endswith("hand_base_link"))
        world = hull @ gym.data.geom_xmat[geom].reshape(3,3).T + gym.data.geom_xpos[geom]
        forward = world[:,1]
        leading = world[forward > forward.max()-.003].mean(axis=0)
        finish[side] += surface + [0., .010, 0.] - leading
    displacement = finish - gym.data.site_xpos[gym.palms]
    row["requested_stroke_mm_xyz"] = (1000*displacement).round(1).tolist()
    direction = displacement / np.maximum(np.linalg.norm(displacement, axis=1)[:,None], 1e-9)
    row["stroke_steps"] = []
    if not direction.any():
        row["result"] = "contact patch occluded after approach"
    # Probe a centimetre beyond the estimated face. Each arm holds
    # independently if its measured path approaches a protected link.
    slide_palms(gym, finish, direction, path, row["stroke_steps"], max_steps=36,
                grid=grid, audit_contact=True, face_contact=True)
    # Evaluator diagnostic only, recorded after issuing the stroke.
    row["final_palm_slab_gap_mm"] = [
        round(1000*min(mujoco.mj_geomDistance(gym.model, gym.data, g, slab, .3, None)
                       for g, name, _ in hand if name.endswith("hand_base_link")
                       for slab in gym.slab_geoms if gym.model.geom_contype[slab]),1) for hand in grid.hands]


def _push(gym, renderer, budget, trace, incremental_approach, steer_laterally, plan_face):
    # Columns are lateral, forward and up as seen from the initial stance.
    frame = np.eye(3)
    end = gym.stance != "front"
    origin = np.zeros(3)
    if end:
        length = json.loads((ASSETS/"dimensions.json").read_text())["inner_length"]
        sign = 1 if gym.stance == "right-end" else -1
        frame[:2,:2] = [[0,-sign],[sign,0]]
        origin[:2] = gym.target
    grid = None
    previous = None
    for _ in range(budget):
        center, yaw, points, heights = gym.survey(renderer)
        if end:
            center = _far_edge_center(center, yaw, points, gym.stance, length)
        along, across = center-gym.target
        if abs(along)<=.02 and -.04<=across<=.005 and abs(np.degrees(yaw))<=3:
            trace.append(dict(result="ready to press"))
            break
        if end or plan_face:
            grid = SlabClearance(gym, points, heights, pad_cells=2, include_shoulders=plan_face)
        if end:
            center = (center-gym.target) @ frame[:2,:2]
            points = (points-gym.target) @ frame[:2,:2]
            across = center[1]
        if across >= -.025 or (previous is not None and across-previous < .003):
            trace.append(dict(result="no further inward stroke"))
            break
        previous = across
        outside_lift = 0.
        if end:
            near = points[:,1] < center[1]-.48
            middle = abs(points[:,1]-center[1]) < .10
            if min(near.sum(), middle.sum()) >= 20:
                rise = np.median(heights[near])-np.median(heights[middle])
                outside_lift = np.clip(rise-.025, 0., .060)
        row = dict(phase="approach")
        if outside_lift > 0:
            row["outside_lift_mm"] = round(1000*outside_lift, 1)
        row["forward_offset_mm" if end else "across_mm"] = round(across*1000,1)
        trace.append(row)
        steer = 0.
        if steer_laterally:
            # For small yaw, undoing the rotation moves the near end sideways
            # by yaw times its (negative) longitudinal coordinate.
            lateral = -center[0] - yaw*length/2
            steer = np.clip(lateral/max(-across,.04), -.45, .45)
        travel = min(.015 if end or plan_face else .030, -across-.012)
        if plan_face:
            # The parked forearms can hide a strip of the long edge. Check
            # local candidates against the visible outline across the slab.
            slope = np.tan(yaw)
            intercept = np.percentile(points[:,1] - slope*points[:,0], 1.)
            travel = 0.  # Reach the measured face before evaluating further travel.
        plans = []
        for hand, sign in enumerate((-1, 1)):
            best = None
            # Each shoulder has its own reach envelope. Move a hand along the
            # observed face when its first contact patch would be unreachable.
            spans = (.18,.18,.16,.20,.12) if end else (.20,.20,.16,.24,.12)
            if plan_face:
                spans += (.28,.32,.08)
            patches = sign*np.array(spans)
            patches[0] += center[0]
            for x in patches:
                patch = abs(points[:,0]-x) < .025
                if patch.sum() < 30:
                    continue
                y = np.percentile(points[patch,1], .5 if plan_face else 2)
                if plan_face and abs(y - (intercept+slope*x)) > .025:
                    continue
                top = np.median(heights[patch & (points[:,1]<y+.09)])
                # As the overhang shrinks the exposed short face backs onto
                # timber. Stay on its upper lip for the next inward stroke.
                depth = .015 if plan_face or (end and -across < .045) else .048
                surface_contact = plan_face or outside_lift > .020
                contact = np.array([x, y if surface_contact else y-.035, top-depth])
                outside = contact + [0.,-.085,outside_lift]
                targets = (outside+[0.,0.,.15], outside, contact, contact+[0.,travel,0.])
                world_targets = np.array(targets) @ frame.T + origin
                plan = _plan_wrist(gym, hand, contact, world_targets, frame, grid, surface_contact,
                                   face_top=top if plan_face else None)
                if best is None or plan.cost < best.cost:
                    best = plan
                if max(plan.errors) < .022 and (plan.lead is None or plan.lead > .008) and (not plan_face or plan.clear_approach):
                    break
            if best is None:
                row["result"] = "edge obscured"
                return
            plans.append(best)

        face = np.array([p.contact for p in plans])
        rotations = [p.rotation for p in plans]
        residuals = np.max([p.errors for p in plans], axis=0)
        if end or plan_face:
            row["palm_lead_mm"] = [round(p.lead*1000,1) for p in plans]
        if plan_face:
            row["protected_link"] = [p.obstruction for p in plans]
        row["wrist_rotations_rad"] = [p.angles for p in plans]
        row["patch_x_m"] = face[:,0].round(3).tolist()
        row["ik_error_mm"] = (residuals*1000).round(1).tolist()
        active = np.ones(2, dtype=bool)
        if plan_face:
            active = np.array([p.lead >= .008 and max(p.errors) < .022 and p.clear_approach for p in plans])
            row["reaching_hands"] = active.tolist()
            if not active.any():
                row["result"] = "no reachable clear palm contact"
                break
        elif max(residuals) >= .022:
            row["result"] = "stroke outside reach"
            break
        if steer_laterally:
            # Keep the approach pose independent of steering. Reduce the
            # lateral component if its finish falls outside either arm's reach.
            for factor in (1., .5, 0.):
                drift = factor*steer*(travel+.085)
                finish = (face + [drift,travel,0.]) @ frame.T + origin
                gym.ik.qpos[:] = gym.data.qpos
                for h in range(2):
                    gym.ik.qpos[gym.qpos_addresses[gym.arm[h]]] = plans[h].outside_joints
                    gym.solve_palm(h, finish[h], rotations[h])
                mujoco.mj_kinematics(gym.model, gym.ik)
                if np.max(np.linalg.norm(gym.ik.site_xpos[gym.palms]-finish,axis=1)) < .022:
                    break
            steer *= factor
            row["lateral_per_forward"] = round(float(steer), 3)
        path = []

        def go(target, steps):
            target = target @ frame.T + origin
            incremental = incremental_approach and row["phase"] == "approach"
            for _ in range(3*steps if incremental else steps):
                standing = gym.joint_guard.standing
                if row["phase"] == "push" and standing is not None:
                    roll = standing.ankles[1::2]
                    # Estimate directional travel remaining over the next
                    # waypoint from the balance controller's position and rate.
                    horizon = 400 * gym.model.opt.timestep
                    predicted = gym.data.ctrl[roll] + horizon * standing.rate[1::2]
                    limits = gym.joint_guard.command[roll]
                    spare = np.minimum(predicted-limits[:,0], limits[:,1]-predicted)
                    margin = float(np.min(spare))
                    row["minimum_predicted_roll_reserve_rad"] = round(min(
                        row.get("minimum_predicted_roll_reserve_rad", np.inf), margin), 4)
                    if margin < .10:
                        row["result"] = "withdraw for ankle roll reserve"
                        return False
                path.append(gym.data.ctrl.copy())
                if incremental:
                    if not _approach_segment(gym, target, rotations):
                        continue
                else:
                    gym.move(target, ticks=400, orientation=rotations, increment=.18)
                if np.max(np.linalg.norm(gym.data.site_xpos[gym.palms]-target, axis=1)) < .022:
                    return True
            return False

        outside = face + [0.,-.085,outside_lift]
        if plan_face:
            for hand in np.flatnonzero(~active):
                arm = gym.arm[hand]
                outside[hand] = gym.data.site_xpos[gym.palms[hand]]
                plans[hand].outside_joints = gym.data.ctrl[arm].copy()
        clearance = outside + [0., 0., .15]
        if end or plan_face:
            row["waypoint"] = "outside face"
            reached = approach_face(gym, grid, outside @ frame.T + origin,
                                    np.concatenate([p.outside_joints for p in plans]), path, row)
            if plan_face and not reached and "outside_error_mm" in row:
                # Gravity changes the actual outside pose after the joint route.
                # Correct from encoders, rechecking each small arm command.
                target = outside @ frame.T + origin
                error = target - gym.data.site_xpos[gym.palms]
                direction = error / np.maximum(np.linalg.norm(error,axis=1)[:,None], 1e-9)
                row["outside_correction"] = []
                slide_palms(gym, target, direction*active[:,None], path, row["outside_correction"],
                            max_steps=24, grid=grid, face_contact=True)
                error = np.linalg.norm(target-gym.data.site_xpos[gym.palms],axis=1)
                row["corrected_outside_error_mm"] = (1000*error).round(1).tolist()
                reached = max(error[active]) < .022
            elif not reached and not plan_face and max(row.get("outside_error_mm", [np.inf])) < 50:
                reached = go(outside, 3)
        else:
            reached = go(clearance,10) and go(outside,10)
        if reached:
            row["phase"] = "push"
            before = gym.joint_guard.contact_impulse.copy()
            gym.peak_hand[:] = 0.
            if plan_face:
                _probe_front_face(gym, renderer, plans, active, path, row)
            else:
                for offset in np.arange(-.055, travel+.001,.015):
                    row["requested_offset_mm"] = round(1000*offset,1)
                    height = outside_lift * max(0., -offset/.085)
                    if not go(face+[steer*(offset+.085),offset,height],2):
                        break
            impulse = gym.joint_guard.contact_impulse-before
            row.update(peak_hand_N=gym.peak_hand.round(2).tolist(),
                       palm_Ns=impulse[1].round(2).tolist(), thumb_Ns=impulse[2].round(2).tolist())
        else:
            row.setdefault("result", "outside waypoint unreachable")
        row["phase"] = "withdraw"
        for command in reversed(path):
            gym.move_joints(command,400,increment=.18)
        gym.advance(250)
        if plan_face and any("held_hand" in step or "result" in step for step in row.get("stroke_steps", [])):
            row.setdefault("result", "withdrew at clearance margin")
        if "result" in row:
            break
