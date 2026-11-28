"""Incremental standing-arm commands from joint encoders and palm kinematics."""

import mujoco
import numpy as np

from .edge_approach import approach_face
from .palm_clearance import SlabClearance


def slide_palms(gym, stroke, directions, waypoints, trace, *, max_steps=6, grid=None, audit_contact=False, face_contact=False, ticks=400, shorten_descent=False):
    # Keep the servo preload from the descent. Re-solving an absolute
    # wrist pose under load can rewind the shoulders before the palms advance.
    stalls = 0
    directions = np.array(directions, copy=True)
    for _ in range(max_steps):
        positions = gym.data.site_xpos[gym.palms].copy()
        remaining = stroke - positions
        remaining_distance = np.linalg.norm(remaining, axis=1)
        if face_contact:
            remaining_distance = remaining_distance[directions.any(axis=1)]
        if not np.any(remaining_distance >= .004):
            break
        command = gym.data.ctrl.copy()
        planned = []
        for side, arm in enumerate(gym.arm):
            if not directions[side].any():
                planned.append(0.)
                continue
            mujoco.mj_jacSite(gym.model, gym.data, gym.jac_pos, gym.jac_rot, gym.palms[side])
            dofs = gym.model.jnt_dofadr[gym.joints[arm]]
            jac = np.vstack((gym.jac_pos[:, dofs], .15*gym.jac_rot[:, dofs]))
            twist = np.r_[remaining[side], np.zeros(3)]
            step = jac.T @ np.linalg.solve(jac @ jac.T + .0004*np.eye(6), twist)
            step *= min(1., .035 / max(np.max(abs(step)), 1e-9))
            low, high_limit = gym.joint_guard.command[arm].T
            command[arm] = np.clip(command[arm]+step, low, high_limit)
            planned.append(directions[side] @ jac[:3] @ (command[arm]-gym.data.ctrl[arm]))
        if grid is not None:
            gym.ik.qpos[:] = gym.data.qpos
            arms = np.concatenate(gym.arm)
            gym.ik.qpos[gym.qpos_addresses[arms]] += command[arms]-gym.data.ctrl[arms]
            mujoco.mj_kinematics(gym.model, gym.ik)
            obstruction = grid.near_fixture(gym.model, gym.ik, link_name=True)
            if obstruction:
                fixture, link = obstruction
                trace.append(dict(result="hand or arm near fixture", fixture=fixture, link=link))
                break
            moving = np.flatnonzero(directions.any(axis=1))
            if face_contact:
                for side in moving:
                    link = grid.face_obstruction(gym.ik, side)
                    if link:
                        arm = gym.arm[side]
                        addresses = gym.qpos_addresses[arm]
                        current = gym.data.ctrl[arm]
                        delta = command[arm] - current
                        # A full increment can cross the clearance boundary
                        # while a shorter one still closes the palm gap.
                        for fraction in (.5, .25, .125):
                            gym.ik.qpos[addresses] = gym.data.qpos[addresses] + fraction*delta
                            mujoco.mj_kinematics(gym.model, gym.ik)
                            if (grid.face_obstruction(gym.ik, side) is None
                                    and grid.near_fixture(gym.model, gym.ik) is None):
                                command[arm] = current + fraction*delta
                                planned[side] *= fraction
                                break
                        else:
                            command[arm] = current
                            gym.ik.qpos[addresses] = gym.data.qpos[addresses]
                            mujoco.mj_kinematics(gym.model, gym.ik)
                            directions[side] = 0.
                            planned[side] = 0.
                            trace.append(dict(held_hand=("left", "right")[side], protected_link=link))
                blocked = not directions.any()
            else:
                def protected_links():
                    blockers = []
                    for side in moving:
                        _, gap, link = grid.gaps(gym.ik, side, protected_only=True)
                        if gap < .008:
                            blockers.append(link)
                        elif gym.stance != "front":
                            link = grid.face_obstruction(gym.ik, side)
                            if link:
                                blockers.append(link)
                    return blockers

                blockers = protected_links()
                if blockers and shorten_descent:
                    addresses = gym.qpos_addresses[arms]
                    current = gym.data.ctrl[arms]
                    delta = command[arms] - current
                    for fraction in (.5, .25, .125):
                        gym.ik.qpos[addresses] = gym.data.qpos[addresses] + fraction*delta
                        mujoco.mj_kinematics(gym.model, gym.ik)
                        if not protected_links() and not grid.near_fixture(gym.model, gym.ik):
                            command[arms] = current + fraction*delta
                            planned = np.asarray(planned)*fraction
                            trace.append(dict(protected_links=blockers, accepted_step_scale=fraction))
                            blockers = []
                            break
                blocked = bool(blockers)
            if blocked:
                row = dict(result="non-palm link near slab")
                if not face_contact:
                    row["protected_links"] = blockers
                trace.append(row)
                break
        waypoints.append(gym.data.ctrl.copy())
        impulse = np.zeros((2,3)) if audit_contact else None
        gym.move_joints(command, ticks, increment=.035, slab_impulse=impulse)
        travel = np.sum(directions*(gym.data.site_xpos[gym.palms] - positions), axis=1)
        trace.append(dict(planned_mm=np.round(1000*np.array(planned),1).tolist(),
                          actual_mm=np.round(1000*travel,1).tolist()))
        if audit_contact:
            trace[-1]["sampled_slab_impulse_Ns_xyz"] = impulse.round(3).tolist()
        active = (np.linalg.norm(remaining, axis=1) > .004) & directions.any(axis=1)
        if np.any(active & (travel < .001)):
            stalls += 1
            if stalls >= (2 if grid is not None else 1):
                break
        else:
            stalls = 0
    return np.max(np.linalg.norm(stroke-gym.data.site_xpos[gym.palms], axis=1)) < .004


def lower_palms(gym, grid, active, row):
    descent_path = []
    row["descent_steps"] = []
    down = np.array([[0.,0.,-1.]]*2)
    stalls = 0
    # At the short end the wrists descend across the end rail. Smaller
    # increments reserve room for tracking error during that approach.
    short_end = gym.stance != "front"
    max_drop = .005 if short_end else .008
    wrist_reserve = .012 if short_end else .008
    for _ in range(36):
        gaps = np.array([grid.gaps(gym.data, hand)[:2] for hand in range(2)])
        protected = np.array([grid.gaps(gym.data, hand, protected_only=True)[1] for hand in range(2)])
        drop = np.minimum.reduce([gaps[:,0]+.008, gaps[:,1]+.004, protected-wrist_reserve])
        drop = np.where(active & np.isfinite(gaps[:,0]), np.clip(drop, 0., max_drop), 0.)
        if drop.max() < .004:
            break
        before_z = gym.data.site_xpos[gym.palms,2].copy()
        next_goal = gym.data.site_xpos[gym.palms].copy()
        next_goal[:,2] -= drop
        slide_palms(gym, next_goal, down*(drop >= .004)[:,None], descent_path, row["descent_steps"],
                   max_steps=1, grid=grid, shorten_descent=bool(gym.heading_offset_deg))
        if not row["descent_steps"] or "result" in row["descent_steps"][-1]:
            break
        if np.max(before_z-gym.data.site_xpos[gym.palms,2]) < .0003:
            stalls += 1
            if stalls == 2:
                break
        else:
            stalls = 0
    gaps = np.array([grid.gaps(gym.data, hand)[:2] for hand in range(2)])
    row["palm_gap_mm"] = [round(1000*g, 1) if np.isfinite(g) else None for g in gaps[:,0]]
    return descent_path, gaps


def correct_with_palms(gym, grid, correction, gaps, descent_path, active, row, *, max_steps=6):
    row["slide_steps"] = []
    protected = np.array([grid.gaps(gym.data, hand, protected_only=True)[1] for hand in range(2)])
    moving = active & (gaps[:,0] < .005) & (gaps[:,1] > -.006) & (protected > .008)
    row["moving_hands"] = moving.tolist()
    if np.any(moving):
        correction3 = correction.copy()
        correction3[~moving] = 0.
        norms = np.linalg.norm(correction3, axis=1)
        directions = correction3/np.maximum(norms[:,None], 1e-9)
        goal = gym.data.site_xpos[gym.palms] + directions*np.minimum(norms,.045)[:,None]
        before = gym.joint_guard.contact_impulse.copy()
        try:
            slide_palms(gym, goal, directions, descent_path, row["slide_steps"], max_steps=max_steps, grid=grid, audit_contact=True)
        finally:
            impulse = gym.joint_guard.contact_impulse-before
            row["slide_palm_Ns"] = impulse[1].round(3).tolist()
            row["slide_thumb_Ns"] = impulse[2].round(3).tolist()
    else:
        row.setdefault("result", "contact height missed")


def approach_slide(gym, grid, hover, joints, waypoints, active, row):
    """Execute the rehearsed approach, then compensate for loaded arm tracking."""
    if approach_face(gym, grid, hover, joints, waypoints, row, active=active) or "result" in row:
        return
    delta = (hover - gym.data.site_xpos[gym.palms])*active[:,None]
    distance = np.linalg.norm(delta, axis=1)
    row["hover_steps"] = []
    slide_palms(gym, hover, delta/np.maximum(distance[:,None], 1e-9), waypoints,
               row["hover_steps"], max_steps=12, grid=grid)
    actual = gym.data.site_xpos[gym.palms]
    lateral_error = np.max(np.linalg.norm(actual[active,:2]-hover[active,:2], axis=1))
    clearance = min(min(grid.gaps(gym.data, h)[:2]) for h in np.flatnonzero(active))
    row["actual_hover_xy_error_mm"] = round(1000*lateral_error,1)
    row["actual_hover_clearance_mm"] = round(1000*clearance,1) if np.isfinite(clearance) else None
    if lateral_error > .065 or clearance < .006:
        row["result"] = "hover unreachable"


def execute_slide(gym, renderer, grid, points, heights, hover, joints, center, yaw, target, active, row, *, refresh_depth=False, finish_tuck=False, finish_end_tap=False):
    approach = []
    approach_slide(gym, grid, hover, joints, approach, active, row)
    if "result" not in row and refresh_depth:
        try:
            _, _, fresh_points, fresh_heights = gym.survey(renderer, mask_robot=True)
        except ValueError:
            row["result"] = "insufficient depth after approach"
        else:
            # The parked view also covers regions occluded by the wrists.
            points = np.concatenate((points, fresh_points))
            heights = np.concatenate((heights, fresh_heights))
            row["depth_samples_at_hover"] = len(fresh_heights)
    if "result" not in row:
        contact_grid = SlabClearance(gym, points, heights, include_shoulders=True, pad_cells=1)
        row["phase"] = "descent"
        gym.peak_hand[:] = 0.
        before = gym.joint_guard.contact_impulse.copy()
        descent, gaps = lower_palms(gym, contact_grid, active, row)
        if finish_end_tap and gym.stance == "front":
            # Near the corner, lift clear before moving away from either rail.
            # Rehearse the candidate increment against the same fixture margin.
            inward = {
                "panel_1_long_rail_-1": [0., .025, .014],
                "panel_1_end_rail_-1": [.025, 0., .014],
                "panel_1_end_rail_1": [-.025, 0., .014],
            }
            last_descent = row["descent_steps"]
            row["rail_retries"] = []
            for _ in range(2):
                fixture = last_descent[-1].get("fixture") if last_descent else None
                if fixture not in inward:
                    break
                clearance = active[:, None] * inward.pop(fixture)
                direction = clearance / np.hypot(.025, .014)
                palms = gym.data.site_xpos[gym.palms].copy()
                retry = dict(fixture=fixture, clearance_steps=[])
                row["rail_retries"].append(retry)
                if not slide_palms(gym, palms + clearance, direction, descent, retry["clearance_steps"],
                                   max_steps=6, grid=contact_grid, ticks=150):
                    break
                retry_path, gaps = lower_palms(gym, contact_grid, active, retry)
                descent.extend(retry_path)
                last_descent = retry["descent_steps"]
                row["palm_gap_mm"] = retry["palm_gap_mm"]
        row["phase"] = "correct"
        if finish_end_tap:
            row["tap_steps"] = []
            row["tapping_hands"] = active.tolist()
            if np.all(gaps[active,0] < .005):
                palm = gym.data.site_xpos[gym.palms].copy()
                down = active[:, None] * np.array([0., 0., -1.])
                ticks = round(.2 / gym.model.opt.timestep)
                slide_palms(gym, palm + .009*down, down, descent, row["tap_steps"], max_steps=1,
                            grid=contact_grid, audit_contact=True, ticks=ticks)
            else:
                row["result"] = "tap contact missed"
        else:
            xy = gym.data.site_xpos[gym.palms,:2]
            c, s = np.cos(yaw), np.sin(yaw)
            local = (xy-center) @ np.array([[c,-s],[s,c]])
            correction = np.column_stack((target+local-xy, np.zeros(2)))
            if finish_tuck:
                correction[:] = [0., .045, -.015]
                row["tuck_direction_mm_xyz"] = [0, 45, -15]
            correct_with_palms(gym, contact_grid, correction, gaps, descent, active, row,
                               max_steps=12 if finish_tuck else 6)
        impulse = gym.joint_guard.contact_impulse-before
        row["contact_peak_N"] = gym.peak_hand.round(2).tolist()
        row["palm_impulse_Ns"] = impulse[1].round(3).tolist()
        row["thumb_impulse_Ns"] = impulse[2].round(3).tolist()
        row["phase"] = "release"
        for command in reversed(descent):
            gym.move_joints(command, 400, increment=.035)
    row["phase"] = "park"
    for command in reversed(approach):
        gym.move_joints(command, 400, increment=.18)
