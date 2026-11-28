"""Two-palm corrections from a planted stance, using a calibrated depth survey."""
import mujoco
import numpy as np


from .front_edge_push import _approach_segment
from .palm_slide import execute_slide
from .palm_clearance import SlabClearance, choose_slide_patches, plan_contact


def palm_sweep(gym, renderer, budget, trace, *, follow_surface=False, plan_clearance=False, encoder_slide=False, finish_tuck=False, finish_end_tap=False):
    end = gym.stance != "front"
    if end and not (encoder_slide and plan_clearance):
        raise ValueError("Short-end palm sweeps require the guarded encoder controller")
    sign = 1 if gym.stance == "left-end" else -1
    frame = np.array([[0., sign], [-sign, 0.]]) if end else np.eye(2)
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    rotations = gym.orientation.copy()
    for hand, angle in enumerate((-.35, .35)):
        c, s = np.cos(angle), np.sin(angle)
        rotations[hand] = np.array([[c,0,s],[0,1,0],[-s,0,c]]) @ rotations[hand]
    previous_error = None
    for decision in range(budget):
        refresh_depth = (end or finish_end_tap) and decision > 0
        center, yaw, points, z = gym.survey(renderer, mask_robot=refresh_depth)
        along, across = center-gym.target
        if not (finish_tuck or finish_end_tap) and abs(along)<=.020 and -.040<=across<=.005 and abs(np.degrees(yaw))<=3:
            trace.append(dict(result="ready to press"))
            break
        target = gym.target + [0., -.012]
        error = np.linalg.norm(center-target) + .50*abs(yaw)
        if finish_tuck:
            near = points[:,1] < center[1]-.09
            far = points[:,1] > center[1]+.09
            if min(near.sum(), far.sum()) < 20:
                trace.append(dict(result="insufficient depth across both edges"))
                break
            near_z, far_z = np.median(z[near]), np.median(z[far])
            if (near_z < gym.rim+.025 or far_z > gym.rim+.04
                    or near_z-far_z < .035 or abs(along) > .04):
                trace.append(dict(result="no accessible raised near edge"))
                break
            error = near_z
        if finish_end_tap:
            inward = ((points-gym.target) @ frame)[:, 1] if end else (
                (points[:, 0]-gym.target[0]) * (-1 if gym.front_offset > 0 else 1))
            stripe = (inward > -.605) & (inward < -.53)
            if stripe.sum() < 20 or abs(along) > .04 or abs(across) > .035 or abs(yaw) > .075:
                trace.append(dict(result="short end not over opening"))
                break
            error = np.percentile(z[stripe], 85)
            if error < gym.rim + .004:
                trace.append(dict(result="short end level", end_mm=round(1000*(error-gym.rim), 1)))
                break
        if not finish_end_tap and previous_error is not None and previous_error-error < .003:
            trace.append(dict(result="stalled"))
            break
        previous_error = error
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([[-.25,-.19],[.25,-.19]])
        xy = center + local @ np.array([[c,s],[-s,c]])
        if follow_surface and not (end or finish_end_tap):
            # Choose visible patches nearest the parked hands. A centre-relative
            # patch moves out of arm reach when the slab shifts away or yaws.
            for hand in range(2):
                desired = gym.target + [(-.20, .20)[hand], -.20]
                candidates = points[abs(points[:, 0]-desired[0]) < .045]
                if len(candidates) >= 30:
                    low, high = np.percentile(candidates[:,1], [5,95])
                    if high-low > .06:
                        xy[hand] = [desired[0], np.clip(desired[1], low+.03, high-.03)]
        patches = [z[np.linalg.norm(points-p, axis=1)<.045] for p in xy]
        if not (end or finish_end_tap) and min(map(len,patches)) < 8:
            trace.append(dict(result="insufficient depth"))
            break
        surface = np.zeros(2) if end or finish_end_tap else np.array([np.median(p) for p in patches])
        row = dict(offset_mm=((center-target)*1000).round(1).tolist(),
                   yaw_deg=round(np.degrees(yaw),1))
        if finish_tuck:
            row["edge_heights_mm"] = ((np.array([near_z, far_z])-gym.rim)*1000).round(1).tolist()
        if finish_end_tap:
            row["end_height_mm"] = round(1000*(error-gym.rim), 1)
        trace.append(row)
        touch_z = surface+.005
        if plan_clearance:
            grid = SlabClearance(gym, points, z, include_shoulders=encoder_slide,
                                 pad_cells=1 if encoder_slide else 0)
            plans = [None, None] if end or finish_end_tap else [
                plan_contact(gym, grid, h, xy[h], surface[h], check_hover=encoder_slide) for h in range(2)]
            if encoder_slide:
                choose_slide_patches(gym, grid, points, z, xy, surface, plans, frame, end_tap=finish_end_tap)
                row["patch_xy_m"] = (xy-gym.target).round(3).tolist()
            active = np.array([plan is not None for plan in plans])
            if finish_end_tap:
                row["patch_xy_m"] = [(xy[h]-gym.target).round(3).tolist() if active[h] else None
                                     for h in range(2)]
            row["contact_plan"] = [p[3] if p is not None else None for p in plans]
            partial_approach = (end and not finish_end_tap) or (finish_end_tap and not end)
            if not (active.any() if partial_approach else active.all()):
                row["result"] = ("no clear palm tap pose" if finish_end_tap
                                 else "palm outside observed slab")
                break
            if not encoder_slide:
                rotations = np.array([p[1] for p in plans])
                touch_z = np.array([p[2] for p in plans])
        elif follow_surface:
            wrist_errors = []
            for hand in range(2):
                best_error = float("inf")
                base = gym.orientation[hand]
                for angle in ((-.35,.35)[hand], 0., (.35,-.35)[hand], (-.7,.7)[hand]):
                    c, s = np.cos(angle), np.sin(angle)
                    rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]]) @ base
                    gym.ik.qpos[:] = gym.data.qpos
                    errors = []
                    for lift in (.105, .005):
                        point = np.r_[xy[hand], surface[hand]+lift]
                        gym.solve_palm(hand, point, rotation)
                        mujoco.mj_kinematics(gym.model, gym.ik)
                        errors.append(np.linalg.norm(gym.ik.site_xpos[gym.palms[hand]]-point))
                    if max(errors) < best_error:
                        best_error = max(errors)
                        rotations[hand] = rotation
                wrist_errors.append(round(best_error*1000,1))
            row["planned_error_mm"] = wrist_errors
        approach = []

        def move(goals):
            if plan_clearance and row["phase"] == "approach":
                _approach_segment(gym, goals, rotations)
                return
            gym.move(goals, ticks=400, orientation=rotations, increment=.18)
        hover = np.column_stack((xy,surface+.105))
        row["phase"] = "approach"
        if encoder_slide:
            hover[~active] = gym.data.site_xpos[gym.palms][~active]
            joints = np.concatenate([plan[4] if plan is not None else gym.data.ctrl[arm]
                                     for arm, plan in zip(gym.arm, plans)])
            execute_slide(gym, renderer, grid, points, z, hover, joints, center, yaw, target, active, row,
                          refresh_depth=refresh_depth, finish_tuck=finish_tuck, finish_end_tap=finish_end_tap)
            gym.advance(250)
            if "result" in row:
                break
            continue
        if across < -.05 or follow_surface:
            # Clear an overhanging edge before bringing the forearms over it.
            high = gym.data.site_xpos[gym.palms].copy()
            high[:,2] = np.maximum(high[:,2],surface+.16) if follow_surface else surface+.16
            for targets in (high, np.column_stack((xy,surface+.16))):
                for _ in range(24 if plan_clearance else 8):
                    approach.append(gym.data.ctrl.copy())
                    move(targets)
                    if np.max(np.linalg.norm(gym.data.site_xpos[gym.palms]-targets, axis=1)) < .035:
                        break
        for _ in range(32 if plan_clearance else 12):
            approach.append(gym.data.ctrl.copy())
            move(hover)
            if np.max(np.linalg.norm(gym.data.site_xpos[gym.palms]-hover, axis=1)) < .025:
                break
        else:
            row["result"] = "hover unreachable"
            row["hover_error_mm"] = (1000*np.linalg.norm(
                gym.data.site_xpos[gym.palms]-hover, axis=1)).round(1).tolist()
        if "result" not in row:
            row["phase"] = "descent"
            touch = np.column_stack((xy,touch_z))
            gym.peak_hand[:] = 0
            before = gym.joint_guard.contact_impulse.copy()
            if follow_surface:
                # Move each reference down from its measured palm height. This
                # keeps the first contact from driving the other palm down.
                for _ in range(12):
                    palms = gym.data.site_xpos[gym.palms]
                    descent = touch.copy()
                    descent[:,2] = np.maximum(touch[:,2], palms[:,2]-.012)
                    move(descent)
                    if np.max(abs(gym.data.site_xpos[gym.palms,2]-touch[:,2])) < .012:
                        break
            else:
                move(touch)
            row["phase"] = "correct"
            goal = touch.copy()
            correction = target+local-xy
            travel = .012 if plan_clearance else .045
            scale = min(1., travel/max(.001,np.max(np.linalg.norm(correction,axis=1))))
            goal[:,:2] += correction*scale
            if follow_surface:
                # Slide in small increments at the height actually reached.
                goal[:,2] = gym.data.site_xpos[gym.palms,2]
                start = gym.data.site_xpos[gym.palms].copy()
                for fraction in (.25, .5, .75, 1.):
                    move(start + fraction*(goal-start))
            else:
                move(goal)
            impulse = gym.joint_guard.contact_impulse-before
            row["contact_peak_N"] = gym.peak_hand.round(2).tolist()
            row["palm_impulse_Ns"] = impulse[1].round(3).tolist()
            row["thumb_impulse_Ns"] = impulse[2].round(3).tolist()
            row["phase"] = "release"
            lift = goal.copy()
            lift[:,2] += .09
            move(lift)
            # Take the return path above the slab before retracing the approach.
            move(hover)
        row["phase"] = "park"
        for command in reversed(approach):
            gym.move_joints(command,400,increment=.18)
        gym.advance(250)
        if "result" in row:
            break
