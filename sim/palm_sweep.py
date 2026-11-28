"""Two-palm corrections from the long side, using a calibrated depth survey."""
import numpy as np


def palm_sweep(gym, renderer, budget, trace):
    if gym.stance != "front":
        raise ValueError("palm-sweep requires the long-side stance")
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    rotations = gym.orientation.copy()
    for hand, angle in enumerate((-.35, .35)):
        c, s = np.cos(angle), np.sin(angle)
        rotations[hand] = np.array([[c,0,s],[0,1,0],[-s,0,c]]) @ rotations[hand]
    previous_error = None
    for _ in range(budget):
        center, yaw, points, z = gym.survey(renderer)
        along, across = center-gym.target
        if abs(along)<=.020 and -.040<=across<=.005 and abs(np.degrees(yaw))<=3:
            trace.append(dict(result="ready to press"))
            break
        target = gym.target + [0., -.012]
        error = np.linalg.norm(center-target) + .50*abs(yaw)
        if previous_error is not None and previous_error-error < .003:
            trace.append(dict(result="stalled"))
            break
        previous_error = error
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([[-.25,-.19],[.25,-.19]])
        xy = center + local @ np.array([[c,s],[-s,c]])
        patches = [z[np.linalg.norm(points-p, axis=1)<.045] for p in xy]
        if min(map(len,patches)) < 8:
            trace.append(dict(result="insufficient depth"))
            break
        surface = np.array([np.median(p) for p in patches])
        row = dict(offset_mm=((center-target)*1000).round(1).tolist(),
                   yaw_deg=round(np.degrees(yaw),1))
        trace.append(row)
        approach = []

        def move(goals):
            gym.move(goals, ticks=400, orientation=rotations, increment=.18)
        hover = np.column_stack((xy,surface+.105))
        row["phase"] = "approach"
        if across < -.05:
            # Clear an overhanging edge before bringing the forearms over it.
            high = gym.data.site_xpos[gym.palms].copy()
            high[:,2] = surface+.16
            for targets in (high, np.column_stack((xy,surface+.16))):
                for _ in range(8):
                    approach.append(gym.data.ctrl.copy())
                    move(targets)
                    if np.max(np.linalg.norm(gym.data.site_xpos[gym.palms]-targets, axis=1)) < .035:
                        break
        for _ in range(12):
            approach.append(gym.data.ctrl.copy())
            move(hover)
            if np.max(np.linalg.norm(gym.data.site_xpos[gym.palms]-hover, axis=1)) < .025:
                break
        else:
            row["result"] = "hover unreachable"
        if "result" not in row:
            row["phase"] = "descent"
            touch = np.column_stack((xy,surface+.005))
            gym.peak_hand[:] = 0
            before = gym.joint_guard.contact_impulse.copy()
            move(touch)
            row["phase"] = "correct"
            goal = touch.copy()
            correction = target+local-xy
            scale = min(1., .045/max(.001,np.max(np.linalg.norm(correction,axis=1))))
            goal[:,:2] += correction*scale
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
