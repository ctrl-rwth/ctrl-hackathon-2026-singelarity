"""Push the exposed long face using the measured depth edge at each hand."""
import numpy as np


def front_edge_push(gym, renderer, budget, trace):
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    angle = 1.25
    c, s = np.cos(angle), np.sin(angle)
    rotations = np.array([[1,0,0],[0,c,-s],[0,s,c]]) @ gym.orientation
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
        face = []
        for x in (-.20, .20):
            patch = abs(points[:,0]-center[0]-x) < .025
            if patch.sum() < 30:
                row["result"] = "edge obscured"
                return
            y = np.percentile(points[patch,1], 2)
            top = np.median(heights[patch & (points[:,1]<y+.09)])
            face.append([center[0]+x, y, top-.048])
        face = np.array(face)
        path = []

        def go(target, steps):
            for _ in range(steps):
                path.append(gym.data.ctrl.copy())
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
            travel = min(.065,-across-.012)
            for offset in np.arange(-.055, travel+.001,.015):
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
