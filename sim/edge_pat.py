"""Short-end G1 skill driven by visible edge position and top-surface heights."""

import numpy as np

from .palm_slide import slide_palms


def push_or_pat(gym, renderer, budget, *, allow_pat=True, tuck=False, trace=None):
    sign = -1 if gym.stance == "left-end" else 1
    log = [] if trace is None else trace
    gym.peak_hand = np.zeros(2)
    gym.peak_tray = 0.
    rotations = gym.orientation.copy()
    waypoints = []

    def go(targets, max_segments=8, increment=.20):
        # Interpolate from the encoder pose; a waypoint is complete only when
        # both palms reach it. The common joint guard grades every physics tick.
        for _ in range(max_segments):
            waypoints.append(gym.data.ctrl.copy())
            gym.move(targets, ticks=400, orientation=rotations, increment=increment)
            if max(np.linalg.norm(gym.data.site_xpos[gym.palms]-targets, axis=1)) < .025:
                return True
        return False

    last_pat_height = None
    last_push_offset = None
    for _ in range(budget):
        center, yaw, points, heights = gym.survey(renderer)
        relative = points-gym.target
        end = (sign*relative[:,0] > .44) & (sign*relative[:,0] < .58)
        middle = abs(relative[:,0]) < .12
        if min(end.sum(), middle.sum()) < 20:
            log.append(dict(action="insufficient edge visibility"))
            break
        high = np.median(heights[end])
        middle_z = np.median(heights[middle])
        proud = high-gym.rim
        if proud < .012:
            log.append(dict(action="edge level", edge_mm=round(proud*1000,1)))
            break
        if last_pat_height is not None and high > last_pat_height-.003:
            log.append(dict(action="pat stalled", edge_mm=round(proud*1000,1)))
            break
        over_opening = (abs(center[0]-gym.target[0]) < .060
                        and abs(center[1]-gym.target[1]) < .035 and abs(yaw)<.075)
        pat = allow_pat and over_opening and high-middle_z > .024
        offset = abs(center[0]-gym.target[0])
        if allow_pat and not pat and last_push_offset is not None and offset > last_push_offset-.003:
            log.append(dict(action="push stalled", offset_mm=round(1000*offset, 1)))
            break
        for side in (0, 1):
            roll = -.35 if pat else .20
            angle = (roll if side == 0 else -roll)*(-sign)
            c, s = np.cos(angle), np.sin(angle)
            rotations[side] = np.array([[1,0,0],[0,c,-s],[0,s,c]]) @ gym.orientation[side]
        row = dict(action="pat" if pat else "push", edge_mm=round(proud*1000,1),
                   middle_mm=round((middle_z-gym.rim)*1000,1))
        log.append(row)
        x = sign*.575 if pat else center[0]-gym.target[0]+sign*.595
        spacing = .185 if pat else .105
        if pat and tuck:
            x, spacing = sign*.555, .225
            row["action"] = "press and tuck"
        xy = gym.target + np.array([[x,-sign*spacing],[x,sign*spacing]])
        hover = np.column_stack((xy, np.full(2, high+.09)))
        waypoints.clear()
        row["phase"] = "approach"
        if not go(hover):
            for command in reversed(waypoints):
                gym.move_joints(command, 400, increment=.20)
            row["result"] = "hover unreachable"
            break
        touch = hover.copy()
        touch[:,2] = high-.022
        descent_segments = 8
        if pat:
            touch[:,2] = high + (-.010 if tuck else .010)
            descent_segments = 3 if tuck else 1
        row["phase"] = "descent"
        gym.peak_hand[:] = 0
        initial_impulse = gym.joint_guard.contact_impulse.copy()
        try:
            reached = go(touch, max_segments=descent_segments)
        finally:
            impulse = gym.joint_guard.contact_impulse - initial_impulse
            row["descent_impulse_Ns"] = dict(zip(("hand_total", "palm_link", "thumb_links"), impulse.round(4).tolist()))
            row["descent_peak_normal_N"] = gym.peak_hand.round(2).tolist()
        if pat and tuck:
            # Translate the loaded palms toward the opening by the observed
            # overhang. Preserve the far edge that is already down.
            row["phase"] = "inward stroke"
            before = gym.data.site_xpos[gym.palms].copy()
            inward = np.clip(sign*(center[0]-gym.target[0]), 0., .040)
            row["requested_inward_mm"] = round(1000*inward, 1)
            stroke = before.copy()
            stroke[:,0] -= sign*inward
            row["stroke_steps"] = []
            reached = slide_palms(gym, stroke, np.array([[-sign,0,0]]*2), waypoints, row["stroke_steps"])
            delta = gym.data.site_xpos[gym.palms] - before
            row["achieved_inward_mm"] = (-1000*sign*delta[:,0]).round(1).tolist()
        if not pat and reached:
            touch[:,0] -= sign*.035
            go(touch)
        row["phase"] = "withdrawal"
        # Retrace the guarded approach to park. Straight joint interpolation
        # from the hover to park brought the two thumbs together.
        for command in reversed(waypoints):
            gym.move_joints(command, 400, increment=.20)
        row["result"] = "waypoint reached" if reached else "waypoint missed"
        gym.advance(250)
        if pat:
            _, _, after_xy, after_z = gym.survey(renderer)
            distance = sign*(after_xy[:,0]-gym.target[0])
            patch = (distance > .44) & (distance < .58)
            if patch.sum() < 20:
                row["result"] = "edge obscured after withdrawal"
                break
            row["after_edge_mm"] = round(1000*(np.median(after_z[patch])-gym.rim), 1)
            if tuck and inward > .005 and np.min(-sign*delta[:,0]) < .5*inward:
                row["result"] = "inward stroke stalled"
                break
            last_pat_height = high
        else:
            last_push_offset = offset
    return log
