"""Rehearse a short-end approach in joint space against the observed slab."""
import mujoco
import numpy as np


def _connect_tree(start, goal, limits, clear_segment):
    # Bidirectional RRT-Connect. Keep a fixed sampler for reproducible
    # comparisons across stances and use the same swept check on every edge.
    rng = np.random.default_rng(7)
    trees = [([start], [-1]), ([goal], [-1])]
    def extend(tree, target):
        nodes, parents = tree
        parent = int(np.argmin(np.linalg.norm(np.asarray(nodes)-target, axis=1)))
        delta = target-nodes[parent]
        ratio = min(1., .38/max(np.max(abs(delta)), 1e-9))
        next_q = nodes[parent] + ratio*delta
        if not clear_segment(nodes[parent], next_q):
            return None, False
        parents.append(parent)
        nodes.append(next_q)
        return len(nodes)-1, ratio == 1.
    def chain(tree, leaf):
        nodes, parents = tree
        route = []
        while leaf >= 0:
            route.append(nodes[leaf])
            leaf = parents[leaf]
        return route[::-1]
    for index in range(240):
        a = index % 2
        u = rng.random()
        center = (1.-u)*start + u*goal
        sample = np.clip(center+rng.normal(0., .9, len(start)), *limits.T)
        leaf, _ = extend(trees[a], sample)
        if leaf is None:
            continue
        meet = trees[a][0][leaf]
        while True:
            other, joined = extend(trees[1-a], meet)
            if other is None:
                break
            if joined:
                first, second = chain(trees[a],leaf), chain(trees[1-a],other)
                if a == 1:
                    first, second = second, first
                route = first+second[-2::-1]
                # Remove intermediate samples when a direct segment is clear.
                result = []
                i = 0
                while i < len(route)-1:
                    j = len(route)-1
                    while j > i+1 and not clear_segment(route[i],route[j]):
                        j -= 1
                    result.append(route[j])
                    i = j
                return result
    return None


def approach_face(gym, grid, targets, goal, path, row, *, active=None):
    arms = np.concatenate(gym.arm)
    addresses = gym.qpos_addresses[arms]
    start = gym.data.ctrl[arms].copy()
    ik = gym.ik
    ik.qpos[:] = gym.data.qpos
    limits = gym.model.jnt_range[gym.joints[arms]]
    if active is not None:
        parked = np.repeat(~active, [len(arm) for arm in gym.arm])
        limits[parked] = start[parked, None]

    model = gym.model
    distal = [geom for shapes in grid.hands for geom, _, _ in shapes]
    fixture = gym.tray_geoms | {i for i in range(model.ngeom)
                               if model.geom(i).name.startswith("stand")}
    moving, fixed = np.array([(g,t) for g in distal for t in sorted(fixture)]).T
    moving = np.r_[moving, gym.joint_guard.a]
    fixed = np.r_[fixed, gym.joint_guard.b]
    margin = .018
    bounding = (margin + model.geom_rbound[moving] + model.geom_rbound[fixed])**2
    obstruction = None

    def clear_segment(a, b):
        nonlocal obstruction
        count = max(1, int(np.ceil(max(abs(b-a))/.065)))
        for t in np.linspace(0., 1., count+1):
            ik.qpos[addresses] = (1-t)*a + t*b
            mujoco.mj_kinematics(gym.model, ik)
            for hand in range(2):
                palm, other, link = grid.gaps(ik, hand)
                if min(palm,other) < margin:
                    obstruction = "palm" if palm < other else link
                    return False
            # Reserve tracking margin around both the calibrated fixture and G1 links.
            delta = ik.geom_xpos[moving] - ik.geom_xpos[fixed]
            for pair in np.flatnonzero(np.einsum("ij,ij->i", delta, delta) < bounding):
                g, tgeom = moving[pair], fixed[pair]
                if mujoco.mj_geomDistance(model, ik, g, tgeom, margin, None) < margin:
                    obstruction = model.geom(tgeom).name or model.body(model.geom_bodyid[tgeom]).name
                    return False
        return True

    for label, configuration in (("initial", start), ("outside", goal)):
        if not clear_segment(configuration, configuration):
            row["result"] = f"{label} pose blocked in rehearsal"
            row["obstruction"] = obstruction
            return False

    # Rehearse the straight joint path, then paths that bend the elbows and
    # spread the shoulders during transit. The selected path ends at the same pose.
    routes = [[goal]]
    for pitch, spread, bend in ((-.55,.25,.45),(-.9,.45,.8),(-.6,.60,1.2),
                                (-1.1,.25,1.2),(0.,.60,.65),(-.4,.80,.35)):
        mid = ((start+goal)/2).reshape(2,-1)
        mid[:,0] += pitch
        mid[:,1] += [spread,-spread]
        mid[:,3] += bend
        mid = np.clip(mid.ravel(), *limits.T)
        routes.append([mid, goal])

    for i, route in enumerate(routes):
        if all(clear_segment(a,b) for a,b in zip([start]+route[:-1], route)):
            row["joint_route"] = i
            break
    else:
        route = _connect_tree(start, goal, limits, clear_segment)
        if route is None:
            row["obstruction"] = obstruction
            row["result"] = "no clear approach path"
            return False
        row["joint_route"] = "rrt-connect"
    row["joint_waypoints"] = len(route)

    for joints in route:
        initial = gym.data.ctrl.copy()
        count = max(1,int(np.ceil(max(abs(joints-initial[arms]))/.16)))
        for t in np.linspace(0.,1.,count+1)[1:]:
            path.append(gym.data.ctrl.copy())
            command = initial.copy()
            command[arms] += t*(joints-initial[arms])
            gym.move_joints(command, 400, increment=.18)
    error = np.linalg.norm(gym.data.site_xpos[gym.palms]-targets,axis=1)
    row["outside_error_mm"] = (error*1000).round(1).tolist()
    return max(error if active is None else error[active]) < .022
