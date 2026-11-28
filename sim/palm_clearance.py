"""Estimate which hand link will touch a visible slab patch first."""
import itertools

import mujoco
import numpy as np


def hand_meshes(gym, *, include_shoulders=False):
    hands = []
    directions = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    directions = directions[directions.any(axis=1)]
    model = gym.model
    for hand, side in enumerate(("left", "right")):
        shapes = []
        for geom, body in enumerate(model.geom_bodyid):
            name = model.body(body).name
            shoulder = include_shoulders and name.startswith(side+"_shoulder")
            if not model.geom_contype[geom] or not (geom in gym.hand_geoms[hand] or shoulder or
                    name.startswith((side+"_wrist", side+"_elbow"))):
                continue
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                radius, half_length = model.geom_size[geom,:2]
                angles = np.linspace(0., 2*np.pi, 16, endpoint=False)
                ring = radius*np.column_stack((np.cos(angles), np.sin(angles)))
                axial = np.full(len(ring), half_length)
                hull = np.vstack((np.column_stack((ring, axial)), np.column_stack((ring, -axial))))
                shapes.append((geom, name, hull))
                continue
            mesh = model.geom_dataid[geom]
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"Expected a collision mesh for {name}")
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            hull = vertices[np.unique(np.argmax(vertices @ directions.T, axis=0))]
            shapes.append((geom, name, hull))
        hands.append(shapes)
    return hands


class SlabClearance:
    """Overhead depth samples in a 15 mm grid, queried with robot mesh points."""
    cell = .015

    def __init__(self, gym, xy, z, *, pad_cells=0, include_shoulders=False):
        self.origin = xy.min(axis=0) - (1+pad_cells)*self.cell
        index = np.floor((xy-self.origin)/self.cell).astype(int)
        self.height = np.full(index.max(axis=0)+2+pad_cells, -np.inf)
        np.maximum.at(self.height, tuple(index.T), z)
        self.observed_height = self.height
        if pad_cells:
            padded = np.pad(self.height, pad_cells, constant_values=-np.inf)
            width = 2*pad_cells+1
            windows = np.lib.stride_tricks.sliding_window_view(padded, (width,width))
            self.height = windows.max(axis=(-1,-2))
        self.slide_angles = {}
        self.hands = hand_meshes(gym, include_shoulders=include_shoulders)

        if include_shoulders:
            fixtures = sorted(gym.tray_geoms | {g for g in range(gym.model.ngeom)
                                                if gym.model.geom(g).name.startswith("stand")})
            pairs = [(side, geom, fixture) for side, shapes in enumerate(self.hands)
                     for geom, _, _ in shapes for fixture in fixtures]
            self.fixture_side, self.moving, self.fixture = np.array(pairs).T
            radii = gym.model.geom_rbound
            self.fixture_bound = (radii[self.moving] + radii[self.fixture] + .012)**2

    def near_fixture(self, model, data, hand=None, *, link_name=False):
        delta = data.geom_xpos[self.moving] - data.geom_xpos[self.fixture]
        near = np.einsum("ij,ij->i", delta, delta) < self.fixture_bound
        if hand is not None:
            near &= self.fixture_side == hand
        candidates = np.flatnonzero(near)
        for pair in candidates:
            geom, fixture = self.moving[pair], self.fixture[pair]
            if mujoco.mj_geomDistance(model, data, geom, fixture, .012, None) < .012:
                name = model.geom(fixture).name
                if link_name:
                    return name, model.body(model.geom_bodyid[geom]).name
                return name
        return None

    def face_obstruction(self, data, hand, margin=.018):
        """Check all non-palm links against observed depth columns."""
        offsets = np.arange(-int(np.ceil(margin/self.cell)), int(np.ceil(margin/self.cell))+1)
        neighbors = np.array(list(itertools.product(offsets, repeat=2)))
        for geom, name, hull in self.hands[hand]:
            if name.endswith("hand_base_link"):
                continue
            points = hull @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]
            cell_xy = (points[:,:2] - self.origin) / self.cell
            idx = np.floor(cell_xy).astype(int)[:,None,:] + neighbors
            valid = ((idx >= 0) & (idx < self.observed_height.shape)).all(axis=2)
            sample, n = np.nonzero(valid)
            cells = idx[sample,n]
            top = self.observed_height[cells[:,0],cells[:,1]]
            dz = np.maximum(points[sample,2]-top, 0.)
            dxy = self.cell*np.maximum(abs(cell_xy[sample] - cells - .5)-.5, 0.)
            if np.any(np.sum(dxy*dxy, axis=1) + dz*dz < margin**2):
                return name
        return None

    def gaps(self, data, hand, *, protected_only=False):
        palm = other = np.inf
        lowest = None
        for geom, name, hull in self.hands[hand]:
            if protected_only and name.startswith(("L_", "R_")) and "thumb" not in name and not name.endswith("hand_base_link"):
                continue
            points = hull @ data.geom_xmat[geom].reshape(3,3).T + data.geom_xpos[geom]
            idx = np.floor((points[:,:2]-self.origin)/self.cell).astype(int)
            valid = ((idx>=0) & (idx<self.height.shape)).all(axis=1)
            if not valid.any():
                continue
            gap = np.min(points[valid,2]-self.height[tuple(idx[valid].T)])
            if name.endswith("hand_base_link"):
                palm = min(palm, gap)
            elif gap < other:
                other, lowest = gap, name
        return palm, other, lowest


def _rotation(base, pitch, roll, yaw):
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]]) @ np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]) @ np.array([[cr,0,sr],[0,1,0],[-sr,0,cr]]) @ base


def _palm_down_angles(gym, grid, hand):
    site = gym.palms[hand]
    local = []
    for geom, name, hull in grid.hands[hand]:
        if name.startswith(("L_", "R_")):
            world = hull @ gym.data.geom_xmat[geom].reshape(3,3).T + gym.data.geom_xpos[geom]
            vertices = (world-gym.data.site_xpos[site]) @ gym.data.site_xmat[site].reshape(3,3)
            if name.endswith("hand_base_link"):
                palm = vertices
            else:
                local.extend(vertices)
    fingers = np.array(local)
    candidates = []
    for pitch, roll in itertools.product(np.linspace(-np.pi, np.pi, 12, endpoint=False), repeat=2):
        vertical = _rotation(gym.orientation[hand], pitch, roll, 0.)[2]
        lead = (fingers @ vertical).min() - (palm @ vertical).min()
        if lead > .006:
            candidates.append((lead, pitch, roll))
    return [(pitch, roll, yaw) for _, pitch, roll in sorted(candidates, reverse=True)[:12]
            for yaw in (0., -.9, .9, -2., 2.)]


def plan_contact(gym, grid, hand, xy, surface, *, check_hover=False, palm_only=False):
    base = gym.orientation[hand]
    best = None
    angles = itertools.product((0., -.8, .8, -1.45, 1.45),
                               (0., -.8, .8, -1.45, 1.45), (0., -1.5, 1.5))
    if check_hover:
        if hand not in grid.slide_angles:
            grid.slide_angles[hand] = _palm_down_angles(gym, grid, hand)
        angles = itertools.chain(grid.slide_angles[hand], angles)
    for pitch, roll, yaw in angles:
        rotation = _rotation(base, pitch, roll, yaw)
        gym.ik.qpos[:] = gym.data.qpos
        hover_error = 0.
        hover_joints = None
        if check_hover:
            for lift in (.16, .105):
                hover = np.r_[xy, surface+lift]
                gym.solve_palm(hand, hover, rotation)
                mujoco.mj_kinematics(gym.model, gym.ik)
                hover_error = max(hover_error, np.linalg.norm(gym.ik.site_xpos[gym.palms[hand]]-hover))
            hover_joints = gym.ik.qpos[gym.qpos_addresses[gym.arm[hand]]].copy()
            if (hover_error > .025 or min(grid.gaps(gym.ik, hand)[:2]) < .020
                    or grid.near_fixture(gym.model, gym.ik, hand) is not None):
                continue
        goal = np.r_[xy, surface+.045]
        gym.solve_palm(hand, goal, rotation)
        mujoco.mj_kinematics(gym.model, gym.ik)
        palm, _, _ = grid.gaps(gym.ik, hand)
        if not np.isfinite(palm):
            continue
        goal[2] = gym.ik.site_xpos[gym.palms[hand],2]-palm-.001
        gym.solve_palm(hand, goal, rotation)
        mujoco.mj_kinematics(gym.model, gym.ik)
        palm, other, link = grid.gaps(gym.ik, hand)
        if not np.isfinite(palm):
            continue
        if check_hover and (grid.near_fixture(gym.model, gym.ik, hand) is not None
                            or grid.gaps(gym.ik, hand, protected_only=True)[1] < .012):
            continue
        if palm_only and (abs(palm) > .006 or other-palm < .012 or grid.face_obstruction(gym.ik, hand)):
            continue
        error = np.linalg.norm(gym.ik.site_xpos[gym.palms[hand]]-goal)
        cost = 3*max(.010-(other-palm), 0.) + abs(palm+.001) + error + hover_error
        if best is None or cost < best[0]:
            best = cost, rotation, goal[2], dict(palm_gap_mm=round(1000*palm,1),
                other_gap_mm=round(1000*other,1) if np.isfinite(other) else None,
                angles_rad=[pitch,roll,yaw], closest_other=link, reach_error_mm=round(1000*error,1))
            if check_hover:
                best = (*best, hover_joints)
    return best


def choose_slide_patches(gym, grid, points, z, xy, surface, plans, frame, *, end_tap=False):
    # Vary each palm patch independently along the visible near edge.
    # A patch can be reachable even when the adjacent wrist or elbow
    # would hit the overhang first.
    local_points = (points-gym.target) @ frame
    spans = (.075, .13, .18) if end_tap else (.13, .27)
    insets = (.012, .035, .065) if end_tap else (.035, .10, .16)
    patch_origin = gym.front_offset if end_tap and gym.stance == "front" else 0.
    for hand, side in enumerate((-1, 1)):
        for span in spans:
            x = patch_origin + side*span
            band = np.abs(local_points[:,0]-x) < .035
            if band.sum() < 30:
                continue
            edge = np.percentile(local_points[band,1], 4)
            for inset in insets:
                patch = gym.target + np.array([x, edge+inset]) @ frame.T
                values = z[np.linalg.norm(points-patch, axis=1)<.035]
                if len(values) < 8:
                    continue
                height = np.median(values)
                plan = plan_contact(gym, grid, hand, patch, height, check_hover=True, palm_only=end_tap)
                if plan is not None and (plans[hand] is None or plan[0] < plans[hand][0]):
                    plans[hand] = plan
                    xy[hand] = patch
                    surface[hand] = height
