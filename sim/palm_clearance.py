"""Estimate which hand link will touch a visible slab patch first."""
import itertools

import mujoco
import numpy as np


def hand_meshes(gym):
    hands = []
    directions = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    directions = directions[directions.any(axis=1)]
    model = gym.model
    for hand, side in enumerate(("left", "right")):
        shapes = []
        for geom, body in enumerate(model.geom_bodyid):
            name = model.body(body).name
            if not model.geom_contype[geom] or not (geom in gym.hand_geoms[hand] or
                    name.startswith((side+"_wrist", side+"_elbow"))):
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

    def __init__(self, gym, xy, z, *, pad_cells=0):
        self.origin = xy.min(axis=0) - (1+pad_cells)*self.cell
        index = np.floor((xy-self.origin)/self.cell).astype(int)
        self.height = np.full(index.max(axis=0)+2+pad_cells, -np.inf)
        np.maximum.at(self.height, tuple(index.T), z)
        if pad_cells:
            padded = np.pad(self.height, pad_cells, constant_values=-np.inf)
            width = 2*pad_cells+1
            windows = np.lib.stride_tricks.sliding_window_view(padded, (width,width))
            self.height = windows.max(axis=(-1,-2))
        self.hands = hand_meshes(gym)

    def gaps(self, data, hand):
        palm = other = np.inf
        lowest = None
        for geom, name, hull in self.hands[hand]:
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


def plan_contact(gym, grid, hand, xy, surface):
    base = gym.orientation[hand]
    best = None
    for pitch, roll, yaw in itertools.product(
            (0., -.8, .8, -1.45, 1.45), (0., -.8, .8, -1.45, 1.45), (0., -1.5, 1.5)):
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        rotation = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]]) @ np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]) @ np.array([[cr,0,sr],[0,1,0],[-sr,0,cr]]) @ base
        gym.ik.qpos[:] = gym.data.qpos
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
        error = np.linalg.norm(gym.ik.site_xpos[gym.palms[hand]]-goal)
        cost = 3*max(.010-(other-palm), 0.) + abs(palm+.001) + error
        if best is None or cost < best[0]:
            best = cost, rotation, goal[2], dict(palm_gap_mm=round(1000*palm,1),
                other_gap_mm=round(1000*other,1) if np.isfinite(other) else None,
                angles_rad=[pitch,roll,yaw], closest_other=link, reach_error_mm=round(1000*error,1))
    return best
