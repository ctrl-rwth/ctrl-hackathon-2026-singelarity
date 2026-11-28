"""Read the two near-edge heights from a calibrated overhead RGB-D camera."""

import mujoco
import numpy as np

from .g1_scene import RIM


def read_edges(sim):
    camera = sim.model.camera("edge_depth")
    h, w = 240, 320
    opts = mujoco.MjvOption()
    opts.sitegroup[:] = 0
    with mujoco.Renderer(sim.model, height=h, width=w) as renderer:
        renderer.update_scene(sim.data, camera="edge_depth", scene_option=opts)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render()
    # The camera is world-fixed and looks straight down. Reconstruct the
    # footprint of each pixel using the calibrated vertical field of view.
    rows, cols = np.indices(depth.shape)
    focal = h / (2 * np.tan(np.deg2rad(float(camera.fovy[0])) / 2))
    x = camera.pos[0] + (cols + .5 - w/2) * depth / focal
    y = camera.pos[1] - (rows + .5 - h/2) * depth / focal
    near_end = (x > -.57) & (x < -.44)
    across = y - camera.pos[1]
    # Frame calibration supplies the horizontal rim plane; a high slab can
    # occlude the rim. Reject the cool or white robot surface in each window.
    warm = rgb[:, :, 0] > 1.10 * rgb[:, :, 2]
    reference = camera.pos[2] - RIM
    heights = {}
    for side, sign in (("left", 1), ("right", -1)):
        window = near_end & (sign * across > .165) & (sign * across < .221)
        sample = depth[window & warm]
        if sample.size < 40:
            return None
        heights[side] = round(float(1000 * (reference - np.median(sample))), 1)
    return heights
