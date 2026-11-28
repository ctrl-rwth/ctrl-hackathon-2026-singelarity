"""First G1 seating task: press an aligned, partially inserted slab straight down."""

import argparse

import mujoco
import numpy as np

from .g1_scene import RIM, run_demo
from .raised_edge import PANEL, RaisedEdge, build, model_directory

START = 100
LEG = 80
END = 700  # 7 seconds. Score the final second with the hands clear.


def aligned_model(directory):
    m = build(directory)
    # The default mesh proxy leaves 2 mm clearance at each side. Include the
    # fibres at the two sides of the near end in soft contact with the wood.
    rails = {m.geom(f"{PANEL}_long_rail_{side}").id for side in (-1, 1)}
    ends = {m.geom(f"base_0_{lane}").id for lane in (0, 2)}
    for i, (a, b) in enumerate(zip(m.pair_geom1, m.pair_geom2)):
        if (a in rails and b in ends) or (b in rails and a in ends):
            m.pair_margin[i] = 0.0021
    return m


class AlignedPress(RaisedEdge):
    def __init__(self, model, rise_mm, press):
        self.rise = rise_mm / 1000
        self.press = press
        super().__init__(model, "press", 0)

    def arm_path(self, aim_shift):
        # Seed the same wrist orientation and mirrored stance as raised-edge.
        super().arm_path(aim_shift)
        down = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
        poses = []
        for z in (0.99, 0.86, 0.79, 0.785, 0.785, 0.99):
            self.solve_right_and_mirror(-0.56, z, down, 4)
            poses.append(self.ik.qpos[self.qpos_addresses].copy())
        return np.array(poses)

    def reset(self):
        super().reset()
        m, d = self.model, self.data
        j = m.joint("slab_free").qposadr[0]
        floor = m.geom(self.backing)
        floor_z = d.body(PANEL).xpos[2] + floor.pos[2] + floor.size[2]
        half_length = (
            m.geom(f"{PANEL}_end_rail_1").pos[0]
            - m.geom(f"{PANEL}_end_rail_1").size[0]
            - 0.002
        )
        d.qpos[j + 2] = (floor_z + RIM + self.rise) / 2
        mujoco.mju_axisAngle2Quat(
            d.qpos[j + 3 : j + 7],
            np.array([0.0, 1.0, 0.0]),
            self.rise / (2 * half_length),
        )
        mujoco.mj_forward(m, d)
        self.hold_ok = True

    def step(self):
        if self.press and START <= self.tick < START + 5 * LEG:
            k, i = divmod(self.tick - START, LEG)
            self.data.ctrl[:] = self.poses[k] + (self.poses[k + 1] - self.poses[k]) * (
                i / (LEG - 1)
            )
        self.advance_physics()
        self.tick += 1
        if self.tick == START:
            self.initial = self.edge_mm()[1]
            partners, _ = self.slab_contacts()
            if (
                self.initial < 5
                or self.backing not in partners
                or partners & self.robot_geoms
            ):
                self.failure = "Expected a raised slab partly on the backing and clear of the robot."
        if START < self.tick <= START + 5 * LEG:
            _, forces = self.slab_contacts()
            self.loaded_ticks += int(np.min(forces) > 1)
        if self.tick > END - 100:
            partners, _ = self.slab_contacts()
            self.hold_ok &= self.check_seating(PANEL)[0] and not (
                partners & self.robot_geoms
            )
        self.done = self.tick == END

    def report(self):
        passed = (
            self.done
            and not self.failure
            and self.hold_ok
            and (not self.press or self.loaded_ticks >= 10)
        )
        print(
            f"{'press' if self.press else 'wait'} | start {self.initial:.1f} mm | final {self.edge_mm()[1]:.1f} mm"
            f" | two-hand load {self.loaded_ticks / 100:.2f} s | seated {bool(passed)}"
        )
        return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--watch", choices=("press", "wait"))
    args = parser.parse_args()
    model = aligned_model(model_directory(args.model_dir))
    if args.watch:
        sim = AlignedPress(model, 20, args.watch == "press")
        run_demo(
            sim,
            False,
            END / 100,
            "Aligned two-hand press",
            [-0.4, 0.53, 0.80],
            (1.5, 135, -27),
        )
    else:
        for rise in (12, 20, 28):
            for press in (False, True):
                sim = AlignedPress(model, rise, press)
                while not sim.done and not sim.failure:
                    sim.step()
                if sim.failure or sim.data.warning.number.any():
                    raise RuntimeError(sim.failure or "Unstable physics")
                sim.report()
