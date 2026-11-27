"""Lift or transfer a free insulation slab using opposing G1 hand contacts."""

import argparse
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .g1_scene import G1Scene, RIM, TURN, add_robot, run_demo
from .panel_scene import scene_xml, vec
from .reach_demo import model_directory


REST_TOP = 0.900
FINISH = 7.0
HOLD_START = 4.5
LOOKAT = (0, 0.445, 1.025)
CAMERA = (1.03, 146, 1)


def build(directory):
    scene = scene_xml(RIM, split_stands=True)
    world = scene.find("worldbody")
    ET.SubElement(
        scene.find("asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".26 .29 .32",
        rgb2=".11 .13 .15",
        width="128",
        height="768",
    )
    source = np.fromstring(world.find("body[@name='panel_2']").get("pos"), sep=" ")
    # Rests expose the underside of the stock slab between two crosspieces.
    backing = world.find(".//geom[@name='panel_2_backing']")
    floor = source[2] + float(backing.get("pos").split()[2]) + float(backing.get("size").split()[2])
    half_height = (REST_TOP - floor) / 2
    for i, x in enumerate((-0.22, 0.22)):
        ET.SubElement(
            world,
            "geom",
            name=f"stock_rest_{i}",
            material="timber",
            type="box",
            pos=vec((x, source[1], floor + half_height)),
            size=vec((0.045, 0.22, half_height)),
        )
    world.find("body[@name='slab']").set("pos", vec((source[0], source[1], REST_TOP + 0.061)))
    world.remove(world.find("body[@name='slab_handle']"))
    equality = scene.find("equality")
    equality.remove(equality.find("weld[@name='slab_hold']"))
    add_robot(scene, directory)
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


def blend(t, start, end):
    u = np.clip((t - start) / (end - start), 0.0, 1.0)
    return u * u * (3 - 2 * u)


class Pickup(G1Scene):
    def __init__(self, model):
        super().__init__(model)
        self.jac_pos = np.zeros((3, model.nv))
        self.jac_rot = np.zeros_like(self.jac_pos)
        self.digit_geoms = {
            g
            for hand in self.hand_geoms
            for g in hand
            if not model.body(model.geom_bodyid[g]).name.endswith("hand_base_link")
        }
        # In the waist frame, open fingers point forward. Roll the lower palm up.
        palm_down = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        c, s = np.cos(-0.35), np.sin(-0.35)
        lower_pitch = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        c, s = np.cos(0.5), np.sin(0.5)
        upper_yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        self.rotations = [lower_pitch @ palm_down @ np.diag([-1, 1, -1]), upper_yaw @ palm_down]
        self.reset()

    def reset(self):
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        mujoco.mj_resetData(model, self.ik)
        self.ik.qpos[self.qpos_addresses[self.pitch]] = 0.35
        for side, arm in enumerate(self.arm):
            self.ik.qpos[self.qpos_addresses[arm]] = [-0.5, 0.2 * (1 - 2 * side), 0, 1.4, 0, 0, 0]
        # Solve a collision-free initial approach posture before starting the clock.
        for _ in range(12):
            self.command(0.0)
        data.qpos[self.qpos_addresses] = data.ctrl
        mujoco.mj_forward(model, data)
        self.initial_z = data.body("slab").xpos[2]
        self.min_lift = np.inf
        self.min_force = np.full(2, np.inf)
        self.held = 0.0
        self.failure = None

    def position_palm(self, side, target):
        model, ik = self.model, self.ik
        arm, site = self.arm[side], self.palms[side]
        joints = self.joints[arm]
        q, dofs = self.qpos_addresses[arm], model.jnt_dofadr[joints]
        lo, hi = model.jnt_range[joints].T
        for _ in range(25):
            mujoco.mj_kinematics(model, ik)
            mujoco.mj_comPos(model, ik)
            quat, angle = np.empty(4), np.empty(3)
            rotation = self.rotations[side] @ ik.site_xmat[site].reshape(3, 3).T
            mujoco.mju_mat2Quat(quat, rotation.ravel())
            mujoco.mju_quat2Vel(angle, quat, 1.0)
            error = np.r_[target - ik.site_xpos[site], 0.15 * angle]
            if np.linalg.norm(error) < 0.0003:
                break
            mujoco.mj_jacSite(model, ik, self.jac_pos, self.jac_rot, site)
            jacobian = np.vstack((self.jac_pos[:, dofs], 0.15 * self.jac_rot[:, dofs]))
            # Re-solve using the remaining joints when a step hits an angular limit.
            free = np.ones(len(arm), dtype=bool)
            for _ in arm:
                jac = jacobian[:, free]
                delta = np.zeros(len(arm))
                delta[free] = jac.T @ np.linalg.solve(jac @ jac.T + 0.00008 * np.eye(6), error)
                blocked = ((ik.qpos[q] < lo + 0.0001) & (delta < 0)) | (
                    (ik.qpos[q] > hi - 0.0001) & (delta > 0)
                )
                if not blocked.any():
                    break
                free[blocked] = False
            if np.linalg.norm(delta) < 1e-7:
                break
            ik.qpos[q] = np.clip(ik.qpos[q] + delta * min(1.0, 0.18 / max(abs(delta))), lo, hi)

    @staticmethod
    def pickup_targets(t):
        advance, squeeze, lift = blend(t, 0.3, 1.6), blend(t, 1.7, 2.7), blend(t, 3.0, 4.45)
        lower = [0.47 - (1 - advance) * 0.29, 0.015, REST_TOP - 0.073 + 0.069 * squeeze + 0.16 * lift]
        upper = [0.415 - (1 - advance) * 0.16, -0.015, REST_TOP + 0.23 - 0.09 * squeeze + 0.16 * lift]
        return np.array(lower), np.array(upper), squeeze

    def command(self, t):
        lower, upper, squeeze = self.pickup_targets(t)
        self.drive_hands(lower, upper, TURN, squeeze)

    def drive_hands(self, lower, upper, yaw, squeeze):
        self.position_palm(0, lower)
        self.position_palm(1, upper)
        self.data.ctrl[:] = self.ik.qpos[self.qpos_addresses]
        self.data.ctrl[self.yaw] = yaw
        for motor in self.fingers:
            fraction = 0.3 if self.model.actuator(motor).name.startswith("L_") else 0.6
            self.data.ctrl[motor] = self.model.actuator_ctrlrange[motor, 1] * fraction * squeeze

    def verify_hold(self):
        model, data = self.model, self.data
        force = np.zeros(2)
        digit_contact = [False, False]
        wrench = np.zeros(6)
        for i, contact in enumerate(data.contact):
            a, b = contact.geom
            if a not in self.slab_geoms and b not in self.slab_geoms:
                continue
            other = b if a in self.slab_geoms else a
            side = next((k for k, hand in enumerate(self.hand_geoms) if other in hand), None)
            mujoco.mj_contactForce(model, data, i, wrench)
            if np.linalg.norm(wrench[:3]) < 0.001:
                continue
            if side is None:
                self.failure = "The slab still has load-bearing contact outside the two hands."
                return
            digit_contact[side] |= other in self.digit_geoms
            # MuJoCo reports the force on geom 2 in the contact frame.
            vertical = (wrench[:3] @ contact.frame.reshape(3, 3))[2]
            force[side] += vertical if b in self.slab_geoms else -vertical
        opposing = force * [1, -1]
        rise = data.body("slab").xpos[2] - self.initial_z
        if not all(digit_contact) or min(opposing) < 1.0 or rise < 0.10:
            self.failure = "Lost the opposing finger contacts or the required 10 cm lift."
            return
        self.min_force = np.minimum(self.min_force, opposing)
        self.min_lift = min(self.min_lift, rise)
        self.held += model.opt.timestep

    def verify_step(self):
        if self.data.time >= HOLD_START:
            self.verify_hold()

    def step(self):
        model, data = self.model, self.data
        self.command(data.time)
        for _ in range(5):
            data.qfrc_applied[self.robot_dofs] = data.qfrc_bias[self.robot_dofs]
            mujoco.mj_step(model, data)
            self.verify_step()
            if self.failure:
                break
        mujoco.mj_forward(model, data)

    def report(self):
        if self.failure:
            print(f"FAIL at {self.data.time:.2f} s | {self.failure}", flush=True)
            return False
        passed = (
            self.held >= FINISH - HOLD_START - 0.005
            and np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and not self.data.warning.number.any()
        )
        print(
            f"{'PASS' if passed else 'FAIL'} | hands-only hold {self.held:.2f} s | "
            f"minimum center lift {self.min_lift * 100:.1f} cm | minimum vertical hand forces "
            f"{self.min_force[0]:.1f} N up, {self.min_force[1]:.1f} N down | "
            f"MuJoCo warnings {self.data.warning.number.sum()}",
            flush=True,
        )
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    sim = Pickup(build(model_directory(args.model_dir)))
    return run_demo(sim, args.headless, FINISH, "Two-hand contact pickup", LOOKAT, CAMERA)


if __name__ == "__main__":
    raise SystemExit(main())
