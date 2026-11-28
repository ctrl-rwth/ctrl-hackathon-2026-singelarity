"""Carry and place the insulation using the G1's opposing hand contacts."""

import argparse
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .g1_pickup import HOLD_START, Pickup, blend, build as build_pickup
from .g1_scene import BOTTOM_CORNERS, G1Scene, RIM, SIDES, TURN, add_robot, run_demo
from .panel_scene import scene_xml
from .reach_demo import model_directory

FINISH = 17.0
GRIP_HEIGHT = RIM + 0.005


def build(directory):
    scene = scene_xml(RIM, split_stands=True)
    add_robot(scene, directory)
    for prefix, _, index in SIDES:
        ET.SubElement(
            scene.find("equality"),
            "weld",
            torquescale=".18",
            name=f"{prefix}_grasp",
            body1=f"{prefix}_hand_base_link",
            body2=f"section_{index}",
            active="false",
            solref=".008 1",
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


class Transfer(G1Scene):
    def __init__(self, model):
        super().__init__(model)
        self.grips = [model.equality(f"{p}_grasp").id for p, _, _ in SIDES]
        self.sections = [model.body(f"section_{i}").id for _, _, i in SIDES]
        self.reset()

    def reset(self):
        model, data = self.model, self.data
        self.joint_guard.reset()
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        self.radius = data.body("panel_2").xpos[1]
        self.spread = abs(data.xpos[self.sections[0], 0])
        self.turn_clearance = np.inf
        self.attached = False
        self.reference = None
        self.tilt = 0.0
        self.rotation_jacobian = np.zeros((3, model.nv))
        self.failure = None
        self.feedback = np.zeros(3)
        self.jac = np.zeros((3, model.nv))
        self.ik.qpos[:] = data.qpos
        self.ik.qpos[self.qpos_addresses[self.pitch]] = 0.45
        for arm in self.arm:
            self.ik.qpos[self.qpos_addresses[arm[3]]] = 0.6
        self.solve(RIM + 0.15)
        data.ctrl[:] = self.ik.qpos[self.qpos_addresses]
        data.ctrl[self.yaw] = TURN
        data.qpos[self.qpos_addresses] = data.ctrl
        mujoco.mj_forward(model, data)

    def solve(self, z):
        model, ik = self.model, self.ik
        for k, (arm, site) in enumerate(zip(self.arm, self.palms)):
            joints = self.joints[arm]
            q = self.qpos_addresses[arm]
            target = np.array([self.radius, (1 - 2 * k) * self.spread, z]) + self.feedback
            if self.reference is not None:
                target += self.reference[k][0]
            for _ in range(32):
                mujoco.mj_kinematics(model, ik)
                mujoco.mj_comPos(model, ik)
                err = target - ik.site_xpos[site]
                mujoco.mj_jacSite(model, ik, self.jac, self.rotation_jacobian, site)
                jac = self.jac[:, model.jnt_dofadr[joints]]
                if self.reference is not None:
                    current = ik.site_xmat[site].reshape(3, 3)
                    co, si = np.cos(self.tilt), np.sin(self.tilt)
                    desired = np.array([[co, 0, si], [0, 1, 0], [-si, 0, co]]) @ self.reference[k][1]
                    rot_err = 0.5 * np.cross(current.T, desired.T).sum(axis=0)
                    err = np.r_[err, 0.15 * rot_err]
                    jac = np.vstack((jac, 0.15 * self.rotation_jacobian[:, model.jnt_dofadr[joints]]))
                if np.linalg.norm(err) < 0.0003:
                    break
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.00008 * np.eye(len(err)), err)
                ik.qpos[q] = np.clip(ik.qpos[q] + np.clip(dq, -0.15, 0.15), *model.jnt_range[joints].T)

    def attach(self):
        model, data = self.model, self.data
        # Capture each measured palm-to-section transform without moving the slab.
        for eid in self.grips:
            a, b = model.eq_obj1id[eid], model.eq_obj2id[eid]
            model.eq_data[eid, 3:6] = data.xmat[a].reshape(3, 3).T @ (data.xpos[b] - data.xpos[a])
            inverse = np.empty(4)
            mujoco.mju_negQuat(inverse, data.xquat[a])
            mujoco.mju_mulQuat(model.eq_data[eid, 6:10], inverse, data.xquat[b])
            data.eq_active[eid] = True
        unturn = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        self.reference = []
        for k, site in enumerate(self.palms):
            nominal = np.array([self.radius, (1 - 2 * k) * self.spread, GRIP_HEIGHT])
            self.reference.append(
                (unturn @ data.site_xpos[site] - nominal, unturn @ data.site_xmat[site].reshape(3, 3))
            )
        self.attached = True

    def step(self):
        model, data = self.model, self.data
        t = data.time

        def blend(start, end):
            u = np.clip((t - start) / (end - start), 0.0, 1.0)
            return u * u * (3 - 2 * u)

        yaw = TURN * (1 - 2 * blend(4.5, 9.5))
        low = GRIP_HEIGHT
        z = (
            RIM
            + 0.15
            + (low - RIM - 0.15) * blend(0.4, 1.8)
            + 0.25 * blend(2.6, 4.3)
            - 0.25 * blend(10.4, 12.6)
            + 0.17 * blend(14, 15.5)
        )
        if 2.45 <= t < 2.6 and not self.attached and all(self.touching()):
            self.attach()
        if t >= 2.6 and not self.attached:
            self.failure = "Both hands did not contact the insulation."
        if 4.49 <= t <= 9.51:
            clearance = self.corners(self.bases, BOTTOM_CORNERS)[:, 2].min() - RIM
            self.turn_clearance = min(self.turn_clearance, clearance)
            if clearance <= 0:
                self.failure = "The slab did not clear the tray rims during the turn."
        if self.failure:
            return
        if t >= 13.7:
            data.eq_active[self.grips] = False
        if 9.5 < t < 13.7:
            # Trim wrist pitch and horizontal position using the observed slab in the
            # destination frame. A few millimetres of drift can snag a long edge.
            slab = data.body("slab")
            self.tilt = np.clip(self.tilt + 0.06 * slab.xmat.reshape(3, 3)[1, 2], -0.35, 0.35)
            error = data.body("panel_1").xpos - slab.xpos
            self.feedback[:2] = np.clip(
                self.feedback[:2] + 0.045 * np.array([-error[1], error[0]]), -0.05, 0.05
            )
        self.solve(z)
        data.ctrl[:] = self.ik.qpos[self.qpos_addresses]
        data.ctrl[self.yaw] = yaw
        data.ctrl[self.fingers] = (
            0.55 * model.actuator_ctrlrange[self.fingers, 1] * (blend(1.85, 2.4) - blend(13.7, 14.1))
        )
        for _ in range(5):
            data.qfrc_applied[self.robot_dofs] = data.qfrc_bias[self.robot_dofs]
            self.joint_guard.step(data)
        mujoco.mj_forward(model, data)

    def placement(self):
        data = self.data
        seated, base_error = self.check_seating()
        released = not data.eq_active[self.grips].any() and not any(self.touching())
        healthy = (
            np.isfinite(data.qpos).all()
            and np.isfinite(data.qvel).all()
            and not data.warning.number.any()
        )
        passed = self.attached and self.turn_clearance > 0 and seated and released and healthy
        return passed, base_error

    def report(self):
        if self.failure:
            print(self.failure, flush=True)
            return False
        passed, error = self.placement()
        print(
            f"{'PASS' if passed else 'FAIL'} | minimum clearance during turn "
            f"{self.turn_clearance * 100:.1f} cm | maximum base-to-backing error "
            f"{error * 1000:.2f} mm | MuJoCo warnings {self.data.warning.number.sum()}",
            flush=True,
        )
        return passed


class ContactTransfer(Pickup):
    turn_end = 8.3
    finish = 14.0

    def reset(self):
        self.xy_trim = np.zeros(2)
        self.yaw_trim = 0.0
        self.min_clearance = np.inf
        self.seated_time = 0.0
        super().reset()

    def command(self, t):
        if t < HOLD_START:
            return super().command(t)
        yaw = TURN - np.pi * blend(t, HOLD_START, self.turn_end)
        lower_by = 0.197 * blend(t, self.turn_end + 0.4, self.turn_end + 2.4)
        release_start = self.turn_end + 2.45
        withdraw = blend(t, release_start, self.turn_end + 3.25)
        opening = blend(t, self.turn_end + 2.5, self.turn_end + 3.25)
        raise_upper = blend(t, self.turn_end + 2.55, self.turn_end + 3.75)

        # Register the sagging slab to the opening just before descent. Freeze the
        # corrections at release so withdrawal cannot chase the freely settling slab.
        if self.turn_end - 0.4 < t < release_start:
            tray, slab = self.data.body("panel_1"), self.data.body("slab")
            error = tray.xpos[:2] - slab.xpos[:2]
            c, s = np.cos(yaw), np.sin(yaw)
            local_error = np.array([[c, s], [-s, c]]) @ error
            self.xy_trim = np.clip(self.xy_trim + 0.01 * local_error, -0.14, 0.14)
            heading = np.arctan2(slab.xmat[3], slab.xmat[0])
            target = np.arctan2(tray.xmat[3], tray.xmat[0]) + np.pi
            delta = np.arctan2(np.sin(target - heading), np.cos(target - heading))
            self.yaw_trim = np.clip(self.yaw_trim + 0.002 * delta, -0.7, 0.7)

        # Maintain the opposing grip while lowering. Slide the supporting left
        # hand out of the near side while the upper hand opens and lifts clear.
        lower, upper, _ = self.pickup_targets(HOLD_START)
        for palm in (lower, upper):
            palm[:2] += self.xy_trim
            palm[2] -= lower_by
        lower[0] -= 0.265 * withdraw
        lower[2] += 0.026 * withdraw
        upper[2] += 0.16 * raise_upper
        self.drive_hands(lower, upper, yaw + self.yaw_trim, 1 - opening)

    def released_in_tray(self):
        tray = self.model.body("panel_1").id
        for contact in self.data.contact:
            a, b = contact.geom
            if a in self.slab_geoms and self.model.geom_bodyid[b] != tray:
                return False
            if b in self.slab_geoms and self.model.geom_bodyid[a] != tray:
                return False
        return True

    def verify_step(self):
        if HOLD_START <= self.data.time <= self.turn_end:
            self.verify_hold()
            clearance = self.corners(self.bases, BOTTOM_CORNERS)[:, 2].min() - RIM
            self.min_clearance = min(self.min_clearance, clearance)
            if clearance <= 0:
                self.failure = "A slab corner dropped below rim height during the turn."
        elif self.data.time >= self.finish - 1.0:
            seated, _ = self.check_seating()
            if not seated or not self.released_in_tray():
                self.failure = "The released slab did not stay fully seated in the receiving tray."
            else:
                self.seated_time += self.model.opt.timestep

    def report(self):
        if self.failure:
            print(f"FAIL at {self.data.time:.2f} s | {self.failure}", flush=True)
            return False
        seated, base_error = self.check_seating()
        healthy = (
            np.isfinite(self.data.qpos).all()
            and np.isfinite(self.data.qvel).all()
            and not self.data.warning.number.any()
        )
        passed = (
            healthy
            and seated
            and self.held >= self.turn_end - HOLD_START - 0.005
            and self.seated_time >= 0.995
            and self.released_in_tray()
        )
        print(
            f"{'PASS' if passed else 'FAIL'} | hands-only carry {self.held:.2f} s | "
            f"minimum rim clearance {100 * self.min_clearance:.1f} cm | "
            f"released and seated {self.seated_time:.2f} s | "
            f"maximum base-to-backing error {base_error * 1000:.2f} mm | "
            f"MuJoCo warnings {self.data.warning.number.sum()}",
            flush=True,
        )
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--assisted", action="store_true", help="Play the earlier weld-assisted transfer"
    )
    args = parser.parse_args()
    directory = model_directory(args.model_dir)
    if args.assisted:
        sim = Transfer(build(directory))
        return run_demo(
            sim, args.headless, FINISH, "Two-hand assisted transfer", (0, 0, 0.72), (3.25, 155, -25)
        )
    sim = ContactTransfer(build_pickup(directory))
    return run_demo(
        sim, args.headless, sim.finish, "Contact-only transfer", (0, 0, 0.80), (2.9, 155, -25)
    )


if __name__ == "__main__":
    raise SystemExit(main())
