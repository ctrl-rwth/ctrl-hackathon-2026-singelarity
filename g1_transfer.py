"""Bimanual assisted transfer between two measured insulation trays in MuJoCo."""

import argparse
from collections import deque
from itertools import product
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from flexible_slab import SEGMENTS
from panel_scene import scene_xml
from reach_demo import ARM, model_directory


SIDES = (("L", "left", 3), ("R", "right", 9))
RIM = 0.798
TURN = np.pi / 2
FINISH = 17.0
GRIP_HEIGHT = RIM + 0.005
BOX_CORNERS = np.array(list(product((-1, 1), repeat=3)))
BOTTOM_CORNERS = BOX_CORNERS[BOX_CORNERS[:, 2] < 0]


def add_robot(scene, directory):
    """Add the fixed G1, hand sites and position actuators to a panel scene."""
    world = scene.find("worldbody")
    ET.SubElement(
        world, "light", directional="true", dir="-.6 .3 -.8", diffuse=".55 .55 .55", castshadow="false"
    )
    world.find("geom[@name='floor']").set("size", "0 0 .1")
    robot = ET.parse(directory / "g1_inspire_dfq.xml").getroot()
    for mesh in robot.findall("asset/mesh"):
        mesh.set("file", str(directory / mesh.get("file")))
        scene.find("asset").append(mesh)
    pelvis = robot.find("worldbody/body[@name='pelvis']")
    for geom in pelvis.iter("geom"):
        if geom.get("contype") != "0":
            # Use the organizer collision shapes against the scene, skip self-collision.
            geom.set("contype", "4")
            geom.set("conaffinity", "3")
            if geom.get("mesh"):
                geom.set("group", "3")
    scene.find("worldbody").append(pelvis)
    scene.find("equality").extend(robot.find("equality"))
    scene.append(robot.find("actuator"))
    for motor in scene.findall("actuator/position"):
        if motor.get("name").startswith(
            (
                "waist_",
                "left_shoulder",
                "right_shoulder",
                "left_wrist",
                "right_wrist",
                "left_elbow",
                "right_elbow",
            )
        ):
            motor.set("kp", "500")
            motor.set("kv", "15")
    for prefix, _, _ in SIDES:
        hand = pelvis.find(f".//body[@name='{prefix}_hand_base_link']")
        ET.SubElement(hand, "site", name=f"{prefix}_palm", pos="0 -.09 0", size=".004", rgba="0 0 0 0")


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


class G1Scene:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ik = mujoco.MjData(model)
        self.arm = [
            np.array([model.actuator(n.replace("left", side)).id for n in ARM]) for _, side, _ in SIDES
        ]
        self.joints = model.actuator_trnid[:, 0]
        self.qpos_addresses = model.jnt_qposadr[self.joints]
        self.palms = [model.site(f"{p}_palm").id for p, _, _ in SIDES]
        self.hand_geoms = []
        for p, _, _ in SIDES:
            self.hand_geoms.append(
                {g for g, b in enumerate(model.geom_bodyid) if model.body(b).name.startswith(p + "_")}
            )
        self.slab_geoms = {
            g
            for g, b in enumerate(model.geom_bodyid)
            if model.body(b).name.startswith(("pad_", "section_")) or model.body(b).name == "slab"
        }
        self.bases = [model.geom(f"base_{i}").id for i in range(SEGMENTS)]
        self.robot_dofs = np.flatnonzero(model.dof_bodyid >= model.body("pelvis").id)
        self.yaw = model.actuator("waist_yaw").id
        self.pitch = model.actuator("waist_pitch").id
        self.fingers = [i for i in range(model.nu) if model.actuator(i).name.startswith(("L_", "R_"))]


class Transfer(G1Scene):
    def __init__(self, model):
        super().__init__(model)
        self.grips = [model.equality(f"{p}_grasp").id for p, _, _ in SIDES]
        self.sections = [model.body(f"section_{i}").id for _, _, i in SIDES]
        self.reset()

    def reset(self):
        model, data = self.model, self.data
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

    def touching(self):
        contacts = [(c.geom1, c.geom2) for c in self.data.contact]
        return [
            any(
                (a in hand and b in self.slab_geoms) or (b in hand and a in self.slab_geoms)
                for a, b in contacts
            )
            for hand in self.hand_geoms
        ]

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

    def corners(self, geoms, signs):
        model, data = self.model, self.data
        return np.concatenate(
            [
                data.geom_xpos[g] + (signs * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T
                for g in geoms
            ]
        )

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
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    def placement(self):
        model, data = self.model, self.data
        tray = data.body("panel_1")
        rotation = tray.xmat.reshape(3, 3)
        corners = (self.corners(sorted(self.slab_geoms), BOX_CORNERS) - tray.xpos) @ rotation
        bottoms = (self.corners(self.bases, BOTTOM_CORNERS) - tray.xpos) @ rotation
        backing = model.geom("panel_1_backing")
        floor = backing.pos[2] + backing.size[2]
        length_rail = model.geom("panel_1_end_rail_1")
        width_rail = model.geom("panel_1_long_rail_1")
        opening = np.array(
            [length_rail.pos[0] - length_rail.size[0], width_rail.pos[1] - width_rail.size[1]]
        )
        rim = width_rail.pos[2] + width_rail.size[2]
        supported = any(
            backing.id in c.geom and any(g in self.slab_geoms for g in c.geom) for c in data.contact
        )
        base_error = np.max(np.abs(bottoms[:, 2] - floor))
        seated = (
            supported
            and base_error < 0.002
            and np.all(np.abs(corners[:, :2]) <= opening + 0.0005)
            and corners[:, 2].max() < rim + 0.002
        )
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    sim = Transfer(build(model_directory(args.model_dir)))
    return run_demo(
        sim, args.headless, FINISH, "Two-hand assisted transfer", (0, 0, 0.72), (3.25, 155, -25)
    )


def run_demo(sim, headless, duration, title, lookat, camera):
    if headless:
        while sim.data.time < duration and not sim.failure:
            sim.step()
        return int(not sim.report())
    import mujoco.viewer as viewer

    keys = deque()
    print(f"{title}. Press R to replay.", flush=True)
    with viewer.launch_passive(sim.model, sim.data, key_callback=keys.append) as window:
        window.cam.lookat[:] = lookat
        window.cam.distance, window.cam.azimuth, window.cam.elevation = camera
        while window.is_running():
            start = time.monotonic()
            with window.lock():
                while keys:
                    if keys.popleft() == ord("R"):
                        sim.reset()
                if not sim.failure and sim.data.time < duration:
                    sim.step()
                    if sim.failure or sim.data.time >= duration:
                        sim.report()
            window.sync()
            time.sleep(max(0, 0.01 - time.monotonic() + start))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
