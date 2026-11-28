"""Compare press and sweep maneuvers on a slab caught on the short rim."""

import argparse
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .g1_scene import BOX_CORNERS, G1Scene, RIM, add_robot, run_demo
from .panel_scene import SLAB_TRAY_FRICTION, scene_xml, vec
from .reach_demo import model_directory

ACTIONS = ("wait", "press", "sweep", "recover")
# Each control tick advances five 2 ms physics steps.
SETTLE = 150
LEG = 65
WITHDRAWN = SETTLE + 6 * LEG
END = WITHDRAWN + 100
PANEL = "panel_2"
HAND_PARTS = ("palm", "thumb", "other_fingers")


def build(directory, friction=SLAB_TRAY_FRICTION, hands=2, *, encoders=False, material="legacy"):
    xml = scene_xml(RIM, split_stands=True, slab_tray_friction=friction, material=material)
    if material in ("flex-edge", "exact-fit"):
        # Fixed, calibrated overhead depth camera covering the reachable end.
        ET.SubElement(xml.find("worldbody"), "camera", name="edge_depth",
                      pos="-.50 .53 1.70", xyaxes="1 0 0 0 1 0", fovy="48")
    add_robot(xml, directory)
    pelvis = xml.find(".//body[@name='pelvis']")
    position = np.fromstring(pelvis.get("pos"), sep=" ")
    # Centre the two-arm stance on the short end. The earlier single-arm fixture was offset.
    position[:2] = (-.99, .53 if hands == 2 else .61)
    pelvis.set("pos", vec(position))
    if encoders:
        sensors = ET.SubElement(xml, "sensor")
        for motor in xml.findall("actuator/position"):
            name = motor.get("name")
            if name.startswith(("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                                "left_wrist", "right_wrist", "L_", "R_")):
                ET.SubElement(sensors, "jointpos", name=name + "_q", joint=motor.get("joint"))
                ET.SubElement(sensors, "jointvel", name=name + "_dq", joint=motor.get("joint"))
    return mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class RaisedEdge(G1Scene):
    def __init__(self, model, action, offset_mm, aim_shift_mm=0, hands=2):
        super().__init__(model)
        self.hands = hands
        self.action = action
        self.offset = offset_mm / 1000
        self.rail = model.geom(f"{PANEL}_end_rail_-1")
        self.backing = model.geom(f"{PANEL}_backing").id
        self.robot_geoms = set(np.flatnonzero(model.geom_bodyid >= model.body("pelvis").id))
        self.hand_contact_parts = {}
        for side, hand in enumerate(self.hand_geoms):
            for geom in hand:
                body = model.body(model.geom_bodyid[geom]).name
                if body.endswith("_hand_base_link"):
                    part = "palm"
                elif "_thumb_" in body:
                    part = "thumb"
                else:
                    part = "other_fingers"
                self.hand_contact_parts[geom] = (side, HAND_PARTS.index(part))
        shift = aim_shift_mm / 1000
        self.poses = self.arm_path(shift)
        self.retries = []
        if action == "recover":
            # Tuck the short face under sustained load, then finish with a smaller press.
            self.retries = [
                self.tuck_path(-.68 + shift, -.54 + shift, .91, 1.15, .805, -.06, 120),
                self.tuck_path(-.645 + shift, -.62 + shift, .895, -.55, .803, 0., 100),
            ]
        self.end_tick = END + sum(len(path) + 100 for path in self.retries)
        self.reset()

    def arm_path(self, aim_shift):
        pose = self.ik.qpos
        pose[self.qpos_addresses[self.pitch]] = .35
        pose[self.qpos_addresses[self.arm[0]]] = [-.4, .35, 0, 1.65, 0, 0, 0]
        pose[self.qpos_addresses[self.arm[1]]] = [-.5, -.2, 0, 1.4, 0, 0, 0]
        x = -.66 + aim_shift
        end = x + (.09 if self.action in ("sweep", "recover") else 0)
        # Common hover, approach, make contact, sweep or hold, press, lift, park.
        waypoints = [(-.64, 1.04), (x, .965), (x, .91), (end, .91), (end, .845), (end, 1.)]
        rotation = np.array([[0., -1, 0], [0, 0, -1], [1, 0, 0]])
        poses = []
        for px, pz in waypoints:
            self.solve_right_and_mirror(px, pz, rotation, 5)
            poses.append(pose[self.qpos_addresses].copy())
        return np.array([*poses, poses[0]])

    def solve_right_and_mirror(self, px, pz, rotation, iterations):
        y = .40 if self.hands == 2 else .53
        for _ in range(iterations):
            self.solve_palm(1, [px, y, pz], rotation)
        if self.hands == 2:
            # Reflection in the torso sagittal plane reverses roll and yaw.
            pose = self.ik.qpos
            right = pose[self.qpos_addresses[self.arm[1]]]
            pose[self.qpos_addresses[self.arm[0]]] = right * [1, -1, -1, 1, -1, 1, -1]

    def tuck_path(self, start, end, height, pitch, low, back, hold_ticks):
        pose = self.ik.qpos
        pose[self.qpos_addresses] = self.poses[0]
        previous = self.poses[0]
        commands = []
        down = np.array([[0., -1, 0], [0, 0, -1], [1, 0, 0]])
        waypoints = [(start, .965, pitch), (start, height, pitch), (end, height, pitch),
                     (end, low, pitch), (end + back, low, pitch), (end + back, low, pitch),
                     (end + back, 1., 0.)]
        for k, (px, pz, angle) in enumerate(waypoints):
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ down
            self.solve_right_and_mirror(px, pz, rotation, 3)
            target = pose[self.qpos_addresses].copy()
            commands.append(np.linspace(previous, target, hold_ticks if k == 5 else LEG))
            previous = target
        commands.append(np.linspace(previous, self.poses[0], 90))
        return np.concatenate(commands)

    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.ctrl[:] = self.poses[0]
        d.qpos[self.qpos_addresses] = d.ctrl
        slab = self.model.joint("slab_free").qposadr[0]
        d.qpos[slab] -= self.offset
        side_strip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_edge_0_1")
        if side_strip >= 0 and self.model.geom_type[side_strip] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            # Start the far end inside the opening. A level release can catch
            # on both long rails before the far end reaches the backing.
            tilt = .15
            half_length = sum(self.model.geom_size[g, 0] for g in self.bases)
            base = self.bases[0]
            half_depth = self.model.geom_size[base, 2] - self.model.geom_pos[base, 2]
            panel_z = self.model.body(PANEL).pos[2]
            backing = self.model.geom(self.backing)
            floor_z = panel_z + backing.pos[2] + backing.size[2]
            d.qpos[slab + 2] = floor_z + half_length * np.sin(tilt) + half_depth * np.cos(tilt)
            d.qpos[slab + 3:slab + 7] = [np.cos(tilt / 2), 0, np.sin(tilt / 2), 0]
        else:
            d.qpos[slab + 2] += .125
        mujoco.mj_forward(self.model, d)
        self.tick = 0
        self.failure = None
        self.initial = None
        self.loaded_ticks = 0
        self.seated_ticks = 0
        self.release_tick = WITHDRAWN
        self.retry_index = 0
        self.retry_start = 0
        self.retry_path = None
        self.done = False
        self.heights = []

    def edge_mm(self):
        tray = self.data.body(PANEL)
        corners = (self.corners(sorted(self.slab_geoms), BOX_CORNERS) - tray.xpos) @ tray.xmat.reshape(3, 3)
        lip = self.rail.pos + self.rail.size
        return 1000 * np.array([max(0, lip[0] - corners[:, 0].min()), max(0, corners[:, 2].max() - lip[2])])

    def slab_contact_loads(self):
        """Sum contact-normal magnitudes in N by hand and anatomical link group."""
        other = set()
        normal_force = np.zeros((2, len(HAND_PARTS)))
        wrench = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            a, b = contact.geom
            if a in self.slab_geoms:
                partner = b
            elif b in self.slab_geoms:
                partner = a
            else:
                continue
            other.add(partner)
            if partner in self.hand_contact_parts:
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                normal_force[self.hand_contact_parts[partner]] += wrench[0]
        return other, normal_force

    def slab_contacts(self):
        other, loads = self.slab_contact_loads()
        return other, loads.sum(axis=1)

    def advance_physics(self, after_substep=None):
        d = self.data
        d.qfrc_applied[self.robot_dofs] = d.qfrc_bias[self.robot_dofs]
        if after_substep is None:
            mujoco.mj_step(self.model, d, nstep=5)
        else:
            for _ in range(5):
                mujoco.mj_step(self.model, d)
                after_substep()

    def step(self):
        if SETTLE <= self.tick < WITHDRAWN and self.action != "wait":
            k, i = divmod(self.tick - SETTLE, LEG)
            fraction = i / (LEG - 1)
            self.data.ctrl[:] = (1 - fraction) * self.poses[k] + fraction * self.poses[k + 1]
        if self.retry_path is not None:
            i = self.tick - self.retry_start
            if i < len(self.retry_path):
                self.data.ctrl[:] = self.retry_path[i]
        d = self.data
        self.advance_physics()
        self.tick += 1
        contacts, forces = self.slab_contacts()
        if self.tick <= SETTLE and contacts & self.robot_geoms:
            self.failure = "Robot touched the slab while staging."
        if self.tick == SETTLE:
            self.initial = self.edge_mm()
            if not {self.rail.id, self.backing}.issubset(contacts) or min(self.initial) <= 0:
                self.failure = "The slab did not settle on both the backing and the near rail."
        if SETTLE < self.tick <= self.release_tick:
            if np.all(forces[-self.hands:] >= 1.):
                self.loaded_ticks += 1
        if self.tick > self.release_tick:
            seated, _ = self.check_seating(PANEL)
            if seated and not contacts & self.robot_geoms:
                self.seated_ticks += 1
        if self.tick == self.release_tick + 100:
            self.heights.append(round(float(self.edge_mm()[1]), 1))
            if self.seated_ticks == 100 or self.retry_index == len(self.retries):
                self.done = True
            else:
                self.retry_path = self.retries[self.retry_index]
                self.retry_index += 1
                self.retry_start = self.tick
                self.release_tick = self.tick + len(self.retry_path)
                self.seated_ticks = 0
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            self.failure = "Invalid physics state."

    def report(self):
        if self.failure:
            raise RuntimeError(self.failure)
        passed = self.seated_ticks == END - WITHDRAWN and (self.action == "wait" or self.loaded_ticks >= 10)
        overlap, height = self.initial
        print(f"{self.action:5} | start overlap {overlap:5.1f} mm, above rim {height:5.1f} mm | "
              f"final above rim {self.edge_mm()[1]:5.1f} mm | loaded contact ({self.hands} active) {self.loaded_ticks*.01:.2f} s | "
              f"post-release heights {list(map(float, self.heights))} mm | {'SEATED' if passed else 'UNSEATED'}", flush=True)
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--material", choices=("exact-fit", "flex-edge", "cut-face", "fitted", "firm", "legacy"), default="exact-fit")
    parser.add_argument("--watch", choices=ACTIONS, help="Open one interactive replay")
    parser.add_argument("--offset-mm", type=float, choices=range(10, 41), default=25, metavar="10..40",
                        help="Initial release offset for the replay")
    parser.add_argument("--aim-shift-mm", type=float, default=0, help="Shift the hand target along the tray")
    parser.add_argument("--slab-tray-friction", type=float, default=SLAB_TRAY_FRICTION)
    parser.add_argument("--hands", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    model = build(model_directory(args.model_dir), args.slab_tray_friction, args.hands, material=args.material)
    if args.watch:
        sim = RaisedEdge(model, args.watch, args.offset_mm, args.aim_shift_mm, args.hands)
        return run_demo(sim, False, sim.end_tick * .01 - .001, f"Raised edge ({args.hands} hands)", (-.40, .53, .84), (1.65, 158, -30))
    for action in ACTIONS:
        passed = 0
        for offset in (10, 18, 25, 32, 40):
            sim = RaisedEdge(model, action, offset, args.aim_shift_mm, args.hands)
            while not sim.done and not sim.failure:
                sim.step()
            passed += sim.report()
        print(f"{action}: {passed}/5 seated", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
