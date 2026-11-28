"""Pose-controlled bimanual skills for operating the fixed-base raised-edge simulator."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from . import terra_control as tc
from .terra_practice import SensorPolicy


class Operator:
    """Request a right palm pose in pelvis coordinates and mirror it on the left."""

    def __init__(self, offset_mm, *, practice=False, directory=None, model=None, material="exact-fit"):
        if model is not None:
            fitted = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_edge_0_1") >= 0
            material = "fitted" if fitted else "firm"
            if fitted and model.geom("pad_edge_0_1").type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                material = "flex-edge" if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wing_base_0_0") >= 0 else "cut-face"
            if material == "flex-edge":
                edge = model.geom("pad_edge_0_1")
                half_width = model.body("pad_edge_0_1").pos[1] + edge.size[0]
                rail = model.geom(f"{tc.PANEL}_long_rail_1")
                if np.isclose(half_width, rail.pos[1] - rail.size[1]):
                    material = "exact-fit"
        else:
            model = tc.build(tc.model_directory(None), encoders=True, material=material)
        self.sim = tc.RaisedEdge(model, "wait", offset_mm)
        for _ in range(tc.SETTLE):
            self.sim.step()
        if self.sim.failure:
            raise RuntimeError(self.sim.failure)
        self.directory = Path(directory) if directory else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=False)
            (self.directory / "steps.jsonl").touch()
        self.material = material
        self.practice = practice
        self.arms = np.array(self.sim.arm)
        self.meter = tc.TrialMeter(self.sim)
        self.offset = offset_mm
        self.initial = self.sim.edge_mm().tolist()
        self.tray_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("panel_")}
        self.peak_robot_tray_normal_N = 0.
        self.peak_nonhand_slab_normal_N = 0.
        self.substep_hand_peaks = np.zeros_like(self.meter.peak_load)
        self.count = 0
        self.finished = False
        self.edge_observations = []
        self.base = self.sim.data.body("pelvis").xpos.copy()
        self.hover_rotation = self.sim.data.site_xmat[self.sim.palms[1]].reshape(3, 3).copy()

    def _audit_contacts(self):
        total = 0.
        nonhand = 0.
        loads = np.zeros_like(self.substep_hand_peaks)
        wrench = np.empty(6)
        for index, contact in enumerate(self.sim.data.contact):
            a, b = contact.geom
            if a in self.sim.robot_geoms:
                robot, surface = a, b
            elif b in self.sim.robot_geoms:
                robot, surface = b, a
            else:
                continue
            if surface in self.tray_geoms or surface in self.sim.slab_geoms:
                mujoco.mj_contactForce(self.sim.model, self.sim.data, index, wrench)
                if surface in self.tray_geoms:
                    total += wrench[0]
                elif robot in self.sim.hand_contact_parts:
                    loads[self.sim.hand_contact_parts[robot]] += wrench[0]
                else:
                    nonhand += wrench[0]
        self.peak_robot_tray_normal_N = max(self.peak_robot_tray_normal_N, total)
        self.peak_nonhand_slab_normal_N = max(self.peak_nonhand_slab_normal_N, nonhand)
        np.maximum(self.substep_hand_peaks, loads, out=self.substep_hand_peaks)

    def look(self):
        """Return two fixture camera views without contact or scoring overlays."""
        views = (((-.48, .53, .89), 1.35, 137, -29), ((-.56, .53, .91), 1.32, 92, -5))
        options = mujoco.MjvOption()
        options.sitegroup[:] = 0
        image = Image.new("RGB", (960, 360))
        with mujoco.Renderer(self.sim.model, height=360, width=480) as renderer:
            for i, (center, distance, azimuth, elevation) in enumerate(views):
                camera = mujoco.MjvCamera()
                camera.lookat[:] = center
                camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
                renderer.update_scene(self.sim.data, camera=camera, scene_option=options)
                image.paste(Image.fromarray(renderer.render()), (i * 480, 0))
        return image

    def go(self, x, z, roll=0., pitch=0., *, y=-.13, left_z=None, slots=1, yield_height=None):
        """Roll raises the right thumb side; negative pitch raises the fingers. Metres/radians."""
        if self.finished or not 1 <= slots <= 50 - self.count:
            raise ValueError("Motion budget exceeded or trial ended")
        sim = self.sim
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        rotation = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]) @ np.array(
            [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ self.hover_rotation
        target = self.base + [x, y, z]
        sim.ik.qpos[sim.qpos_addresses] = sim.data.qpos[sim.qpos_addresses]
        sim.solve_palm(1, target, rotation)
        arm = self.arms[1]
        right = sim.ik.qpos[sim.qpos_addresses[arm]]
        desired = np.array([right * [1, -1, -1, 1, -1, 1, -1], right])
        if left_z is not None:
            # Start from the mirrored right IK solution, preserving the left
            # tool's native axes when the hand models use different site frames.
            left = self.arms[0]
            sim.ik.qpos[sim.qpos_addresses[left]] = desired[0]
            mujoco.mj_kinematics(sim.model, sim.ik)
            left_rotation = sim.ik.site_xmat[sim.palms[0]].reshape(3, 3).copy()
            sim.solve_palm(0, self.base + [x, -y, left_z], left_rotation)
            desired[0] = sim.ik.qpos[sim.qpos_addresses[left]]
        bounds = sim.model.actuator_ctrlrange[self.arms]
        desired = np.clip(desired, bounds[:, :, 0], bounds[:, :, 1])
        if self.practice:
            old_impulse = self.meter.impulse.copy()
        resisted = False
        yielded = False
        for _ in range(slots):
            previous = sim.data.ctrl[self.arms].copy()
            applied = previous + np.clip(desired - previous, -tc.MAX_DELTA_RAD, tc.MAX_DELTA_RAD)
            if self.directory:
                row = {"step": self.count, "observation": SensorPolicy.read(sim), "target_rad": applied.tolist()}
                with (self.directory / "steps.jsonl").open("a") as out:
                    out.write(json.dumps(row, allow_nan=False) + "\n")
            for tick in range(1, tc.RAMP_TICKS + tc.HOLD_TICKS + 1):
                sim.data.ctrl[self.arms] = previous + min(tick / tc.RAMP_TICKS, 1) * (applied - previous)
                self.meter.advance(self._audit_contacts)
            self.count += 1
            if yield_height is not None:
                # Forward kinematics from the measured robot joints. The fixed
                # pelvis frame is sufficient; no slab or contact state is read.
                sim.ik.qpos[sim.qpos_addresses] = sim.data.qpos[sim.qpos_addresses]
                mujoco.mj_kinematics(sim.model, sim.ik)
                heights = sim.ik.site_xpos[sim.palms, 2] - self.base[2]
                # Require an elevated reading under the sweep command first.
                # A freely moving hand can also be low without a caught edge.
                if resisted and max(heights) <= yield_height:
                    yielded = True
                    break
                resisted = resisted or min(heights) > yield_height
        measured = sim.data.site_xpos[sim.palms[1]] - self.base
        info = {"moves": self.count, "right_xyz": measured.round(3).tolist()}
        if yield_height is not None:
            info["yielded"] = yielded
        if self.practice:
            info["hand_impulse_Ns"] = (self.meter.impulse - old_impulse).round(2).tolist()
            info["edge_mm"] = sim.edge_mm().round(1).tolist()
        return info

    def finish(self):
        if self.finished:
            raise ValueError("Already graded")
        self.finished = True
        for _ in range(100):
            self.meter.advance(self._audit_contacts)
        report = dict(controller="Codex-operated bimanual pose skill", interface="astra_pose_remote",
                      material=self.material, offset_mm=self.offset, steps=self.count,
                      initial_overhang_height_mm=self.initial, peak_robot_tray_normal_N=self.peak_robot_tray_normal_N,
                      peak_nonhand_slab_normal_N=self.peak_nonhand_slab_normal_N,
                      peak_normal_2ms_N={s: dict(zip(tc.HAND_PARTS, self.substep_hand_peaks[i]))
                                         for i, s in enumerate(tc.SIDES)}, **self.meter.result())
        report["max_backing_error_mm"] = 1000 * self.sim.check_seating(tc.PANEL)[1]
        if self.edge_observations:
            report["edge_observations"] = self.edge_observations
        if self.directory:
            (self.directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


# (pelvis-relative forward position, height, half-second slots). Both hands stay open.
APPROACH = ((.35, .26, 6), (.36, .17, 4), (.36, .11, 4))
TUCK = ((.405, .11, 3), (.445, .104, 5), (.445, .07, 4))
WITHDRAW = ((.445, .24, 6), (.35, .27, 4))


def execute(operator, phase, *, pitch=-.28):
    for x, z, slots in phase:
        operator.go(x, z, roll=.48, pitch=pitch, slots=slots)


def tuck(operator, *, follow=True):
    if operator.material == "firm":
        for phase in (APPROACH, TUCK, WITHDRAW):
            execute(operator, phase)
        return
    # Lower onto the raised edge, then move the loaded palms 65 mm inward.
    start, travel = .365, .065
    end = start + travel
    approach = ((.35, .26, 6), (start, .17, 4), (start, .12, 4), (start, .072, 4),
                (start + travel / 2, .072, 4))
    execute(operator, approach, pitch=-.2)
    if not follow:
        execute(operator, ((end, .072, 5), (end, .24, 6), (.35, .27, 4)), pitch=-.2)
        return
    # Once both palms descend with the yielding edge, continue inward past
    # the rim. Heights come from fixed-base forward kinematics.
    sweep = operator.go(end, .072, roll=.48, pitch=-.2, slots=5, yield_height=.085)
    if operator.material in ("cut-face", "flex-edge", "exact-fit"):
        # Follow the inward sweep with a lower press and move the open palms
        # 40 mm back toward the near edge before lifting.
        operator.go(.485, .035, roll=.48, pitch=.17, slots=5)
        operator.go(.445, .033, roll=.48, pitch=.25, slots=5)
        operator.go(.445, .24, roll=.48, pitch=.25, slots=6)
    elif sweep["yielded"]:
        operator.go(.485, .035, roll=.48, pitch=.17, slots=6)
        operator.go(.485, .24, roll=.48, pitch=.17, slots=6)
    else:
        operator.go(end, .24, roll=.48, pitch=-.2, slots=6)
    operator.go(.35, .27, roll=.48, pitch=-.2, slots=4)


def pulse_tuck(operator):
    """Dislodge the near edge, then lift clear between three two-handed presses."""
    execute(operator, ((.35, .26, 6), (.365, .17, 4), (.365, .12, 4), (.365, .072, 4),
                       (.3975, .072, 3), (.415, .16, 3), (.43, .07, 3), (.43, .16, 3)), pitch=-.2)
    execute(operator, ((.46, .042, 4), (.46, .15, 3)), pitch=.17)
    execute(operator, ((.445, .025, 4), (.445, .24, 5)), pitch=.25)
    execute(operator, ((.35, .27, 4),), pitch=-.2)


def inspect_tuck(operator, first_side):
    """Stage one edge first, then adjust open-palm heights using the overhead camera."""
    from .edge_depth import read_edges

    execute(operator, ((.35, .26, 6), (.365, .17, 4), (.365, .12, 4)), pitch=-.2)
    left, right = (.05, .22) if first_side == "left" else (.22, .05)
    for x, slots in ((.385, 4), (.43, 3)):
        operator.go(x, right, left_z=left, roll=.48, pitch=-.2, slots=slots)
    operator.go(.415, .17, roll=.48, pitch=-.2, slots=3)

    presses = ((.43, .065, .17, -.2, 3, 3), (.46, .035, .17, .17, 4, 3),
               (.445, .020, .24, .25, 5, 4))
    for x, z, lift, pitch, down_slots, up_slots in presses:
        heights = read_edges(operator.sim)
        left = right = z
        if heights and abs(heights["left"] - heights["right"]) > 4:
            if heights["left"] > heights["right"]:
                right += .020
            else:
                left += .020
        operator.edge_observations.append(dict(step=operator.count, rim_relative_mm=heights,
                                               left_target_z_m=left, right_target_z_m=right))
        operator.go(x, right, left_z=left if left != right else None, roll=.48, pitch=pitch, slots=down_slots)
        operator.go(x, lift, roll=.48, pitch=pitch, slots=up_slots)
    operator.go(.35, .27, roll=.48, pitch=-.2, slots=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-mm", type=int, choices=range(10, 41), default=27, metavar="10..40")
    parser.add_argument("--material", choices=("exact-fit", "flex-edge", "cut-face", "fitted", "firm"), default="exact-fit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-edges", choices=("left", "right"), metavar="FIRST_SIDE",
                      help="Start with one side leading, then guide both palms with RGB-D (exact-fit or flex-edge)")
    mode.add_argument("--pulsed", action="store_true", help="Lift and replant both hands during insertion")
    mode.add_argument("--sweep-only", action="store_true", help="Use the earlier fitted-batt controller")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the trace and score")
    args = parser.parse_args()
    if args.inspect_edges and args.material not in ("exact-fit", "flex-edge"):
        parser.error("--inspect-edges requires --material exact-fit or flex-edge")
    operator = Operator(args.offset_mm, directory=args.output, material=args.material)
    if args.inspect_edges:
        inspect_tuck(operator, args.inspect_edges)
    elif args.pulsed:
        pulse_tuck(operator)
    else:
        tuck(operator, follow=not args.sweep_only)
    print(json.dumps(operator.finish(), indent=2))


if __name__ == "__main__":
    main()
