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

    def __init__(self, offset_mm, *, practice=False, directory=None, model=None, material="fitted"):
        if model is not None:
            fitted = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_edge_0_1") >= 0
            material = "fitted" if fitted else "firm"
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

    def go(self, x, z, roll=0., pitch=0., *, y=-.13, slots=1):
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
        bounds = sim.model.actuator_ctrlrange[self.arms]
        desired = np.clip(desired, bounds[:, :, 0], bounds[:, :, 1])
        if self.practice:
            old_impulse = self.meter.impulse.copy()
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
        measured = sim.data.site_xpos[sim.palms[1]] - self.base
        info = {"moves": self.count, "right_xyz": measured.round(3).tolist()}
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


def tuck(operator):
    if operator.material == "firm":
        for phase in (APPROACH, TUCK, WITHDRAW):
            execute(operator, phase)
        return
    # Lower onto the raised edge, then move the loaded palms 65 mm inward.
    start, travel = .365, .065
    end = start + travel
    path = ((.35, .26, 6), (start, .17, 4), (start, .12, 4), (start, .072, 4),
            (start + travel / 2, .072, 4), (end, .072, 5), (end, .24, 6), (.35, .27, 4))
    execute(operator, path, pitch=-.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-mm", type=int, choices=range(10, 41), default=27, metavar="10..40")
    parser.add_argument("--material", choices=("fitted", "firm"), default="fitted")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the trace and score")
    args = parser.parse_args()
    operator = Operator(args.offset_mm, directory=args.output, material=args.material)
    tuck(operator)
    print(json.dumps(operator.finish(), indent=2))


if __name__ == "__main__":
    main()
