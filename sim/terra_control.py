"""Run a slow, vision-conditioned direct joint controller on the G1 raised-edge fixture."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import mujoco
import numpy as np
from PIL import Image

from .raised_edge import HAND_PARTS, PANEL, SETTLE, RaisedEdge, build, model_directory
from .reach_demo import ARM


MODEL = "gpt-6.1-terra"
MAX_DELTA_RAD = 0.18
RAMP_TICKS = 36  # 10 ms per tick, at most 0.5 rad/s per reference
HOLD_TICKS = 14
SIDES = ("left", "right")
SCHEMA = {
    "type": "object",
    "properties": {
        side: {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7}
        for side in SIDES
    },
    "required": list(SIDES),
    "additionalProperties": False,
}


def decode(reply, *, absolute=False):
    if not isinstance(reply, dict) or set(reply) != set(SIDES):
        raise ValueError("Expected left and right joint increments")
    for side in SIDES:
        values = reply[side]
        if not isinstance(values, list) or len(values) != 7 or any(
            type(value) not in (int, float) for value in values
        ):
            raise ValueError(f"Expected seven numeric {side} arm increments")
    delta = np.array([reply[side] for side in SIDES], dtype=float)
    if not np.isfinite(delta).all() or (not absolute and np.any(np.abs(delta) > MAX_DELTA_RAD)):
        raise ValueError("Non-finite or excessive joint increment")
    return delta


PALM_INSTRUCTION = (
    "Press with both broad palm pads simultaneously. The thumb tips can touch first and carry "
    "the entire load even when the hands look flat. While hovering, orient both wrists so the "
    "heels of the palms lead and the thumbs clear the edge. Place both palm bases over the slab, "
    "then press inward and down through those surfaces. If the thumbs lead, unload and reposition. "
    "Lift both hands after the tuck. Keep fingers in their fixed open posture."
)


def query(image, observation, step, steps, *, broad_palms=False):
    prompt = (
        f"Control a fixed-base G1 in simulation. Decision {step + 1} of {steps}. "
        "Use both open palms to move the caught near short edge of the brown insulation into the wooden "
        "tray, press it down, then lift clear for the final observation. The image is a fixed external "
        "RGB view. The body frame is x forward into the tray, y robot-left, z up. "
        "Return two arrays of seven signed joint-position increments in radians relative to the "
        "last commanded positions. Each entry must lie in [-0.18, 0.18]. Zero holds. "
        "Each command ramps for 0.36 simulated seconds, then holds 0.14 s. "
        "The three rows of each palm Jacobian estimate xyz motion in metres per radian of each joint. "
        "Use the camera and this encoder-derived kinematics to choose the increments yourself. "
        "Return the JSON action only.\n" + json.dumps(observation, allow_nan=False)
    )
    if broad_palms:
        prompt = PALM_INSTRUCTION + "\n" + prompt
    return decode(ask_terra(prompt, [image], SCHEMA))


def ask_terra(prompt, images, schema_spec):
    with tempfile.TemporaryDirectory(prefix="g1-joint-query-") as scratch:
        schema = Path(scratch) / "schema.json"
        answer = Path(scratch) / "action.json"
        schema.write_text(json.dumps(schema_spec))
        command = [
            "codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "-c", 'forced_login_method="chatgpt"',
            "-c", 'model_reasoning_effort="low"', "-c", 'web_search="disabled"',
            "--disable", "shell_tool", "--disable", "unified_exec", "--disable", "apps",
            "--disable", "plugins", "--disable", "hooks", "-m", MODEL,
            "--output-schema", str(schema), "-o", str(answer), *[arg for image in images for arg in ("-i", str(image.resolve()))], "-",
        ]
        env = {k: v for k, v in os.environ.items() if k not in
               ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL")}
        result = subprocess.run(command, cwd=scratch, env=env, input=prompt, text=True,
                                capture_output=True, timeout=120)
        if result.returncode or not answer.is_file():
            errors = [line for line in result.stderr.splitlines() if "error" in line.lower()]
            raise RuntimeError("Codex returned no action. " + (errors[-1][:500] if errors else
                               f"Exit code {result.returncode}"))
        reply = json.loads(answer.read_text())
    return reply


def snapshot(sim, arms):
    model, data = sim.model, sim.data
    base = data.body("pelvis")
    rot = base.xmat.reshape(3, 3).T
    obs = {"joint_order": [name.removeprefix("left_") for name in ARM]}
    for side, arm, palm in zip(SIDES, arms, sim.palms):
        joints = sim.joints[arm]
        dofs = model.jnt_dofadr[joints]
        jac = np.empty((3, model.nv))
        mujoco.mj_jacSite(model, data, jac, None, palm)
        obs[side] = {
            "q_rad": data.qpos[sim.qpos_addresses[arm]].round(4).tolist(),
            "dq_rad_s": data.qvel[dofs].round(4).tolist(),
            "reference_rad": data.ctrl[arm].round(4).tolist(),
            "joint_limits_rad": model.jnt_range[joints].round(4).tolist(),
            "palm_xyz_m": (rot @ (data.site_xpos[palm] - base.xpos)).round(4).tolist(),
            "palm_jacobian": (rot @ jac[:, dofs]).round(4).tolist(),
        }
    return obs


class TrialMeter:
    def __init__(self, sim):
        self.sim = sim
        self.bimanual_ticks = 0
        self.clear_seated_ticks = 0
        self.simultaneous_palm_ticks = 0
        self.peak_load = np.zeros((2, len(HAND_PARTS)))
        self.impulse = np.zeros_like(self.peak_load)
        self.loaded_seated_ticks = 0
        self.longest_loaded_final_seat_ticks = 0
        self.last_loaded_edge_mm = None

    def advance(self, after_substep=None):
        before = self.sim.data.time
        self.sim.advance_physics(after_substep)
        if self.sim.data.warning.number.any() or not np.isfinite(self.sim.data.qpos).all():
            raise RuntimeError("Invalid physics state")
        contacts, loads = self.sim.slab_contact_loads()
        np.maximum(self.peak_load, loads, out=self.peak_load)
        self.impulse[:] += loads * (self.sim.data.time - before)
        self.bimanual_ticks += int(np.all(loads.sum(axis=1) >= 1))
        both_palms = np.all(loads[:, HAND_PARTS.index("palm")] >= 1)
        self.simultaneous_palm_ticks += int(both_palms)
        if loads.sum() > .1:
            self.last_loaded_edge_mm = self.sim.edge_mm().tolist()
        seated, _ = self.sim.check_seating(PANEL)
        self.clear_seated_ticks = self.clear_seated_ticks + 1 if seated and not contacts & self.sim.robot_geoms else 0
        self.loaded_seated_ticks = self.loaded_seated_ticks + 1 if seated and both_palms else 0
        # Discard earlier loaded seats if the slab leaves the opening again.
        if seated:
            self.longest_loaded_final_seat_ticks = max(self.longest_loaded_final_seat_ticks, self.loaded_seated_ticks)
        else:
            self.longest_loaded_final_seat_ticks = 0
        return contacts, loads, seated

    def result(self):
        report = dict(final_seat_both_palms_s=self.longest_loaded_final_seat_ticks * .01,
                      last_loaded_overhang_height_mm=self.last_loaded_edge_mm,
                      both_palms_at_least_1N_s=self.simultaneous_palm_ticks * .01,
                      final_overhang_height_mm=self.sim.edge_mm().tolist(), bimanual_loaded_s=self.bimanual_ticks * .01,
                      seated_hands_off_1s=bool(self.clear_seated_ticks >= 100))
        report["hand_slab_contact"] = {
            side: {
                part: {"peak_normal_N": self.peak_load[i, j], "normal_impulse_Ns": self.impulse[i, j]}
                for j, part in enumerate(HAND_PARTS)
            }
            for i, side in enumerate(SIDES)
        }
        palm_impulse = self.impulse[:, HAND_PARTS.index("palm")]
        total_impulse = self.impulse.sum(axis=1)
        palm_fraction = np.divide(palm_impulse, total_impulse, out=np.zeros(2), where=total_impulse > 0)
        report["palm_impulse_fraction"] = dict(zip(SIDES, palm_fraction))
        # Task-quality criteria only. A simulated contact score cannot certify hand loading.
        report["broad_palm_seat"] = bool(report["seated_hands_off_1s"] and self.simultaneous_palm_ticks >= 10
                                          and np.all(palm_fraction > .5))
        return report


def run(args, output, sensor_policy=None):
    model = build(model_directory(args.model_dir), encoders=sensor_policy is not None, material=args.material)
    sim = RaisedEdge(model, "wait", args.offset_mm)
    for _ in range(SETTLE):
        sim.step()
    if sim.failure:
        raise RuntimeError(sim.failure)
    arms = np.array(sim.arm)
    ranges = model.jnt_range[sim.joints[arms]]
    low = np.maximum(ranges[:, :, 0], model.actuator_ctrlrange[arms, 0])
    high = np.minimum(ranges[:, :, 1], model.actuator_ctrlrange[arms, 1])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (-.48, .53, .89)
    camera.distance, camera.azimuth, camera.elevation = 1.35, 137, -29
    opts = mujoco.MjvOption()
    opts.sitegroup[:] = 0
    initial = sim.edge_mm().tolist()
    meter = TrialMeter(sim)

    with mujoco.Renderer(model, height=480, width=640) as renderer:
        def frame(index):
            renderer.update_scene(sim.data, camera=camera, scene_option=opts)
            path = output / f"view-{index:02}.png"
            Image.fromarray(renderer.render()).save(path)
            return path

        with (output / "steps.jsonl").open("x") as log:
            for step in range(args.steps):
                path = frame(step)
                previous = sim.data.ctrl[arms].copy()
                started = time.monotonic()
                if sensor_policy is None:
                    obs = snapshot(sim, arms)
                    delta = (query(path, obs, step, args.steps, broad_palms=args.broad_palms)
                             if args.controller == "terra" else np.zeros((2, 7)))
                    requested = {"requested_delta": delta.tolist()}
                else:
                    obs = sensor_policy.read(sim)
                    goal = sensor_policy.decide(path, obs, step, args.steps)
                    requested = {"requested_target_rad": goal.tolist()}
                    delta = np.clip(goal - previous, -MAX_DELTA_RAD, MAX_DELTA_RAD)
                elapsed = time.monotonic() - started
                target = np.clip(previous + delta, low, high)
                for tick in range(1, RAMP_TICKS + HOLD_TICKS + 1):
                    sim.data.ctrl[arms] = previous + min(tick / RAMP_TICKS, 1) * (target - previous)
                    meter.advance()
                record = dict(step=step, frame=path.name, observation=obs, **requested,
                              target_rad=target.tolist(), latency_s=round(elapsed, 2))
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(f"Decision {step + 1}/{args.steps} applied in sim, inference {elapsed:.1f}s", flush=True)
            # Keep the final commanded pose. Withdrawal is the controller's responsibility.
            for _ in range(100):
                meter.advance()
            frame(args.steps)
            if sensor_policy is not None:
                (output / "final-encoders.json").write_text(json.dumps(sensor_policy.read(sim)))
    report = dict(material=args.material, controller=args.controller, model=MODEL if args.controller == "terra" else None,
                  broad_palms=args.broad_palms, steps=args.steps, offset_mm=args.offset_mm,
                  initial_overhang_height_mm=initial, **meter.result())
    if sensor_policy is not None:
        report["interface"] = "rgb_encoders_to_absolute_joint_targets"
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("terra", "hold"), default="terra")
    parser.add_argument("--steps", type=int, choices=range(1, 65), default=6, metavar="1..64")
    parser.add_argument("--offset-mm", type=int, default=25, choices=range(10, 41), metavar="10..40")
    parser.add_argument("--broad-palms", action="store_true", help="Explicitly request simultaneous palm-pad loading")
    parser.add_argument("--material", choices=("cut-face", "fitted", "firm", "legacy"), default="firm")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    root = Path(".build/terra")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=args.controller + "-", dir=root))
    print(f"Run directory: {output.resolve()}", flush=True)
    run(args, output)


if __name__ == "__main__":
    main()
