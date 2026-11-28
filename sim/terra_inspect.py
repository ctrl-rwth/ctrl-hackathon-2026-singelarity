"""Run a persistent Terra coding agent on a simulated G1 through Inspect Robots."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import mujoco
import numpy as np
from PIL import Image
import inspect_robots as ir
from inspect_robots.action_manager import DefaultActionManager
from inspect_robots.guard import ClampGuard
from inspect_robots.policy import PolicyBase, PolicyInfo
from inspect_robots.scorer import Score
from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace
from inspect_robots.types import Action, ActionChunk, Observation, StepResult, Termination

from . import terra_control as tc
from .terra_practice import SensorPolicy, REFERENCE


GOAL = "Seat the raised near edge of the insulation with both broad palms. Lift both hands and leave the slab seated."
VIEWS = {"front": (1.35, 137, -29), "side": (1.32, 92, -5)}
INTERFACE = "inspect_robots_coding_remote"


class Tray:
    def __init__(self, folder, offset, steps, model_dir):
        self.model = tc.build(tc.model_directory(model_dir), encoders=True, material="firm")
        self.sim = tc.RaisedEdge(self.model, "wait", offset)
        self.arms = np.asarray(self.sim.arm)
        joints = self.model.jnt_range[self.sim.joints[self.arms]]
        low = np.maximum(joints[:, :, 0], self.model.actuator_ctrlrange[self.arms, 0]).ravel()
        high = np.minimum(joints[:, :, 1], self.model.actuator_ctrlrange[self.arms, 1]).ravel()
        self.space = Box((14,), low, high, ActionSemantics("joint_pos"))
        state_keys = frozenset(("q", "dq", "hand_q", "setpoint", "tracking_error", "palm_xyz", "jac_xyz"))
        sensors = ObservationSpace(tuple(CameraSpec(name, 480, 640) for name in VIEWS), state_keys)
        self.info = ir.EmbodimentInfo("g1_insulation_sim", self.space, sensors, control_hz=2, is_simulated=True)
        self.folder, self.offset, self.steps = folder, offset, steps
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.opts = mujoco.MjvOption()
        self.opts.sitegroup[:] = 0

    def close(self):
        self.renderer.close()

    def reset(self, scene, *, seed=None):
        self.sim.reset()
        for _ in range(tc.SETTLE):
            self.sim.step()
        if self.sim.failure:
            raise RuntimeError(self.sim.failure)
        self.initial = self.sim.edge_mm().tolist()
        self.meter = tc.TrialMeter(self.sim)
        self.count = 0
        (self.folder / "steps.jsonl").write_text("")
        return self.observe()

    def observe(self):
        self.encoders = SensorPolicy.read(self.sim)
        fk = tc.snapshot(self.sim, self.arms)
        state = {}
        for key, source, name in [
            ("q", self.encoders, "q_rad"), ("dq", self.encoders, "dq_rad_s"),
            ("hand_q", self.encoders, "hand_q_rad"), ("palm_xyz", fk, "palm_xyz_m"),
            ("jac_xyz", fk, "palm_jacobian"),
        ]:
            state[key] = np.asarray([source[s][name] for s in tc.SIDES])
        state["setpoint"] = self.sim.data.ctrl[self.arms].copy()
        state["tracking_error"] = state["setpoint"] - state["q"]
        images = {}
        for name, (distance, azimuth, elevation) in VIEWS.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (-.48, .53, .89) if name == "front" else (-.56, .53, .91)
            cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
            self.renderer.update_scene(self.sim.data, camera=cam, scene_option=self.opts)
            images[name] = self.renderer.render().copy()
        return Observation(images=images, state=state, instruction=GOAL, state_time=float(self.sim.data.time))

    def step(self, action):
        start = self.sim.data.ctrl[self.arms].copy()
        target = start + np.clip(action.data.reshape(2, 7) - start, -tc.MAX_DELTA_RAD, tc.MAX_DELTA_RAD)
        for tick in range(1, tc.RAMP_TICKS + tc.HOLD_TICKS + 1):
            self.sim.data.ctrl[self.arms] = start + min(tick / tc.RAMP_TICKS, 1) * (target - start)
            self.meter.advance()
        row = dict(step=self.count, observation=self.encoders, target_rad=target.tolist(), **action.meta)
        with (self.folder / "steps.jsonl").open("a") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")
        self.count += 1
        return StepResult(self.observe())

    def grade(self, record, scene):
        for _ in range(100):
            self.meter.advance()
        self.result = dict(interface=INTERFACE, model=tc.MODEL, material="firm", steps=self.count,
                           offset_mm=self.offset, initial_overhang_height_mm=self.initial, **self.meter.result())
        record.metadata["tray"] = self.result
        (self.folder / "result.json").write_text(json.dumps(self.result, indent=2))


class PalmScore:
    name = "broad_palm_seat"

    def __call__(self, record, target):
        return Score(value=float(record.metadata["tray"][self.name]))


class TrackingTrigger:
    name = "encoder_tracking_error"

    def should_replan(self, observation, t, store):
        if np.max(np.abs(observation.state["tracking_error"])) > .09:
            return "Joint tracking error above 0.09 rad; inspect before continuing the chunk"
        return None


class RemotePolicy(PolicyBase):
    def __init__(self, tray, workspace, process, seconds):
        self.info = PolicyInfo("terra_coding_remote", tray.space, terminal_actions=frozenset({"done"}))
        self.workspace, self.process, self.steps = workspace, process, tray.steps
        self.turn = 0
        self.deadline = time.monotonic() + seconds

    def publish(self, obs, step, ended=False):
        self.turn += 1
        images = {}
        for name, data in obs.images.items():
            images[name] = f"{name}-{self.turn:02}.jpg"
            Image.fromarray(data).save(self.workspace / images[name], quality=90)
        packet = dict(turn=self.turn, step=step, remaining=self.steps-step, ended=ended, images=images,
                      replan=obs.extra.get("replan"), state={k: v.round(4).tolist() for k, v in obs.state.items()})
        pending = self.workspace / "observation.tmp"
        pending.write_text(json.dumps(packet))
        pending.replace(self.workspace / "observation.json")

    def act(self, observation):
        step = observation.extra["env_step"]
        self.publish(observation, step)
        path = self.workspace / f"command-{self.turn}.json"
        while not path.exists():
            if self.process.poll() is not None:
                raise RuntimeError("Controller exited before issuing a command; see agent.log")
            if time.monotonic() > self.deadline:
                raise TimeoutError("Controller exceeded its wall-clock budget")
            time.sleep(.1)
        message = json.loads(path.read_text())
        rows = message["waypoints"]
        note = message["note"]
        if not isinstance(note, str) or not note.strip() or not isinstance(rows, list) or len(rows) > 4:
            raise ValueError("Malformed motion command")
        if not rows:
            return ActionChunk([], terminal=Termination("done", note))
        actions = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 14:
                raise ValueError("Expected fourteen joint angles")
            target = tc.decode(dict(left=row[:7], right=row[7:]), absolute=True)
            actions.append(Action(target.ravel(), meta={"turn": self.turn, "note": note, "requested": row}))
        print(f"Step {step}, chunk {len(actions)}: {note[:160]}", flush=True)
        return ActionChunk(actions, control_hz=2)


def episode(folder, offset, steps, model_dir, previous, practice):
    folder.mkdir()
    # Only the sensor exchange, client and transferable notes/helpers are in the agent's workspace.
    with ExitStack() as stack:
        workspace = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="g1-sim-remote-")))
        shutil.copyfile(Path(__file__).with_name("terra_remote.py"), workspace / "remote.py")
        for name in ("skills.py", "memory.md"):
            if previous and (previous / name).exists():
                shutil.copyfile(previous / name, workspace / name)
        tray = Tray(folder, offset, steps, model_dir)
        stack.callback(tray.close)
        reference = REFERENCE.replace("one fixed external RGB camera", "two fixed external RGB cameras")
        prompt = f"""You control only a simulated G1 via a remote; work only inside this scratch folder.
Goal: {GOAL} You have {steps} half-second motion slots. This is a {'practice' if practice else 'fresh test'} scene.
Use Python with remote.observe(), remote.move(waypoints, note), remote.finish(note). Wait for observation.json
on startup. These functions return measured state and two RGB image filenames. Use view_image to actually inspect
both images early, and inspect new images after contact or a failed approach. Write and use your own reusable
motion functions in skills.py. Do not search outside this directory. In practice write your observations and
directions to memory.md for a fresh agent. At test time use available skills.py and memory.md. No score feedback.
Data lists are left then right. Each action is one flat list of 14 absolute joint angles, seven left then seven
right. A move submits 1–4 such targets. Each reference slews at most .18 radians per slot. A queued chunk can
be interrupted after a slot if measured tracking error exceeds .09 rad. Take a fresh look between contact
probes. q and dq are measured joint angles and velocities, hand_q is measured finger angles, setpoint is
the last applied arm command, tracking_error is setpoint minus q. palm_xyz are encoder-derived palm points
in pelvis coordinates (x forward, y left, z up), jac_xyz are their 3x7 translational Jacobians in m/rad.
These are kinematic estimates; the camera shows the scene. You may write a Cartesian go helper using damped
least squares or direct joint moves. The system python3 may lack numpy; use standard Python or small
Jacobian-transpose steps. The hands have fixed open references. Test wrist orientation during approach to
lead with the palms. Do not assume a straight-looking hand is palm-down. End with a withdrawal and call
finish or use the full budget. After receiving ended=true stop sending actions. {reference}"""
        (folder / "task.txt").write_text(prompt)
        output = stack.enter_context((folder / "agent.log").open("w"))
        command = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                   "--sandbox", "workspace-write", "-c", 'forced_login_method="chatgpt"',
                   "-c", 'model_reasoning_effort="medium"', "-c", 'web_search="disabled"',
                   "--disable", "apps", "--disable", "plugins", "--disable", "hooks", "-m", tc.MODEL, prompt]
        env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL")}
        agent = subprocess.Popen(command, cwd=workspace, stdout=output, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env)
        try:
            policy = RemotePolicy(tray, workspace, agent, 1200)
            task = ir.Task(name="g1_tuck", scenes=[ir.Scene(id="tray", instruction=GOAL)],
                           max_steps=steps, scorer=PalmScore())
            log, = ir.eval(task, policy, tray, log_dir=str(folder / "inspect"),
                           action_manager=DefaultActionManager(triggers=[TrackingTrigger()]),
                           guard=ClampGuard(tray.space), before_scoring=tray.grade,
                           store_frames=True, fail_on_error=True)
            if log.status != "success":
                raise RuntimeError(f"Inspect Robots ended with {log.status}")
            policy.publish(tray.observe(), tray.count, ended=True)
            if agent.wait(timeout=120):
                raise RuntimeError("Controller failed to finalize its notes")
        finally:
            if agent.poll() is None:
                agent.terminate()
                agent.wait(timeout=15)
            for name in ("skills.py", "memory.md"):
                path = workspace / name
                if path.is_file() and not path.is_symlink():
                    shutil.copyfile(path, folder / name)
    print(tray.result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-episodes", type=int, default=1, choices=range(0, 17), metavar="0..16")
    parser.add_argument("--skills-from", type=Path, help="Directory containing skills.py or memory.md to carry in")
    parser.add_argument("--practice-steps", type=int, default=16, choices=range(0, 65), metavar="0..64")
    parser.add_argument("--steps", type=int, default=50, choices=range(1, 65), metavar="1..64")
    parser.add_argument("--offset-mm", type=int, default=25, choices=range(10, 41), metavar="10..40")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    root = Path(".build/terra")
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="inspect-", dir=root)).resolve()
    print(out, flush=True)
    previous = args.skills_from
    if previous and not any((previous / name).is_file() for name in ("skills.py", "memory.md")):
        parser.error("--skills-from must contain skills.py or memory.md")
    for i in range(args.practice_episodes if args.practice_steps else 0):
        practice = out / f"practice-{i+1:02}"
        episode(practice, (18, 37, 14, 32)[i % 4], args.practice_steps, args.model_dir, previous, True)
        previous = practice
    episode(out / "test", args.offset_mm, args.steps, args.model_dir, previous, False)


if __name__ == "__main__":
    main()
