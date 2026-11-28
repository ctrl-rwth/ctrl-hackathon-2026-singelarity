"""Train or evaluate the right-hand press on the seated, flexible slab."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from policies.press import ERROR_LIMIT, JOINTS, MAX_LEVEL, MODEL, PERIOD, joint_targets, next_level
from .g1_scene import G1Scene, RIM, TURN, add_robot
from .panel_scene import scene_xml
from .reach_demo import model_directory


class Press(G1Scene):
    def __init__(self, directory, height, mass):
        xml = scene_xml(height, split_stands=True)
        add_robot(xml, directory)
        geoms = xml.findall(".//body[@name='slab']//geom[@mass]")
        scale = mass / sum(float(g.get("mass")) for g in geoms)
        for geom in geoms:
            geom.set("mass", str(float(geom.get("mass")) * scale))
        super().__init__(mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")))
        self.motors = [self.model.actuator(name).id for name in JOINTS]
        pads = [
            self.model.body(f"pad_{section}_0{suffix}")
            for section in (6, 7)
            for suffix in ("_-1", "", "_1")
        ]
        self.pad_q = self.model.jnt_qposadr[[p.jntadr[0] for p in pads]]
        self.substeps = round(PERIOD / 6 / self.model.opt.timestep)
        self.reset()

    def reset(self):
        data = self.data
        mujoco.mj_resetData(self.model, data)
        data.ctrl[self.yaw] = TURN
        data.ctrl[self.pitch] = .35
        data.ctrl[self.arm[0]] = [-.4, .35, 0, 1.65, 0, 0, 0]
        data.ctrl[self.motors] = joint_targets(0)
        data.qpos[self.qpos_addresses] = data.ctrl
        mujoco.mj_forward(self.model, data)
        self.level = 0
        for _ in range(4):
            self.move(0)
        self.unloaded = data.qpos[self.pad_q].copy()

    def move(self, level):
        for fraction in np.linspace(1 / 6, 1, 6):
            waypoint = self.level + fraction * (level - self.level)
            self.data.ctrl[self.motors] = joint_targets(waypoint)
            self.data.qfrc_applied[self.robot_dofs] = self.data.qfrc_bias[self.robot_dofs]
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.level = level

    def depth(self):
        return max(0., float(np.max(self.unloaded - self.data.qpos[self.pad_q]) * 1000))


def train(directory):
    # Explore hold, advance and retreat at every level, sampling both directions.
    transitions = {}
    for height, mass in [(RIM - .002, 1.440), (RIM, 1.4775), (RIM + .002, 1.515)]:
        env = Press(directory, height, mass)
        for outbound in (True, False):
            levels = range(MAX_LEVEL + 1) if outbound else reversed(range(MAX_LEVEL + 1))
            for level in levels:
                env.move(level)
                for step in (0, -1, 1):
                    dest = level + step
                    if 0 <= dest <= MAX_LEVEL:
                        before = env.depth()
                        env.move(dest)
                        transitions.setdefault((level, step), []).append(env.depth() - before)
                        env.move(level)
        if env.data.warning.number.any():
            raise RuntimeError("MuJoCo reported a warning during exploration")

    # Fitted Q iteration with goal relabeling. Reuse each observed depth change
    # to score the same action for each possible starting target error.
    errors = np.arange(-ERROR_LIMIT, ERROR_LIMIT + 1)
    values = np.zeros((MAX_LEVEL + 1, len(errors)))
    steps = np.array([0, -1, 1])
    for _ in range(100):
        q = np.full((*values.shape, len(steps)), -np.inf)
        for i, step in enumerate(steps):
            for level in range(MAX_LEVEL + 1):
                if (level, step) not in transitions:
                    continue
                residual = errors[:, None] - transitions[level, step]
                bins = np.rint(residual).clip(-ERROR_LIMIT, ERROR_LIMIT).astype(int) + ERROR_LIMIT
                reward = -abs(residual) - .4 * abs(step)
                q[level, :, i] = (reward + .93 * values[level + step, bins]).mean(axis=1)
        values = q.max(axis=2)
    table = steps[q.argmax(axis=2)].tolist()
    MODEL.write_text(json.dumps(table) + "\n")
    print(f"Saved policy from {sum(map(len, transitions.values()))} simulated transitions.")


def trial(env, goal, table):
    env.reset()
    depths, contacts = [], []
    for _ in range(34):
        level = 0 if table is None else next_level(table, env.level, env.depth(), goal)
        env.move(level)
        depths.append(env.depth())
        contacts.append(env.touching()[1])
    while env.level:
        env.move(env.level - 1)
    for _ in range(4):
        env.move(0)
    error = max(abs(x - goal) for x in depths[-5:])
    recovered = env.depth() < 2 and not any(env.touching())
    passed = error <= 3 and all(contacts[-5:]) and recovered and not env.data.warning.number.any()
    return bool(passed), error


def evaluate(directory):
    table = json.loads(MODEL.read_text())
    for label, actor in [("ready-pose baseline", None), ("learned policy", table)]:
        results = []
        for offset, mass in [(-.003, 1.515), (-.001, 1.455), (.001, 1.500), (.003, 1.440)]:
            env = Press(directory, RIM + offset, mass)
            for goal in (8.5, 11.5, 14.5, 17.5):
                results.append(trial(env, goal, actor))
        count = sum(passed for passed, _ in results)
        print(f"{label}: {count}/{len(results)} passes; worst hold error {max(e for _, e in results):.2f} mm",
              flush=True)
    return 0 if count == len(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["train", "evaluate"])
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    directory = model_directory(args.model_dir)
    if args.operation == "train":
        train(directory)
    else:
        raise SystemExit(evaluate(directory))
