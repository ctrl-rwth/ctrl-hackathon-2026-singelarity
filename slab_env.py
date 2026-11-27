"""Training and planning environment: bring a badly placed insulation slab to where it can be pressed in.

The scene is the measured pair of trays with the calibrated flexible slab (flexible_slab.py). The
robot is left out: one force-limited block stands in for a hand, and it may only go where the
G1's hands reach. That keeps a step cheap (about 0.3 s of computing for 3 s of motion), and what
a policy learns here is something the robot can execute: "put a hand down here, on or beside the
slab, and move it this far that way".

    observation  what vision can deliver: where the slab's centre is relative to the cavity
                 (along and across the tray), its angle, and the share of sweeps left
    action       four numbers in [-1, 1]: where the hand comes down (2 numbers) and how it then
                 moves (2 numbers). A point on the slab presses on its top and drags it; a point
                 beside it pushes its side face. From one stance the point is picked inside the
                 region the hands reach, so every action can be carried out.

An episode ends when the slab's state can no longer be changed by sliding it:

    seated          flat in the cavity                                   the goal
    near edge up    far edge in the cavity, near edge on the near rail   what press.py starts from
    in, one end up  in the cavity but one end rides on an end rail       needs a press at that end
    far edge up     near edge in, far edge on the far rail               out of reach from the front
    off             it left the trays

The first two count as success. To get "near edge up" on purpose, the slab has to end up about a
centimetre towards the robot, so the far edge drops first; the reward steers there.

By default the hand is limited to what the robot reaches from ONE standing position, centred on
the outer long side of the target tray (--stance front), so a policy can be tested without
walking between sweeps. --stance any allows every side of the two-tray block.

    python slab_env.py demo                          one episode with the look-ahead planner
    python slab_env.py evaluate --episodes 48        random vs planner (add --policy FILE for PPO)
    python slab_env.py train --steps 400000          PPO; needs gymnasium and stable-baselines3
    python slab_env.py act --policy FILE --along-cm 4 --across-cm -6 --yaw-deg 20
                                                     one decision from a measured pose, no simulation

The planner tries a handful of sweeps in a copy of the simulation and keeps the best. It needs no
training, and it is the baseline a learned policy has to beat.

Nothing about friction is measured yet, so every episode draws its own values (RANGES below):
timber against slab, hand against slab, slab mass, and how stiff the slab is. MuJoCo takes the
larger friction of two touching geoms unless one has priority, so the trays and the hand are
given priority and carry the values. Replace the ranges when the team's measurements are in.

How this differs from the real thing:
  - The sim slab has 2 mm of clearance and drops in by itself once square. The real one is the
    cavity's size exactly, so it will sit on the rims until pressed.
  - A side push meets a hard face here; real wool gives about 2 cm under 5 N.
  - Dragging from the top works here because the hand sinks into the pads. By friction alone it
    would need more downward force than the hand has. Treat drags as the least certain move.
  - No arms (reach is a region, not kinematics), no lifting, no bending across the slab's width.
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

try:
    import panel_scene
except ImportError:
    sys.exit("slab_env.py builds on panel_scene.py and flexible_slab.py from the branch derck/generate-mesh. "
             "Run it from a checkout that has them (git switch derck/generate-mesh).")

DIMS = json.loads((panel_scene.ASSETS / "dimensions.json").read_text())
HALF_LENGTH, HALF_BLOCK = DIMS["outer_length"] / 2, 0.33375 + DIMS["outer_width"] / 2   # the two trays together
SLAB = np.array([DIMS["inner_length"], DIMS["inner_width"]]) / 2     # slab half-length and half-width
DEPTH = DIMS["cavity_depth"]
TARGET = np.array([0.0, -0.33375])            # centre of the cavity to fill (panel_1)
AIM = np.array([0.0, -0.012])                 # where to bring the slab's centre: a little towards the robot
HAND = np.array([0.045, 0.045, 0.06])         # half-sizes of the block that stands in for a hand
MARGIN = 0.12                                 # "any" stance: how far beside the slab the hand may come down
SWEEP = 0.25                                  # longest sweep, metres
SPEED = 0.10                                  # sweep speed, m/s
PUSH, PRESS = 25.0, 30.0                      # most the hand pushes sideways and downwards, newtons
SIDE_HEIGHT, TOP_DEPTH = 0.03, 0.03           # hand underside above the rim for a push; below the slab top for a drag
POSE_SCALE = 0.30                             # metres that map to 1 in the observation
FRONT_HALF_WIDTH, FRONT_DEPTH, FRONT_STRIP = 0.50, 0.40, 0.10
RANGES = {"timber_friction": (0.4, 0.9),      # slab on the rims and walls            (unmeasured)
          "hand_friction": (0.6, 1.4),        # hand on slab                          (unmeasured)
          "mass": (0.95, 1.05),               # times 1.478 kg; the two weighed slabs differ by 5%
          "pad_stiffness": (0.7, 1.4),        # times the value from the bottle test
          "bending": (0.8, 1.25)}             # times the value from the overhang tests
NOISE = (0.004, np.radians(1.0))              # what a camera adds to the pose: metres, radians
REWARD = {"seated": 4.0, "near edge up": 3.0, "in, one end up": 2.0, "far edge up": -1.5, "off": -3.0}
SUCCESS = ("seated", "near edge up")


def build_model(rim_height=0.798):
    """The team's tray scene with fixed trays, a free slab and one force-limited hand."""
    root = panel_scene.scene_xml(rim_height)
    world, equality = root.find("worldbody"), root.find("equality")
    for name in ("panel_1", "panel_2"):       # the trays do not move here: drop their joints and holders
        body = world.find(f"body[@name='{name}']")
        body.remove(body.find("freejoint"))
        world.remove(world.find(f"body[@name='{name}_handle']"))
        equality.remove(equality.find(f"weld[@name='{name}_hold']"))
    world.remove(world.find("body[@name='slab_handle']"))
    equality.remove(equality.find("weld[@name='slab_hold']"))
    hand = ET.SubElement(world, "body", name="hand", pos=f"0 0 {rim_height}", gravcomp="1")
    actuator = ET.SubElement(root, "actuator")
    for axis, vector, limit in (("x", "1 0 0", PUSH), ("y", "0 1 0", PUSH), ("z", "0 0 1", PRESS)):
        ET.SubElement(hand, "joint", name=f"hand_{axis}", type="slide", axis=vector, damping="20")
        ET.SubElement(actuator, "position", name=f"hand_{axis}", joint=f"hand_{axis}", kp="1500",
                      forcerange=f"{-limit} {limit}")
    ET.SubElement(hand, "geom", name="hand", type="box", size=panel_scene.vec(HAND), mass="0.6", contype="1",
                  conaffinity="3", rgba=".85 .85 .9 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def observation(offset, yaw, sweeps_left):
    """The policy's input from a slab pose: offset (m) along and across, yaw (rad), share of sweeps left."""
    return np.array([offset[0] / POSE_SCALE, offset[1] / POSE_SCALE, np.sin(2 * yaw), np.cos(2 * yaw), sweeps_left],
                    dtype=np.float32)


def front_depth(x):
    """How far into the block a hand reaches at sideways position x, from the one front stance."""
    return FRONT_DEPTH * np.sqrt(max(0.0, 1 - (x / FRONT_HALF_WIDTH) ** 2))


def reachable(stance, x, y):
    """True if a hand can be at (x, y) in the tray block's frame.

    "front": the robot stands centred at the outer long side of the target tray. Its hands cover
    a half-ellipse 50 cm to either side and 40 cm into the block (what tools/reach_map.py finds at
    this rim height with a forward lean), plus a 10 cm strip in front of the tray.
    "any": within 40 cm of any outer side of the two-tray block.
    """
    if stance == "front":
        depth = y + HALF_BLOCK
        return abs(x) <= FRONT_HALF_WIDTH + 1e-9 and -FRONT_STRIP - 1e-9 <= depth <= front_depth(x) + 1e-9
    inside = min(x + HALF_LENGTH, HALF_LENGTH - x, y + HALF_BLOCK, HALF_BLOCK - y)
    return -0.20 <= inside <= 0.40


def sweep_from_action(action, offset, yaw, stance="front"):
    """Turn a policy action into a sweep in the tray block's frame, given the slab pose.

    Returns (x, y, height above the rim, heading, length, on_top).

    "front": the first two numbers pick a point inside the reach region and the last two a move
    in the tray's frame, shortened if needed so that it ends inside the region.
    "any": the first two numbers pick a point in the slab's frame, out to MARGIN beyond its edges,
    and the last two a move in the slab's frame; such a sweep may turn out to be out of reach.
    """
    action = np.clip(np.asarray(action, float), -1, 1)
    move = action[2:] * SWEEP / max(1.0, np.linalg.norm(action[2:]))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    if stance == "front":
        x = FRONT_HALF_WIDTH * action[0]
        depth = -FRONT_STRIP + (action[1] + 1) / 2 * (front_depth(x) + FRONT_STRIP)
        start = np.array([x, depth - HALF_BLOCK])
        for share in np.linspace(1, 0, 26):                      # shorten the move until it ends in reach
            if reachable(stance, *(start + share * move)):
                break
        move = share * move
    else:
        start = TARGET + offset + rotation @ (action[:2] * (SLAB + MARGIN))
        move = rotation @ move
    on_top = bool(np.all(np.abs(rotation.T @ (start - TARGET - offset)) <= SLAB))
    height = DEPTH - TOP_DEPTH if on_top else SIDE_HEIGHT
    return float(start[0]), float(start[1]), height, float(np.arctan2(move[1], move[0])), float(np.linalg.norm(move)), on_top


class SlabEnv:
    """reset() puts the slab somewhere wrong; step(action) sweeps the hand once."""

    def __init__(self, stance="front", rim_height=0.798, horizon=10, noise=True):
        self.model = build_model(rim_height)
        self.data = mujoco.MjData(self.model)
        self.rim, self.stance, self.horizon, self.noise = rim_height, stance, horizon, noise
        model = self.model
        self.slab = model.body("slab").id
        self.ends = [model.body("section_0").id, model.body(f"section_{panel_scene.add_flexible_slab.__globals__['SEGMENTS'] - 1}").id]
        self.slab_q = model.joint("slab_free").qposadr[0]
        self.hand_q = np.array([model.joint(f"hand_{a}").qposadr[0] for a in "xyz"])
        self.hand_v = np.array([model.joint(f"hand_{a}").dofadr[0] for a in "xyz"])
        self.hand_u = np.array([model.actuator(f"hand_{a}").id for a in "xyz"])
        self.park = 0.45                      # hand height above the rim between sweeps
        self.on_rails, self.seated_z = rim_height + DEPTH / 2, rim_height - DEPTH / 2
        self.steps = 0
        self.rng = np.random.default_rng()
        # What gets redrawn per episode. Trays and hand take priority, so their friction is the one used.
        names = [model.body(b).name for b in range(model.nbody)]
        self.slab_bodies = np.array([b for b, n in enumerate(names) if n.startswith(("slab", "section_", "pad_"))])
        self.tray_geoms = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("panel_")])
        self.hand_geom = model.geom("hand").id
        model.geom_priority[self.tray_geoms], model.geom_priority[self.hand_geom] = 1, 2
        owner = [names[b] for b in model.jnt_bodyid]
        self.pad_joints = np.array([j for j, n in enumerate(owner) if n.startswith("pad_")])
        self.hinge_joints = np.array([j for j, n in enumerate(owner) if n.startswith("section_")])
        self.nominal = {"mass": model.body_mass[self.slab_bodies].copy(), "inertia": model.body_inertia[self.slab_bodies].copy(),
                        "pad": model.jnt_stiffness[self.pad_joints].copy(), "hinge": model.jnt_stiffness[self.hinge_joints].copy()}
        self.drawn = {}

    # ---- state
    def pose(self):
        """Slab centre relative to the target cavity (m along, m across) and its yaw (rad).

        The yaw is taken modulo half a turn: the slab looks the same turned end for end, and that
        is also all a camera can tell.
        """
        rotation = self.data.xmat[self.slab].reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        return self.data.xpos[self.slab][:2] - TARGET, (yaw + np.pi / 2) % np.pi - np.pi / 2

    def heights(self):
        """How far above their seated height the slab's long edges are (m), at its two ends and its
        middle: a 3 x 2 array of (near edge, far edge). Seated is 0, lying on the rims is one
        cavity depth. Measuring at the ends as well means an edge only counts as "in" when it is
        in along its whole length, which it cannot be unless the slab is lined up."""
        rows = []
        for body in (self.ends[0], self.slab, self.ends[1]):
            rotation, centre = self.data.xmat[body].reshape(3, 3), self.data.xpos[body]
            across = rotation[:, 1] * np.sign(rotation[1, 1] or 1.0)      # pointing away from the robot
            rows.append([(centre - SLAB[1] * across)[2], (centre + SLAB[1] * across)[2]])
        return np.array(rows) - self.seated_z

    def outcome(self):
        """The state the slab is in: one of the five in the module description, or "on top"."""
        edges = self.heights()
        near, far = edges[:, 0], edges[:, 1]
        offset, _ = self.pose()
        if edges[1].mean() < -0.15 or abs(offset[0]) > 0.9 or abs(offset[1]) > 0.7:
            return "off"
        if edges.max() < 0.02:
            return "seated"
        if edges[1].max() < 0.02 and (edges[0].max() < 0.02 or edges[2].max() < 0.02):
            return "in, one end up"
        if far.max() < 0.03 and near.min() > 0.05:
            return "near edge up"
        if near.max() < 0.03 and far.min() > 0.05:
            return "far edge up"
        return "on top"

    def error(self):
        offset, yaw = self.pose()
        return float(np.hypot(*(offset - AIM)) / 0.10 + abs(yaw) / 0.35)

    def observe(self):
        offset, yaw = self.pose()
        if self.noise:
            offset, yaw = offset + self.rng.normal(0, NOISE[0], 2), yaw + self.rng.normal(0, NOISE[1])
        return observation(offset, yaw, 1 - self.steps / self.horizon)

    def snapshot(self):
        state = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return state, self.steps

    def restore(self, saved):
        mujoco.mj_setState(self.model, self.data, saved[0], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.steps = saved[1]

    def reachable(self, x, y):
        return reachable(self.stance, x, y)

    # ---- episodes
    def _place_hand(self, x, y):
        self.data.qpos[self.hand_q] = self.data.ctrl[self.hand_u] = (x, y, self.park + HAND[2])
        self.data.qvel[self.hand_v] = 0

    def _draw_physics(self):
        """New friction, mass and stiffness for this episode, from RANGES."""
        self.drawn = {key: float(self.rng.uniform(*span)) for key, span in RANGES.items()}
        model = self.model
        model.geom_friction[self.tray_geoms, 0] = self.drawn["timber_friction"]
        model.geom_friction[self.hand_geom, 0] = self.drawn["hand_friction"]
        model.body_mass[self.slab_bodies] = self.nominal["mass"] * self.drawn["mass"]
        model.body_inertia[self.slab_bodies] = self.nominal["inertia"] * self.drawn["mass"]
        model.jnt_stiffness[self.pad_joints] = self.nominal["pad"] * self.drawn["pad_stiffness"]
        model.jnt_stiffness[self.hinge_joints] = self.nominal["hinge"] * self.drawn["bending"]

    def reset(self, seed=None, case="any"):
        """Lay the slab down wrongly and let it settle.

        `case`: diagonal (turned 10 to 30 degrees), toward (up to 22 cm towards the robot, hanging
        over the near side), away (up to 15 cm too far), along (up to 20 cm along the tray), or
        any of them. Starts that already ended up in the cavity or off the trays are redrawn.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        wide = 1.6 if self.stance != "front" else 1.0             # one stance cannot fetch from as far away
        while True:
            kind = case if case != "any" else self.rng.choice(["diagonal", "toward", "away", "along"])
            sign = self.rng.choice([-1, 1], size=2)
            offset = np.array([self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.06, 0.04)])
            yaw = sign[0] * np.radians(self.rng.uniform(0, 6))
            if kind == "diagonal":
                yaw = sign[0] * np.radians(self.rng.uniform(10, 30 * wide))
            elif kind == "toward":
                offset[1] = -self.rng.uniform(0.06, 0.22)
            elif kind == "away":
                offset[1] = self.rng.uniform(0.05, 0.15 * wide)
            else:
                offset[0] = sign[1] * self.rng.uniform(0.06, 0.20 * wide)
            mujoco.mj_resetData(self.model, self.data)
            self._draw_physics()
            self.data.qpos[self.slab_q:self.slab_q + 7] = (*(TARGET + offset), self.on_rails + 0.01,
                                                           np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
            self._place_hand(0.0, -1.2)
            mujoco.mj_step(self.model, self.data, nstep=500)
            if self.outcome() == "on top":
                break
        self.steps = 0
        return self.observe()

    def sweep(self, x, y, height, heading, length):
        """Bring the hand down at (x, y) with its underside `height` above the rim, then move it
        `length` along `heading`. Returns False, and does nothing, if the hand cannot reach."""
        end = np.array([x + length * np.cos(heading), y + length * np.sin(heading)])
        if not (self.reachable(x, y) and self.reachable(*end)):
            return False
        top, low = self.park + HAND[2], height + HAND[2]
        self._place_hand(x, y)
        start = np.array([x, y, top])
        for seconds, goal in ((0.5, (x, y, low)), (max(length / SPEED, 0.05) + 0.2, (*end, low)), (0.4, (*end, top))):
            ticks = int(seconds / (10 * self.model.opt.timestep))
            for tick in range(ticks):
                blend = min(1.0, (tick + 1) / max(ticks - 10, 1))        # arrive a little early, then hold
                self.data.ctrl[self.hand_u] = start + (np.array(goal) - start) * blend
                mujoco.mj_step(self.model, self.data, nstep=10)
            start = np.array(goal)
        self._place_hand(0.0, -1.2)
        mujoco.mj_step(self.model, self.data, nstep=250)
        return True

    def step(self, action):
        """One sweep. Returns the usual (observation, reward, terminated, truncated, info)."""
        x, y, height, heading, length, on_top = sweep_from_action(action, *self.pose(), self.stance)
        before = self.error()
        valid = self.sweep(x, y, height, heading, length)
        self.steps += 1
        outcome = self.outcome()
        reward = before - self.error() - 0.02 - (0.0 if valid else 0.1) + REWARD.get(outcome, 0.0)
        offset, yaw = self.pose()
        info = {"valid": valid, "outcome": outcome, "success": outcome in SUCCESS, "on_top": on_top,
                "sweep": [round(v, 3) for v in (x, y, height, heading, length)],
                "offset_cm": (100 * offset).round(1).tolist(), "yaw_deg": round(float(np.degrees(yaw)), 1)}
        return self.observe(), float(reward), outcome != "on top", self.steps >= self.horizon, info


def look_ahead(env, rng, candidates=16):
    """Try `candidates` random sweeps in the simulation from the present state; return the best."""
    saved, best, best_reward = env.snapshot(), None, -np.inf
    for _ in range(candidates):
        for _ in range(50):                                      # only sweeps the hand can actually make
            action = rng.uniform(-1, 1, 4)
            x, y, _, heading, length, _ = sweep_from_action(action, *env.pose(), env.stance)
            if env.reachable(x, y) and env.reachable(x + length * np.cos(heading), y + length * np.sin(heading)):
                break
        _, reward, _, _, _ = env.step(action)
        env.restore(saved)
        if reward > best_reward:
            best, best_reward = action, reward
    return best


def load_policy(path):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def episode(arguments):
    """One episode with a named policy. Returns (outcome, sweeps used, start case)."""
    policy, seed, case, candidates, stance = arguments
    env, rng = SlabEnv(stance), np.random.default_rng(seed + 1000)
    obs = env.reset(seed=seed, case=case)
    model = load_policy(policy) if policy not in ("random", "planner") else None
    info, used = {"outcome": "on top"}, 0
    for used in range(1, env.horizon + 1):
        if model is not None:
            action = model.predict(obs, deterministic=True)[0]
        else:
            action = look_ahead(env, rng, candidates) if policy == "planner" else rng.uniform(-1, 1, 4)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return info["outcome"], used


def describe(env):
    offset, yaw = env.pose()
    return (f"{100 * offset[0]:+5.1f} cm along, {100 * offset[1]:+5.1f} cm across, turned {np.degrees(yaw):+5.1f} deg"
            f"  [{env.outcome()}]")


def describe_sweep(x, y, height, heading, length, on_top):
    kind = "press on top and drag" if on_top else "push the side"
    return (f"{kind}: hand down at ({x:+.2f}, {y:+.2f}) m, underside {100 * height:.0f} cm above the rim, "
            f"then {100 * length:.0f} cm towards {np.degrees(heading):+.0f} deg")


def make_gym(stance):
    """The same environment behind the Gymnasium interface, for off-the-shelf RL libraries."""
    import gymnasium

    class SlabGym(gymnasium.Env):
        def __init__(self):
            self.env = SlabEnv(stance)
            self.observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (5,), np.float32)
            self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (4,), np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return self.env.reset(seed=seed), {}

        def step(self, action):
            return self.env.step(action)

    return SlabGym


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    class Progress(BaseCallback):
        """Print how recent episodes ended, and keep the best policy so far on disk."""

        def _on_training_start(self):
            self.recent, self.best, self.next_report = [], -1.0, 0

        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.recent.append(info["outcome"])
            if self.num_timesteps >= self.next_report and len(self.recent) >= 100:
                window = self.recent[-400:]
                rate = float(np.mean([o in SUCCESS for o in window]))
                counts = Counter(window)
                print(f"steps {self.num_timesteps:8d}   success {100 * rate:5.1f}%   "
                      + "  ".join(f"{name}: {100 * counts[name] / len(window):.0f}%" for name in (*REWARD, "on top")), flush=True)
                if rate > self.best:
                    self.best = rate
                    self.model.save(args.out / "best")
                self.model.save(args.out / "latest")
                self.next_report = self.num_timesteps + args.report
            return True

    args.out.mkdir(parents=True, exist_ok=True)
    vector = make_vec_env(make_gym(args.stance), n_envs=args.workers, seed=args.seed, vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", vector, n_steps=max(16, 2048 // args.workers), batch_size=256, gamma=0.95, ent_coef=0.003,
                policy_kwargs={"net_arch": [128, 128]}, seed=args.seed, device="cpu", verbose=0)
    model.learn(total_timesteps=args.steps, callback=Progress())
    model.save(args.out / "latest")
    print(f"policies saved in {args.out}: best.zip (highest success rate seen) and latest.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("demo", "evaluate", "train", "act"))
    parser.add_argument("--stance", choices=("front", "any"), default="front", help="Where the hand may go")
    parser.add_argument("--policy", help="A trained policy (.zip) to use instead of the planner")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--case", choices=("any", "diagonal", "toward", "away", "along"), default="any")
    parser.add_argument("--candidates", type=int, default=16, help="Sweeps the planner tries per decision")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400_000, help="train: environment steps")
    parser.add_argument("--report", type=int, default=10_000, help="train: steps between progress lines")
    parser.add_argument("--out", type=Path, default=Path("runs/slab_ppo"), help="train: folder for the policies")
    parser.add_argument("--along-cm", type=float, help="act: slab centre minus cavity centre, along the tray")
    parser.add_argument("--across-cm", type=float, help="act: the same across the tray, away from the robot is +")
    parser.add_argument("--yaw-deg", type=float, help="act: slab angle, anticlockwise seen from above")
    parser.add_argument("--sweeps-left", type=float, default=1.0, help="act: share of the sweep budget left, 0 to 1")
    args = parser.parse_args()

    if args.command == "train":
        train(args)
        return 0

    if args.command == "act":
        if None in (args.along_cm, args.across_cm, args.yaw_deg) or not args.policy:
            parser.error("act needs --policy, --along-cm, --across-cm and --yaw-deg")
        offset, yaw = np.array([args.along_cm, args.across_cm]) / 100, np.radians(args.yaw_deg)
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
        action = load_policy(args.policy).predict(observation(offset, yaw, args.sweeps_left), deterministic=True)[0]
        x, y, height, heading, length, on_top = sweep_from_action(action, offset, yaw, args.stance)
        ok = reachable(args.stance, x, y) and reachable(args.stance, x + length * np.cos(heading), y + length * np.sin(heading))
        print(describe_sweep(x, y, height, heading, length, on_top) + ("" if ok else "   [OUT OF REACH for this stance]"))
        print(json.dumps({"x": x, "y": y, "height_above_rim": height, "heading_rad": heading, "length": length,
                          "on_top": on_top, "reachable": bool(ok), "frame": "tray block: x along the trays, y across, "
                          "origin between the two trays; target cavity centre at (0, -0.33375)"}))
        return 0

    if args.command == "demo":
        env, rng = SlabEnv(args.stance), np.random.default_rng(args.seed + 1000)
        obs = env.reset(seed=args.seed, case=args.case)
        model = load_policy(args.policy) if args.policy else None
        print(f"start:    {describe(env)}")
        for number in range(1, env.horizon + 1):
            action = model.predict(obs, deterministic=True)[0] if model else look_ahead(env, rng, args.candidates)
            sweep = sweep_from_action(action, *env.pose(), env.stance)
            obs, _, terminated, truncated, info = env.step(action)
            print(f"sweep {number:2d}: {describe_sweep(*sweep)}{'' if info['valid'] else '  [out of reach, skipped]'}\n"
                  f"          -> {describe(env)}")
            if terminated or truncated:
                break
        return 0 if info["success"] else 1

    from multiprocessing import Pool

    for policy in ["random", "planner"] + ([args.policy] if args.policy else []):
        jobs = [(policy, args.seed + i, args.case, args.candidates, args.stance) for i in range(args.episodes)]
        with Pool(args.workers) as pool:
            results = pool.map(episode, jobs)
        counts = Counter(outcome for outcome, _ in results)
        good = [used for outcome, used in results if outcome in SUCCESS]
        name = policy if policy in ("random", "planner") else "policy"
        print(f"{name:8s}: success {len(good):2d}/{len(results)}"
              + (f" in {np.mean(good):.1f} sweeps" if good else "") + "   |   "
              + ",  ".join(f"{label} {counts[label]}" for label in (*REWARD, "on top") if counts[label]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
