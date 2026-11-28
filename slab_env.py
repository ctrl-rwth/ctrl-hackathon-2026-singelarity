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
from copy import deepcopy
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

try:                                          # derck/generate-mesh keeps the scenes in the sim package
    from sim import panel_scene
    from sim.flexible_slab import SEGMENTS
except ImportError:
    try:                                      # before that refactor they were top-level modules
        import panel_scene
        from flexible_slab import SEGMENTS
    except ImportError:
        sys.exit("slab_env.py builds on the tray scene and flexible slab from the branch derck/generate-mesh "
                 "(sim/panel_scene.py, sim/flexible_slab.py). Run it from a checkout that has them, or put one "
                 "on PYTHONPATH.")

from slab_policy import (AIM, DEPTH, HALF_BLOCK, HALF_LENGTH, SLAB, SWEEP, TARGET, TRAY, decide, load_policy,
                         observation, reachable, sweep_from_action, wrap)

DIMS = json.loads((panel_scene.ASSETS / "dimensions.json").read_text())
for key in ("outer_length", "outer_width", "inner_length", "inner_width", "cavity_depth", "rim_width"):
    assert abs(DIMS[key] - TRAY[key]) < 1e-9, f"slab_policy.TRAY['{key}'] no longer matches the measured dimensions"
HAND = np.array([0.045, 0.045, 0.06])         # half-sizes of the block that stands in for a hand
SPEED = 0.10                                  # sweep speed, m/s
PUSH, PRESS = 25.0, 20.0                      # most the hand pushes sideways and downwards, newtons (matches press.py 20 N abort)
RANGES = {"timber_friction": (1.1, 1.65),     # slab on timber: measured tilt slip at 54 deg -> mu_s = tan(54 deg) = 1.38
          "hand_friction": (0.6, 1.4),        # hand on slab                          (unmeasured)
          "batt_friction": (0.6, 1.2),        # slab on installed batt (scenario 2)   (unmeasured)
          "mass": (0.95, 1.05),               # times 1.478 kg; the two weighed slabs differ by 5%
          "pad_stiffness": (0.7, 1.4),        # times the value from the bottle test
          "bending": (0.8, 1.25)}             # times the value from the overhang tests
NOISE = (0.004, np.radians(1.0))              # what a camera adds to the pose: metres, radians
REWARD = {"seated": 4.0, "near edge up": 3.0, "in, one end up": 2.0, "far edge up": -1.5, "off": -3.0}
SUCCESS = ("seated", "near edge up")


def build_model(rim_height=0.798, slab_model="biaxial-firm", filled_tray=False, bimanual=False):
    """The team's tray scene with fixed trays, a free slab and one (or two) force-limited hands."""
    root = panel_scene.scene_xml(rim_height, slab_model=slab_model)
    # Drop explicit slab-tray contact pairs so per-episode geom_friction randomization
    # on tray_geoms (priority 1) actually takes effect in MuJoCo and MuJoCo Warp.
    contacts = root.find("contact")
    if contacts is not None:
        root.remove(contacts)
    world, equality = root.find("worldbody"), root.find("equality")
    if filled_tray:
        fill = deepcopy(world.find("body[@name='slab']"))
        fill.remove(fill.find("freejoint"))
        fill.set("pos", panel_scene.vec((0, 0, DIMS["outer_depth"] / 2 - DEPTH / 2)))
        for section in fill.iter("body"):
            for hinge in section.findall("joint[@type='hinge']"):
                section.remove(hinge)
        for node in fill.iter():
            name = node.get("name")
            if name:
                node.set("name", "installed_" + name)
            if node.tag == "geom":
                if name and name.startswith("pad_surface_"):
                    node.set("priority", "1")
                    node.set("friction", "0.8 .01 .001")
                    node.set("contype", "1")
                    node.set("conaffinity", "2")
                else:
                    node.set("contype", "0")
                    node.set("conaffinity", "0")
        world.find("body[@name='panel_2']").append(fill)
        # Keep the default slab pose over panel_1 so initial mj_forward has no overlap with panel_2's batt.
        world.find("body[@name='slab']").set("pos", panel_scene.vec((0, TARGET[1], rim_height + DEPTH / 2 + 0.02)))
        skins = root.find("deformable")
        if skins is not None:
            skin = deepcopy(skins.find("skin[@name='slab_surface']"))
            skin.set("name", "installed_surface")
            for bone in skin.findall("bone"):
                bone.set("body", "installed_" + bone.get("body"))
            skins.append(skin)
    for name in ("panel_1", "panel_2"):       # the trays do not move here: drop their joints and holders
        body = world.find(f"body[@name='{name}']")
        body.remove(body.find("freejoint"))
        world.remove(world.find(f"body[@name='{name}_handle']"))
        equality.remove(equality.find(f"weld[@name='{name}_hold']"))
    world.remove(world.find("body[@name='slab_handle']"))
    equality.remove(equality.find("weld[@name='slab_hold']"))
    hand_names = ("hand", "hand2") if bimanual else ("hand",)
    actuator = ET.SubElement(root, "actuator")
    for hname, rgba in zip(hand_names, (".85 .85 .9 1", ".75 .85 .95 1")):
        hand = ET.SubElement(world, "body", name=hname, pos=f"0 0 {rim_height}", gravcomp="1")
        for axis, vector, limit in (("x", "1 0 0", PUSH), ("y", "0 1 0", PUSH), ("z", "0 0 1", PRESS)):
            ET.SubElement(hand, "joint", name=f"{hname}_{axis}", type="slide", axis=vector, damping="20")
            ET.SubElement(actuator, "position", name=f"{hname}_{axis}", joint=f"{hname}_{axis}", kp="1500",
                          forcerange=f"{-limit} {limit}")
        ET.SubElement(hand, "geom", name=hname, type="box", size=panel_scene.vec(HAND), mass="0.6", contype="1",
                      conaffinity="3", rgba=rgba)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SlabEnv:
    """reset() puts the slab somewhere wrong; step(action) sweeps the hand(s) once."""

    def __init__(self, stance="front", rim_height=0.798, horizon=10, noise=True, slab_model="biaxial-firm",
                 filled_tray=False, with_history=False, bimanual=False, max_length=None):
        self.model = build_model(rim_height, slab_model=slab_model, filled_tray=filled_tray, bimanual=bimanual)
        self.data = mujoco.MjData(self.model)
        self.rim, self.stance, self.horizon, self.noise = rim_height, stance, horizon, noise
        self.filled_tray, self.with_history, self.bimanual, self.max_length = filled_tray, with_history, bimanual, max_length
        model = self.model
        self.slab = model.body("slab").id
        self.ends = [model.body("section_0").id, model.body(f"section_{SEGMENTS - 1}").id]
        self.slab_q = model.joint("slab_free").qposadr[0]
        self.hand_q = np.array([model.joint(f"hand_{a}").qposadr[0] for a in "xyz"])
        self.hand_v = np.array([model.joint(f"hand_{a}").dofadr[0] for a in "xyz"])
        self.hand_u = np.array([model.actuator(f"hand_{a}").id for a in "xyz"])
        if bimanual:
            self.hand2_q = np.array([model.joint(f"hand2_{a}").qposadr[0] for a in "xyz"])
            self.hand2_v = np.array([model.joint(f"hand2_{a}").dofadr[0] for a in "xyz"])
            self.hand2_u = np.array([model.actuator(f"hand2_{a}").id for a in "xyz"])
            self.hand2_geom = model.geom("hand2").id
            model.geom_priority[self.hand2_geom] = 2
        else:
            self.hand2_q = self.hand2_v = self.hand2_u = self.hand2_geom = None
        self.park = 0.45                      # hand height above the rim between sweeps
        self.on_rails, self.seated_z = rim_height + DEPTH / 2, rim_height - DEPTH / 2
        self.steps = 0
        self.rng = np.random.default_rng()
        # What gets redrawn per episode. Trays and hand take priority, so their friction is the one used.
        names = [model.body(b).name for b in range(model.nbody)]
        self.slab_bodies = np.array([b for b, n in enumerate(names) if n.startswith(("slab", "section_", "pad_"))])
        self.tray_geoms = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("panel_")])
        self.installed_geoms = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("installed_")], dtype=int)
        self.hand_geom = model.geom("hand").id
        model.geom_priority[self.tray_geoms], model.geom_priority[self.hand_geom] = 1, 2
        if len(self.installed_geoms):
            model.geom_priority[self.installed_geoms] = 1
        owner = [names[b] for b in model.jnt_bodyid]
        self.pad_joints = np.array([j for j, n in enumerate(owner) if n.startswith("pad_")])
        self.hinge_joints = np.array([j for j, n in enumerate(owner) if n.startswith("section_")])
        self.nominal = {"mass": model.body_mass[self.slab_bodies].copy(), "inertia": model.body_inertia[self.slab_bodies].copy(),
                        "pad": model.jnt_stiffness[self.pad_joints].copy(), "hinge": model.jnt_stiffness[self.hinge_joints].copy()}
        self.drawn = {}
        self._last_action = np.zeros(4, dtype=np.float32)
        self._prev_obs = None
        self._delta_obs = (np.zeros(2, dtype=np.float32), 0.0)

    # ---- state
    def pose(self):
        """Slab centre relative to the target cavity (m along, m across) and its yaw (rad).

        The yaw is taken modulo half a turn: the slab looks the same turned end for end, and that
        is also all a camera can tell.
        """
        rotation = self.data.xmat[self.slab].reshape(3, 3)
        return self.data.xpos[self.slab][:2] - TARGET, wrap(np.arctan2(rotation[1, 0], rotation[0, 0]))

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
        if not self.with_history:
            return observation(offset, yaw, 1 - self.steps / self.horizon)
        if self._prev_obs is not None:
            self._delta_obs = (offset - self._prev_obs[0], wrap(yaw - self._prev_obs[1]))
        self._prev_obs = (offset.copy(), float(yaw))
        return observation(offset, yaw, 1 - self.steps / self.horizon,
                           history=(self._last_action, self._delta_obs[0], self._delta_obs[1]))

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
    def _place_hand(self, x, y, x2=None, y2=None):
        self.data.qpos[self.hand_q] = self.data.ctrl[self.hand_u] = (x, y, self.park + HAND[2])
        self.data.qvel[self.hand_v] = 0
        if self.bimanual:
            px2, py2 = (0.2, -1.2) if x2 is None else (x2, y2)
            self.data.qpos[self.hand2_q] = self.data.ctrl[self.hand2_u] = (px2, py2, self.park + HAND[2])
            self.data.qvel[self.hand2_v] = 0

    def _draw_physics(self):
        """New friction, mass and stiffness for this episode, from RANGES."""
        self.drawn = {key: float(self.rng.uniform(*span)) for key, span in RANGES.items()}
        model = self.model
        model.geom_friction[self.tray_geoms, 0] = self.drawn["timber_friction"]
        if len(self.installed_geoms):
            model.geom_friction[self.installed_geoms, 0] = self.drawn["batt_friction"]
        model.geom_friction[self.hand_geom, 0] = self.drawn["hand_friction"]
        if self.bimanual:
            model.geom_friction[self.hand2_geom, 0] = self.drawn["hand_friction"]
        model.body_mass[self.slab_bodies] = self.nominal["mass"] * self.drawn["mass"]
        model.body_inertia[self.slab_bodies] = self.nominal["inertia"] * self.drawn["mass"]
        model.jnt_stiffness[self.pad_joints] = self.nominal["pad"] * self.drawn["pad_stiffness"]
        model.jnt_stiffness[self.hinge_joints] = self.nominal["hinge"] * self.drawn["bending"]

    def reset(self, seed=None, case="any"):
        """Lay the slab down wrongly and let it settle.

        `case`: diagonal (turned 10 to 30 degrees), toward (up to 22 cm towards the robot, hanging
        over the near side), away (up to 15 cm too far), along (up to 20 cm along the tray),
        seam (bridging the filled second tray and empty target tray), or any of them.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        wide = 1.6 if self.stance != "front" else 1.0             # one stance cannot fetch from as far away
        while True:
            if case == "any" and self.filled_tray:
                kind = "seam"
            else:
                kind = case if case != "any" else self.rng.choice(["diagonal", "toward", "away", "along"])
            sign = self.rng.choice([-1, 1], size=2)
            offset = np.array([self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.06, 0.04)])
            yaw = sign[0] * np.radians(self.rng.uniform(0, 6))
            if kind == "seam":
                offset[1] = self.rng.uniform(0.18, 0.34)
            elif kind == "diagonal":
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
        self._last_action = np.zeros(4, dtype=np.float32)
        self._prev_obs = None
        self._delta_obs = (np.zeros(2, dtype=np.float32), 0.0)
        return self.observe()

    def sweep(self, x, y, height, heading, length, two_hands=False):
        """Bring the hand(s) down at (x, y) [and (-x, y) if two_hands] with underside `height`
        above the rim, then move `length` along `heading`."""
        dx, dy = length * np.cos(heading), length * np.sin(heading)
        end = np.array([x + dx, y + dy])
        if not (self.reachable(x, y) and self.reachable(*end)):
            return False
        use_both = bool(two_hands and self.bimanual)
        if use_both:
            x2, y2 = -x, y
            end2 = np.array([x2 + dx, y2 + dy])
            if not (self.reachable(x2, y2) and self.reachable(*end2)):
                return False
        top, low = self.park + HAND[2], height + HAND[2]
        self._place_hand(x, y, x2 if use_both else None, y2 if use_both else None)
        start = np.array([x, y, top])
        start2 = np.array([x2, y2, top]) if use_both else None
        phases = (
            (0.5, (x, y, low), (x2, y2, low) if use_both else None),
            (max(length / SPEED, 0.05) + 0.2, (*end, low), (*end2, low) if use_both else None),
            (0.4, (*end, top), (*end2, top) if use_both else None),
        )
        for seconds, goal, goal2 in phases:
            ticks = int(seconds / (10 * self.model.opt.timestep))
            for tick in range(ticks):
                blend = min(1.0, (tick + 1) / max(ticks - 10, 1))        # arrive a little early, then hold
                self.data.ctrl[self.hand_u] = start + (np.array(goal) - start) * blend
                if use_both:
                    self.data.ctrl[self.hand2_u] = start2 + (np.array(goal2) - start2) * blend
                mujoco.mj_step(self.model, self.data, nstep=10)
            start = np.array(goal)
            if use_both:
                start2 = np.array(goal2)
        self._place_hand(0.0, -1.2)
        mujoco.mj_step(self.model, self.data, nstep=250)
        return True

    def step(self, action):
        """One sweep. Returns the usual (observation, reward, terminated, truncated, info)."""
        act = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        self._last_action = act[:4].reshape(4)
        two_hands = bool(self.bimanual and len(act) >= 5 and act[4] > 0.0)
        x, y, height, heading, length, on_top = sweep_from_action(act[:4], *self.pose(), self.stance)
        if two_hands:
            dy = length * np.sin(heading)
            heading = float(np.arctan2(dy, 0.0))
            length = float(abs(dy))
        if self.max_length is not None:
            length = min(length, float(self.max_length))
        before = self.error()
        valid = self.sweep(x, y, height, heading, length, two_hands=two_hands)
        self.steps += 1
        outcome = self.outcome()
        reward = before - self.error() - 0.02 - (0.0 if valid else 0.1) + REWARD.get(outcome, 0.0)
        offset, yaw = self.pose()
        info = {"valid": valid, "outcome": outcome, "success": outcome in SUCCESS, "on_top": on_top,
                "bimanual": two_hands,
                "sweep": [round(v, 3) for v in (x, y, height, heading, length)],
                "offset_cm": (100 * offset).round(1).tolist(), "yaw_deg": round(float(np.degrees(yaw)), 1)}
        return self.observe(), float(reward), outcome != "on top", self.steps >= self.horizon, info


def look_ahead(env, rng, candidates=16):
    """Try `candidates` random sweeps in the simulation from the present state; return the best."""
    saved, best, best_reward = env.snapshot(), None, -np.inf
    dim = 5 if env.bimanual else 4
    for _ in range(candidates):
        for _ in range(50):                                      # only sweeps the hand can actually make
            action = rng.uniform(-1, 1, dim)
            x, y, _, heading, length, _ = sweep_from_action(action[:4], *env.pose(), env.stance)
            dx, dy = length * np.cos(heading), length * np.sin(heading)
            ok = env.reachable(x, y) and env.reachable(x + dx, y + dy)
            if ok and env.bimanual and action[4] > 0:
                ok = env.reachable(-x, y) and env.reachable(-x + dx, y + dy)
            if ok:
                break
        _, reward, _, _, _ = env.step(action)
        env.restore(saved)
        if reward > best_reward:
            best, best_reward = action, reward
    return best


def episode(arguments):
    """One episode with a named policy. Returns (outcome, sweeps used, start case)."""
    policy, seed, case, candidates, stance, sample = arguments
    env, rng = SlabEnv(stance), np.random.default_rng(seed + 1000)
    obs = env.reset(seed=seed, case=case)
    model = load_policy(policy) if policy not in ("random", "planner") else None
    info, used = {"outcome": "on top"}, 0
    for used in range(1, env.horizon + 1):
        if model is not None:
            action = model.predict(obs, deterministic=not sample)[0]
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
    parser.add_argument("--sample", action="store_true", help="Policy: draw each sweep from its distribution instead of "
                        "taking the most likely one, so it does not repeat a sweep that did nothing")
    parser.add_argument("--policy-only", action="store_true", help="evaluate: skip the random and planner baselines")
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
        choice = decide(load_policy(args.policy), args.along_cm / 100, args.across_cm / 100, np.radians(args.yaw_deg),
                        args.sweeps_left, args.stance, args.sample)
        if choice["press"]:
            print("the slab is lined up: stop sweeping and press")
        print(describe_sweep(choice["x"], choice["y"], choice["height_above_rim"], choice["heading"], choice["length"],
                             choice["on_top"]))
        print(json.dumps(choice))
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

    for policy in ([] if args.policy_only else ["random", "planner"]) + ([args.policy] if args.policy else []):
        jobs = [(policy, args.seed + i, args.case, args.candidates, args.stance, args.sample) for i in range(args.episodes)]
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
