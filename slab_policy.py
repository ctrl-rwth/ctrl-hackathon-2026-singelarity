"""What a trained slab policy needs outside the simulator.

slab_env.py trains a policy that turns a slab pose into one sweep of a hand. This module holds
the parts of that contract that do not need MuJoCo or the scene: the mock-up's dimensions, where
the hands reach, how an action becomes a sweep, and one-call decisions from a measured pose. The
environment imports them from here, so simulation and robot cannot drift apart.

Frames. Poses and sweeps are in the tray block's frame: x along the trays, y across them, origin
between the two trays. The robot stands at the outer long side of the target tray facing +y, so
+x is to its RIGHT. The slab pose a camera has to deliver is

    along   slab centre minus cavity centre, in x (metres)
    across  the same in y: positive is away from the robot
    yaw     slab angle about the vertical, anticlockwise seen from above (radians, modulo 180 deg)

    from slab_policy import load_policy, decide
    policy = load_policy("runs/slab_ppo/best.zip")
    sweep = decide(policy, along=0.04, across=-0.06, yaw=0.35, sweeps_left=1.0)
"""

import numpy as np

# The measured mock-up (the same numbers as assets/panels/dimensions.json on derck/generate-mesh).
TRAY = {"outer_length": 1.31, "outer_width": 0.6175, "inner_length": 1.21, "inner_width": 0.5175,
        "cavity_depth": 0.116, "rim_width": 0.05, "tray_centre_offset": 0.33375}
HALF_LENGTH = TRAY["outer_length"] / 2
HALF_BLOCK = TRAY["tray_centre_offset"] + TRAY["outer_width"] / 2       # half the two-tray block, across
SLAB = np.array([TRAY["inner_length"], TRAY["inner_width"]]) / 2         # slab half-length and half-width
DEPTH = TRAY["cavity_depth"]
TARGET = np.array([0.0, -TRAY["tray_centre_offset"]])                    # centre of the cavity to fill
AIM = np.array([0.0, -0.012])            # where to bring the slab's centre: a little towards the robot
MARGIN = 0.12                            # "any" stance: how far beside the slab the hand may come down
SWEEP = 0.25                             # longest sweep, metres
SIDE_HEIGHT, TOP_DEPTH = 0.03, 0.03      # hand underside above the rim for a push; below the slab top for a drag
POSE_SCALE = 0.30                        # metres that map to 1 in the observation

# Where the hands reach from the one front stance, measured with the arm solver and collision
# checker of press.py (middle of the hand as the contact, 12 degree lean, waist twist up to 30
# degrees): two lobes, left and right of the centre line. Sideways from 8 to 42 cm; into the block
# up to 30 cm near the middle, tapering to 10 cm at the far side; close to the centre line only
# beyond 15 cm, because the forearm cannot fold that tightly in front of the body.
FRONT_NEAR, FRONT_FAR, FRONT_STRIP = 0.08, 0.42, 0.10


def wrap(yaw):
    """An angle modulo half a turn: the slab looks the same turned end for end."""
    return (yaw + np.pi / 2) % np.pi - np.pi / 2


def observation(offset, yaw, sweeps_left, history=None):
    """The policy's input from a slab pose: 5 numbers (offset, sin/cos 2*yaw, sweeps_left),
    or 12 numbers when `history=(last_action, delta_offset, delta_yaw)` is provided."""
    base = np.array([offset[0] / POSE_SCALE, offset[1] / POSE_SCALE, np.sin(2 * yaw), np.cos(2 * yaw), sweeps_left],
                    dtype=np.float32)
    if history is None:
        return base
    last_action, delta_offset, delta_yaw = history
    extra = np.concatenate([
        np.asarray(last_action, dtype=np.float32).reshape(4),
        np.asarray(delta_offset, dtype=np.float32).reshape(2) / POSE_SCALE,
        np.array([wrap(float(delta_yaw)) / 0.5], dtype=np.float32),
    ])
    return np.concatenate([base, extra]).astype(np.float32)


def policy_obs_dim(policy):
    """Input dimension expected by an ArrayPolicy or Stable-Baselines3 policy."""
    if hasattr(policy, "layers"):
        return int(policy.layers[0][0].shape[1])
    return int(policy.observation_space.shape[0])


def front_span(x):
    """(nearest, farthest) depth into the block a hand reaches at sideways position x, from the
    one front stance; nearest is above farthest where nothing is reachable."""
    side = abs(x)
    if not FRONT_NEAR - 1e-9 <= side <= FRONT_FAR + 1e-9:
        return 1.0, 0.0
    farthest = 0.30 if side <= 0.22 else 0.30 - 0.20 * (side - 0.22) / (FRONT_FAR - 0.22)
    return (0.15 if side < 0.15 else -FRONT_STRIP), farthest


def reachable(stance, x, y):
    """True if a hand can be at (x, y) in the tray block's frame.

    "front": the robot stands centred at the outer long side of the target tray (see FRONT_NEAR).
    "any": within 40 cm of any outer side of the two-tray block; an estimate, not measured.
    """
    if stance == "front":
        nearest, farthest = front_span(x)
        return nearest - 1e-9 <= y + HALF_BLOCK <= farthest + 1e-9
    inside = min(x + HALF_LENGTH, HALF_LENGTH - x, y + HALF_BLOCK, HALF_BLOCK - y)
    return -0.20 <= inside <= 0.40


def sweep_from_action(action, offset, yaw, stance="front"):
    """Turn a policy action into a sweep in the tray block's frame, given the slab pose.

    Returns (x, y, height above the rim, heading, length, on_top).

    "front": the first two numbers pick a point inside the reach region (the sign of the first
    picks the left or right hand's lobe) and the last two a move in the tray's frame, cut short
    where it would leave the region.
    "any": the first two numbers pick a point in the slab's frame, out to MARGIN beyond its edges,
    and the last two a move in the slab's frame; such a sweep may turn out to be out of reach.
    """
    action = np.clip(np.asarray(action, float), -1, 1)
    offset = np.asarray(offset, float)
    move = action[2:] * SWEEP / max(1.0, np.linalg.norm(action[2:]))
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    if stance == "front":
        x = (1 if action[0] >= 0 else -1) * (FRONT_NEAR + abs(action[0]) * (FRONT_FAR - FRONT_NEAR))
        nearest, farthest = front_span(x)
        start = np.array([x, nearest + (action[1] + 1) / 2 * (farthest - nearest) - HALF_BLOCK])
        share = 0.0
        for step in np.linspace(0.04, 1, 25):                    # follow the move while it stays in reach
            if not reachable(stance, *(start + step * move)):
                break
            share = step
        move = share * move
    else:
        start = TARGET + offset + rotation @ (action[:2] * (SLAB + MARGIN))
        move = rotation @ move
    on_top = bool(np.all(np.abs(rotation.T @ (start - TARGET - offset)) <= SLAB))
    height = DEPTH - TOP_DEPTH if on_top else SIDE_HEIGHT
    return float(start[0]), float(start[1]), height, float(np.arctan2(move[1], move[0])), float(np.linalg.norm(move)), on_top


def ready_to_press(offset, yaw):
    """True when sweeping should stop and pressing begin: the slab is lined up along the tray,
    square within 3 degrees, and between 4 cm towards the robot and half a centimetre beyond."""
    return bool(abs(offset[0]) <= 0.02 and abs(wrap(yaw)) <= np.radians(3) and -0.04 <= offset[1] <= 0.005)


class ArrayPolicy:
    """A policy stored as plain arrays and run with numpy alone: the .npz that slab_mjlab.py
    exports from its GPU training (layers, w0, b0, w1, ...; ELU between layers).

    It answers predict() like a Stable-Baselines3 model. Asked for a sampled action it adds
    Gaussian noise to the network's output: with the spread stored in the file under `std` if
    there is one, otherwise with `noise`, a stand-in for the spread the training used.
    """

    def __init__(self, path, noise=0.3):
        data = np.load(path)
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(int(data["layers"]))]
        self.std = np.asarray(data["std"], float) if "std" in data.files else np.full(len(self.layers[-1][1]), noise)
        self.rng = np.random.default_rng()

    def predict(self, observation, deterministic=True):
        h = np.asarray(observation, dtype=np.float32)
        for i, (weight, bias) in enumerate(self.layers):
            h = h @ weight.T + bias
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        if not deterministic:
            h = h + self.rng.normal(0, self.std, h.shape)
        return h, None


def load_policy(path):
    """A policy from a file: .npz is an ArrayPolicy (numpy only), anything else a Stable-Baselines3 PPO."""
    if str(path).endswith(".npz"):
        return ArrayPolicy(path)
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def decide(policy, along, across, yaw, sweeps_left=1.0, stance="front", sample=False, history=None, max_length=None):
    """One decision from a measured slab pose. Returns a dict: the sweep in the tray block's
    frame, whether it is a drag on top or a push on the side, whether it uses both hands
    (`bimanual` for 5-output policies), whether pressing should start instead (`press`),
    and the raw action vector."""
    offset, yaw = np.array([along, across], float), wrap(yaw)
    use_history = policy_obs_dim(policy) > 5
    hist = history if use_history else None
    if use_history and hist is None:
        hist = (np.zeros(4, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.0)
    action = np.asarray(policy.predict(observation(offset, yaw, sweeps_left, history=hist), deterministic=not sample)[0], float)
    bimanual = bool(len(action) >= 5 and action[4] > 0.0)
    x, y, height, heading, length, on_top = sweep_from_action(action[:4], offset, yaw, stance)
    if bimanual:
        dy = length * np.sin(heading)
        heading = float(np.arctan2(dy, 0.0))
        length = float(abs(dy))
    if max_length is not None:
        length = min(length, float(max_length))
    return {"x": x, "y": y, "height_above_rim": height, "heading": heading, "length": length, "on_top": on_top,
            "bimanual": bimanual, "press": ready_to_press(offset, yaw), "action": action.tolist()}


if __name__ == "__main__":
    # python slab_policy.py pose ALONG_CM ACROSS_CM YAW_DEG [FILE]: write a slab pose the way vision would,
    # for trying the deployment policy by hand.
    import json
    import sys
    import time
    from pathlib import Path

    if len(sys.argv) < 5 or sys.argv[1] != "pose":
        sys.exit("usage: python slab_policy.py pose ALONG_CM ACROSS_CM YAW_DEG [FILE]")
    target = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(__file__).resolve().parent / "deployment/logs/slab_pose.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    pose = {"along_cm": float(sys.argv[2]), "across_cm": float(sys.argv[3]), "yaw_deg": float(sys.argv[4]), "t": time.time()}
    target.write_text(json.dumps(pose))
    print(f"wrote {pose} to {target}")
    print("ready to press" if ready_to_press(np.array([pose["along_cm"], pose["across_cm"]]) / 100, np.radians(pose["yaw_deg"]))
          else "not yet ready to press")
