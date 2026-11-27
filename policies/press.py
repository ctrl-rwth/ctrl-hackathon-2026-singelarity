"""One decision of the G1 press policy. Uses only the Python standard library."""

import argparse
import json
import math
from pathlib import Path

MODEL = Path(__file__).with_name("press.json")
JOINTS = tuple("right_" + part for part in (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw",
))
# Right arm IK endpoints in radians for the measured level-tray fixture.
READY = (-.359403, -.415929, .175407, .030348, -1.202830, -.251147, -.102373)
DEEP = (-.772490, -.203887, .216463, 1.351491, -1.556893, -.305745, -.988770)
MAX_LEVEL = 18
STEP = .025
PERIOD = .12
ERROR_LIMIT = 25


def joint_targets(level):
    return [a + STEP * level * (b - a) for a, b in zip(READY, DEEP)]


def next_level(table, level, depth_mm, goal_mm):
    if type(level) is not int or not 0 <= level <= MAX_LEVEL:
        raise ValueError("level must be an integer from 0 to 18")
    if not math.isfinite(depth_mm) or not 0 <= depth_mm <= 40:
        raise ValueError("depth_mm must be in [0, 40]")
    if not 8 <= goal_mm <= 18:
        raise ValueError("goal_mm must be in [8, 18]")
    error = min(ERROR_LIMIT, max(-ERROR_LIMIT, round(goal_mm - depth_mm)))
    return level + table[level][error + ERROR_LIMIT]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--depth-mm", type=float, required=True)
    parser.add_argument("--goal-mm", type=float, required=True)
    args = parser.parse_args()
    level = next_level(json.loads(MODEL.read_text()), args.level, args.depth_mm, args.goal_mm)
    print(json.dumps({"level": level, "duration_s": PERIOD, "joint_targets_rad": dict(zip(JOINTS, joint_targets(level)))}))
