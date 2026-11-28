"""File-based client available to the coding agent inside its simulation workspace."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parent


def observe():
    """Read the most recent sensor packet. The image paths are relative to this directory."""
    return json.loads((ROOT / "observation.json").read_text())


def move(waypoints, note):
    """Submit 1–4 absolute 14-joint targets, then wait for fresh sensors or a replan."""
    if not 1 <= len(waypoints) <= 4 or not all(
        len(row) == 14 and all(type(x) in (int, float) and math.isfinite(x) for x in row)
        for row in waypoints
    ):
        raise ValueError("Each waypoint must contain 14 finite joint angles in radians")
    return _exchange({"waypoints": waypoints, "note": note})


def finish(note):
    """Release control while holding the final joint setpoint."""
    return _exchange({"waypoints": [], "note": note})


def _exchange(command):
    previous = observe()
    if previous["ended"]:
        raise ValueError("This trial has ended")
    turn = previous["turn"]
    path = ROOT / f"command-{turn}.json"
    # Exactly one complete request can claim a sensor packet, even from concurrent helpers.
    with NamedTemporaryFile(mode="w", dir=ROOT) as pending:
        json.dump(command, pending, allow_nan=False)
        pending.flush()
        os.link(pending.name, path)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        current = observe()
        if current["turn"] > turn:
            return current
        time.sleep(.05)
    raise TimeoutError("Simulator did not acknowledge this command")
