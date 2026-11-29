"""Primitive registry: what the planner may ask the body to do, with bounds and known effects.

Each primitive has a JSON schema (shown to the model), hard bounds enforced here (not by the
model), a plain-language description of when it helps, and an executor per backend. Primitives
extracted from the human recordings get added here with the same shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Primitive:
    name: str
    description: str
    params: dict  # JSON schema "properties"
    required: list[str]
    check: Callable[[dict], str | None] = lambda a: None  # returns an error message or None
    stats: dict = field(default_factory=dict)  # sim-measured success info, filled by the benchmark

    def schema(self) -> dict:
        return {"type": "object", "properties": self.params, "required": self.required, "additionalProperties": False}

    def validate(self, args: dict) -> str | None:
        for k, spec in self.params.items():
            if k not in args:
                if k in self.required:
                    return f"missing parameter {k}"
                continue
            v = args[k]
            if spec.get("type") == "number":
                if not isinstance(v, (int, float)):
                    return f"{k} must be a number"
                lo, hi = spec.get("minimum"), spec.get("maximum")
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    return f"{k}={v} outside [{lo}, {hi}]"
            if spec.get("type") == "boolean" and not isinstance(v, bool):
                return f"{k} must be true/false"
        return self.check(args)


def _push_check(a: dict) -> str | None:
    if abs(a["x"]) < 0.10:
        return "x must satisfy |x| >= 0.10 m: the area right in front of the pelvis is out of reach"
    return None


REGISTRY: dict[str, Primitive] = {
    "push": Primitive(
        name="push",
        description=(
            "One wrist sweep. The hand comes down at (x, y) at `height` above the rim, then moves `length` m "
            "along `heading_deg`. Beside the slab (height above the slab top) it shoves the slab's edge; "
            "low or on top of it, it drags the slab by friction. Stops early on high force. "
            "Frame (tray block): x along the tray, +x = robot's RIGHT (same sign as the slab's along_cm); y across, "
            "the target tray's near (robot-side) outer rail is at y=-0.64 and y grows away from the robot; "
            "heading 90 = straight away from the robot, 0 = towards the robot's right, 180 = towards its left. "
            "x>0 uses the right hand, x<0 the left. Reachable: 0.10 <= |x| <= 0.35, -0.75 <= y <= -0.45."),
        params={
            "x": {"type": "number", "minimum": -0.35, "maximum": 0.35, "description": "start along the tray, m; |x| >= 0.10"},
            "y": {"type": "number", "minimum": -0.75, "maximum": -0.45, "description": "start across, m (near outer rail -0.64)"},
            "heading_deg": {"type": "number", "minimum": 0, "maximum": 360, "description": "direction of travel; 270 = towards the robot (only as a drag: hand on top of the slab, low height)"},
            "length": {"type": "number", "minimum": 0.02, "maximum": 0.20, "description": "travel, m"},
            "height": {"type": "number", "minimum": -0.02, "maximum": 0.06, "description": "wrist underside above rim top, m"},
        },
        required=["x", "y", "heading_deg", "length"],
        check=_push_check,
    ),
    "pull": Primitive(
        name="pull",
        description=(
            "Edge grasp and pull, for a slab that sits TOO FAR from the robot (a push can only move it away, and "
            "a drag from on top stalls once the near edge has dropped into the cavity). The hand comes down in "
            "front of the slab's near edge at `height` above the rim, moves in until it meets the edge, grips it "
            "(edge in the palm, thumb under, fingers on top), pulls `distance` towards the robot while lifting "
            "`lift`, lets go and goes back. x as for push (|x| 0.10-0.35; x<0 = left hand). The near edge must "
            "be within ~15 cm of the near inner face (reach). On the robot pass the camera's near edge at that "
            "x (edge_inward_cm, edge_top_cm from perceive_slab.near_edge; its keys are +-along with + = LEFT)."),
        params={
            "x": {"type": "number", "minimum": -0.35, "maximum": 0.35, "description": "along the tray, m; x<0 left hand"},
            "distance": {"type": "number", "minimum": 0.02, "maximum": 0.12, "description": "pull towards the robot, m"},
            "height": {"type": "number", "minimum": -0.04, "maximum": 0.06, "description": "hand height above the rim at the edge, m"},
            "lift": {"type": "number", "minimum": 0.0, "maximum": 0.06, "description": "lift while pulling, m"},
            "edge_inward_cm": {"type": "number", "minimum": 0, "maximum": 20, "description": "robot: measured near edge, cm in from the near inner face"},
            "edge_top_cm": {"type": "number", "minimum": -10, "maximum": 15, "description": "robot: measured top of the slab at that edge, cm above the rim"},
            "lean_deg": {"type": "number", "minimum": 10, "maximum": 24, "description": "robot: forward lean for reach; if grip.py finds no clear way, try 21, 18, 15, 12"},
        },
        required=["x", "distance"],
        check=_push_check,
    ),
    "steer": Primitive(
        name="steer",
        description=("Robot only: operator-steered press. The fist hovers over (x, inward_cm); the operator nudges it in "
                     "the terminal (in/out, along, down/up); moving down into the slab presses at the arm's normal "
                     "stiffness up to force_n. Use to press where the fixed press points do not reach or are too weak."),
        params={"x": {"type": "number", "minimum": -0.35, "maximum": 0.35, "description": "along the tray, m; x<0 left hand"},
                "inward_cm": {"type": "number", "minimum": 2, "maximum": 20, "description": "start this far in from the near inner face, cm"},
                "force_n": {"type": "number", "minimum": 5, "maximum": 60, "description": "a downward move stops at this force, N"},
                "lean_deg": {"type": "number", "minimum": 10, "maximum": 24, "description": "forward lean"}},
        required=["x"],
        check=_push_check,
    ),
    "press": Primitive(
        name="press",
        description=(
            "Finishing press pass along the near edge: both wrists press down at four points (±0.12, ±0.30 m "
            "along) about 6 cm inside the near rail, each stopping at `force` N or at seated height. Use when the "
            "slab is roughly aligned (|along|, |across| < ~2 cm, |yaw| < ~3 deg) but its near edge is proud."),
        params={"force": {"type": "number", "minimum": 5, "maximum": 30, "description": "stop force per press, N"},
                "inward_cm": {"type": "number", "minimum": 3, "maximum": 25,
                              "description": "robot: press points this far in from the near inner face, cm (default 6)"},
                "overpress_cm": {"type": "number", "minimum": 0, "maximum": 10,
                                 "description": "robot: the wrist aims this far below the rim, cm (deeper press)"},
                "push_n": {"type": "number", "minimum": 0, "maximum": 30,
                           "description": "robot only: downward force added through the arm's torques once the slab "
                                          "is met (press.py --press-push), N; the arm alone gives 8-18 N"}},
        required=[],
    ),
}


class SimPrimitives:
    """Executes registry primitives on the simulator (sim.tnijdam_primitives.TnijdamPrimitives)."""

    backend = "sim"

    def __init__(self, sim):
        self.sim = sim

    def run(self, name: str, args: dict) -> dict:
        if name == "push":
            r = self.sim.push(args["x"], args["y"], args["heading_deg"], args["length"], args.get("height", 0.03))
        elif name == "pull":
            r = self.sim.pull(args["x"], args["distance"], args.get("height", 0.0), args.get("lift", 0.03))
        elif name == "press":
            r = self.sim.press(args.get("force", 20.0))
        else:
            raise KeyError(name)
        # report only what a robot would also know: its own motion and forces, not the slab's true pose
        keep = ("side", "covered_cm", "stopped", "peak_push_n", "aborted", "gripped", "moved_in_cm", "pulled_cm")
        out = {k: r[k] for k in keep if k in r}
        if name == "press" and "points" in r:
            out["points"] = r["points"]
        return out
