"""The tool surface the planner sees, plus safety, budget and logging. Backend-agnostic.

Tools: perceive_slab, measure_fill, look, list_primitives, run_primitive, finish.
The model never commands joints; run_primitive validates and clamps against the registry.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .perception import Perception, image_block
from .primitives import REGISTRY

TOOLS = [
    {"name": "perceive_slab",
     "description": "Estimate the slab's pose relative to the target cavity: along_cm (+ = robot's right), across_cm "
                    "(- = towards the robot), yaw_deg, top_above_rim_cm, confidence. Noisy (see sigma); may report "
                    "visible=false, then call again or look().",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "measure_fill",
     "description": "Fill quality from depth: inside_frac (share of the cavity covered), max_proud_cm and "
                    "edge_proud_cm per side (near/far/left/right; how far the slab sticks out above the rim top), "
                    "and seated (true when the job is done).",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "look",
     "description": "Camera image. view='head' is roughly the robot's own view of the tray, 'overview' a wide view.",
     "input_schema": {"type": "object", "properties": {"view": {"type": "string", "enum": ["head", "overview"]}},
                      "additionalProperties": False}},
    {"name": "list_primitives",
     "description": "The motions the robot can execute, with parameters, bounds and when each helps.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "run_primitive",
     "description": "Execute one primitive on the robot. Returns what the body felt (contact, force, distance "
                    "covered, why it stopped), not the slab pose: perceive afterwards to see the effect. Each call "
                    "uses one step of the budget.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "enum": list(REGISTRY)},
         "args": {"type": "object", "description": "parameters, see list_primitives"},
         "intent": {"type": "string", "description": "one sentence: what you expect this to change"}},
         "required": ["name", "args", "intent"], "additionalProperties": False}},
    {"name": "finish",
     "description": "End the episode: success=true only if measure_fill reports seated.",
     "input_schema": {"type": "object", "properties": {"success": {"type": "boolean"}, "summary": {"type": "string"}},
                      "required": ["success", "summary"], "additionalProperties": False}},
]


class Harness:
    def __init__(self, perception: Perception, primitives, out_dir: Path, max_primitives: int = 8,
                 max_consecutive_failures: int = 3):
        self.perception, self.primitives = perception, primitives
        self.out_dir = Path(out_dir)
        (self.out_dir / "images").mkdir(parents=True, exist_ok=True)
        self.max_primitives, self.max_failures = max_primitives, max_consecutive_failures
        self.used = self.failures = 0
        self.done: dict | None = None
        self.events: list[dict] = []
        self.t0 = time.time()

    # returns (json-able result, optional image bytes, is_error)
    def call(self, name: str, args: dict) -> tuple[dict, bytes | None, bool]:
        img, err = None, False
        try:
            if self.done:
                res, err = {"error": "episode already finished"}, True
            elif name == "perceive_slab":
                res = self.perception.perceive_slab()
            elif name == "measure_fill":
                res = self.perception.measure_fill()
            elif name == "look":
                res, img = self.perception.look(args.get("view", "head"))
            elif name == "list_primitives":
                res = {"primitives": [{"name": p.name, "description": p.description, "parameters": p.schema(),
                                       "sim_stats": p.stats} for p in REGISTRY.values()],
                       "budget_left": self.max_primitives - self.used}
            elif name == "run_primitive":
                res, err = self._run_primitive(args)
            elif name == "finish":
                fill = self.perception.measure_fill()
                self.done = {"claimed_success": bool(args.get("success")), "summary": args.get("summary", ""),
                             "final_fill": fill}
                res = {"ok": True, "final_fill": fill}
            else:
                res, err = {"error": f"unknown tool {name}"}, True
        except Exception as exc:  # a tool failure is reported to the model, never crashes the episode
            res, err = {"error": f"{type(exc).__name__}: {exc}"}, True
        ev = {"t": round(time.time() - self.t0, 2), "tool": name, "args": args, "result": res, "is_error": err}
        if img:
            p = self.out_dir / "images" / f"{len(self.events):03d}_{name}.png"
            p.write_bytes(img)
            ev["image"] = str(p)
        self.events.append(ev)
        return res, img, err

    def _run_primitive(self, a: dict) -> tuple[dict, bool]:
        name, args = a.get("name"), dict(a.get("args") or {})
        prim = REGISTRY.get(name)
        if prim is None:
            return {"error": f"unknown primitive {name}; use list_primitives"}, True
        if self.used >= self.max_primitives:
            return {"error": "primitive budget used up: measure_fill and finish"}, True
        msg = prim.validate(args)
        if msg:
            return {"error": f"rejected before execution: {msg}"}, True
        self.used += 1
        r = self.primitives.run(name, args)
        failed = bool(r.get("aborted"))
        self.failures = self.failures + 1 if failed else 0
        r["budget_left"] = self.max_primitives - self.used
        if self.failures >= self.max_failures:
            r["warning"] = f"{self.failures} failed primitives in a row: change approach or finish"
        return r, False

    def tool_result_content(self, res: dict, img: bytes | None) -> list[dict]:
        content = [{"type": "text", "text": json.dumps(res)}]
        if img:
            content.append(image_block(img))
        return content

    def save(self, meta: dict) -> Path:
        out = {**meta, "primitives_used": self.used, "done": self.done, "events": self.events,
               "duration_s": round(time.time() - self.t0, 1)}
        p = self.out_dir / "episode.json"
        p.write_text(json.dumps(out, indent=1, default=str))
        return p
