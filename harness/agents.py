"""Planners that drive the Harness: Claude (tool-use loop) and a rule-based baseline.

Both only touch the world through Harness.call, so they run unchanged on sim, robot or recordings.
"""
from __future__ import annotations

import json

from .tools import TOOLS, Harness

SYSTEM_PROMPT = """You control a Unitree G1 humanoid that is insulating a prefab timber wall.
The wall lies flat as an open tray in front of the robot (cavity 121 x 51.75 cm, 11.6 cm deep). An insulation
slab cut to exactly the cavity size lies on top of it, usually a bit shifted, turned or with an edge resting on
a rail. Your job: get the slab seated in the cavity (measure_fill reports seated=true), then call finish.

How to work:
- Start by perceiving (perceive_slab, measure_fill; look when the numbers are unclear or inconsistent).
- Perception is noisy (about 1 cm, 2 deg) and can drop out; do not chase errors smaller than that.
- Read list_primitives once. Run one primitive at a time, say in `intent` what you expect, then perceive
  again and compare. If a primitive did not do what you expected, change its parameters or try another one
  rather than repeating it unchanged.
- Typical order: fix large across/along offsets and yaw with pushes first; when roughly aligned, press the
  proud edge down.
- The primitive budget is limited. Stop with finish(success=false) when you are clearly not making progress.
- Never claim success unless measure_fill says seated=true.
Keep your messages short: one or two sentences of reasoning per step."""


class ClaudeAgent:
    """Manual tool-use loop on the Messages API (we need per-step control, logging and a step budget)."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_turns: int = 40):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.effort, self.max_turns = model, effort, max_turns
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}

    def run(self, h: Harness, task: str) -> dict:
        messages = [{"role": "user", "content": task}]
        transcript = []
        for _ in range(self.max_turns):
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # re-run on a fallback model if a safety classifier declines
                output_config={"effort": self.effort},
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                tools=TOOLS,
                messages=messages,
            )
            for k in self.usage:
                self.usage[k] += getattr(resp.usage, k, 0) or 0
            text = " ".join(b.text for b in resp.content if b.type == "text").strip()
            if text:
                transcript.append(text)
                print(f"  claude: {text}", flush=True)
            if resp.stop_reason == "refusal":
                transcript.append(f"[refusal: {resp.stop_details}]")
                break
            messages.append({"role": "assistant", "content": resp.content})  # append unchanged
            if resp.stop_reason == "pause_turn":
                continue
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:  # end_turn without finishing: nudge once, then stop
                if h.done:
                    break
                messages.append({"role": "user", "content": "Continue, or call finish."})
                continue
            results = []
            for c in calls:
                res, img, err = h.call(c.name, c.input if isinstance(c.input, dict) else json.loads(c.input))
                print(f"  -> {c.name}({json.dumps(c.input)[:120]}) = {json.dumps(res)[:200]}", flush=True)
                results.append({"type": "tool_result", "tool_use_id": c.id,
                                "content": h.tool_result_content(res, img), "is_error": err})
            messages.append({"role": "user", "content": results})
            if h.done:
                break
        return {"agent": "claude", "model": self.model, "effort": self.effort, "usage": self.usage,
                "transcript": transcript}


class HeuristicAgent:
    """Rule-based baseline: same tools, no LLM. Also the fallback when the API is unavailable."""

    def __init__(self, tol_cm: float = 2.0, tol_deg: float = 3.0):
        self.tol_cm, self.tol_deg = tol_cm, tol_deg

    def run(self, h: Harness, task: str) -> dict:
        log = []
        h.call("list_primitives", {})
        for _ in range(h.max_primitives + 4):
            fill, _, _ = h.call("measure_fill", {})
            if fill.get("seated"):
                break
            s, _, _ = h.call("perceive_slab", {})
            if not s.get("visible"):
                continue
            if s["across_cm"] < -self.tol_cm:          # too close to the robot: push it away from the near side
                step = min(0.15, max(0.03, -s["across_cm"] / 100 + 0.02))
                x = 0.2 if s["yaw_deg"] >= 0 else -0.2
                args = {"x": x, "y": -0.72, "heading_deg": 90, "length": step, "height": 0.0}
                why = f"across {s['across_cm']} cm: push slab away"
            elif abs(s["along_cm"]) > self.tol_cm:     # sideways offset: drag along the tray
                right = s["along_cm"] > 0                # slab sits to the robot's right: move it left
                args = {"x": 0.2 if right else -0.2, "y": -0.55, "heading_deg": 180 if right else 0,
                        "length": min(0.15, abs(s["along_cm"]) / 100 + 0.02), "height": 0.0}
                why = f"along {s['along_cm']} cm: drag sideways"
            else:
                args, why = {"force": 20}, "aligned: press the proud edge"
                r, _, _ = h.call("run_primitive", {"name": "press", "args": args, "intent": why})
                log.append((why, r))
                continue
            r, _, _ = h.call("run_primitive", {"name": "push", "args": args, "intent": why})
            log.append((why, r))
            if h.used >= h.max_primitives:
                break
        fill, _, _ = h.call("measure_fill", {})
        h.call("finish", {"success": bool(fill.get("seated")), "summary": f"heuristic: {len(log)} primitives"})
        return {"agent": "heuristic", "steps": [w for w, _ in log]}
