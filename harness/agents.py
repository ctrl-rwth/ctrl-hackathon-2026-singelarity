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
                args = {"x": x, "y": -0.72, "heading_deg": 90, "length": step, "height": 0.03}
                why = f"across {s['across_cm']} cm: push slab away"
            elif abs(s["along_cm"]) > self.tol_cm:     # sideways offset: drag along the tray
                right = s["along_cm"] > 0                # slab sits to the robot's right: move it left
                args = {"x": 0.2 if right else -0.2, "y": -0.55, "heading_deg": 180 if right else 0,
                        "length": min(0.15, abs(s["along_cm"]) / 100 + 0.02), "height": 0.03}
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


class ClaudeCodeAgent:
    """Planner = Claude Code CLI on a subscription login (no API key), like posttrainbench's claude_non_api.

    The harness tools are served by harness/mcp_server.py (one server process per episode, holding the sim).
    Auth: the local `claude` login, or a long-lived token from `claude setup-token` saved to
    harness/.claude_oauth_token (gitignored locally) or exported as CLAUDE_CODE_OAUTH_TOKEN.
    ANTHROPIC_API_KEY is removed from the environment so the subscription is used.
    """

    TOOL_NAMES = ["perceive_slab", "measure_fill", "look", "list_primitives", "run_primitive", "finish"]

    def __init__(self, model: str = "opus", effort: str = "medium", timeout_s: int = 1800):
        self.model, self.effort, self.timeout_s = model, effort, timeout_s

    def run_episode(self, episode_cfg: dict, task: str) -> dict:
        import os
        import subprocess
        import sys
        from pathlib import Path

        repo = Path(__file__).resolve().parent.parent
        out_dir = Path(episode_cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        mcp_cfg = out_dir / "mcp.json"
        mcp_cfg.write_text(json.dumps({"mcpServers": {"g1": {
            "command": sys.executable, "args": ["-m", "harness.mcp_server"], "cwd": str(repo),
            "env": {"HARNESS_EPISODE": json.dumps(episode_cfg), "PYTHONPATH": str(repo)}}}}))
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
        tok = repo / "harness/.claude_oauth_token"
        if tok.exists():
            env["CLAUDE_CODE_OAUTH_TOKEN"] = tok.read_text().strip()
        cmd = ["claude", "-p", task, "--model", self.model, "--effort", self.effort,
               "--system-prompt", SYSTEM_PROMPT, "--mcp-config", str(mcp_cfg), "--strict-mcp-config",
               "--tools", "",  # no built-in tools (no shell, files, web): only the robot
               "--allowedTools", *[f"mcp__g1__{t}" for t in self.TOOL_NAMES],
               "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
        transcript, result = [], {}
        with open(out_dir / "claude_stream.jsonl", "w") as raw:
            proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for line in proc.stdout:
                raw.write(line)
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "assistant":
                    for b in ev.get("message", {}).get("content", []):
                        if b.get("type") == "text" and b["text"].strip():
                            transcript.append(b["text"].strip())
                            print(f"  claude: {b['text'].strip()}", flush=True)
                        elif b.get("type") == "tool_use":
                            print(f"  -> {b['name'].removeprefix('mcp__g1__')}({json.dumps(b.get('input'))[:140]})", flush=True)
                elif ev.get("type") == "result":
                    result = {k: ev.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms",
                                                     "total_cost_usd", "usage")}
            proc.wait(timeout=self.timeout_s)
            err = proc.stderr.read()
        if proc.returncode:
            print(f"claude exited {proc.returncode}: {err[-2000:]}", file=sys.stderr)
        return {"agent": "claude_code", "model": self.model, "effort": self.effort, "returncode": proc.returncode,
                "result": result, "transcript": transcript, "stderr_tail": err[-2000:]}
