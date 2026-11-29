# Harness: LLM planner over perception tools + primitives

```
planner (Claude / heuristic)
  │ perceive_slab · measure_fill · look · list_primitives · run_primitive · finish
  ▼
Harness (harness/tools.py): validation against the registry, primitive budget, failure streaks, episode log
  ├─ Perception (harness/perception.py)
  │    PrivilegedPerception: sim truth + noise/dropout sized like the vision pipeline   ← now
  │    VisionPerception:     same three methods from depth / ArUco / FoundationStereo     ← todo (robot + recordings)
  └─ Primitives (harness/primitives.py): REGISTRY (schema, bounds, description, sim stats)
       SimPrimitives: sim/tnijdam_primitives.py (press.py planner/executor)             ← now
       RobotPrimitives: same press.py code with --robot                                ← todo
```

The planner never sees simulator internals or joint angles: only the dicts the perception tools return,
and what the body felt after a primitive (contact, force, distance covered).

## Run

```bash
.venv/bin/python -m harness.run --agent heuristic --across-cm -8 --yaw-deg 4          # no API key needed
ANTHROPIC_API_KEY=... .venv/bin/python -m harness.run --agent claude --across-cm -8 --yaw-deg 4
.venv/bin/python -m harness.run --agent claude --noise off --effort low --max-primitives 6
```

Each episode writes `runs/harness/<time>_<agent>/episode.json` (every tool call, result, timing, true start and
end pose, token usage) plus `images/` for each `look()` and `final_overview.png`.

## Planner on a Claude subscription (no API key)

`--agent claude-code` runs Claude Code headless (`claude -p`) as the planner, the way posttrainbench's
`claude_non_api` agent does. The harness tools are served to it over MCP by `harness/mcp_server.py` (one
server process per episode, holding the sim); built-in tools (shell, files, web) are switched off, so it can
only perceive and run primitives.

```bash
.venv/bin/python -m harness.run --agent claude-code --across-cm -8 --yaw-deg 4 --max-primitives 4
```

Auth, in this order:
1. Your local Claude Code login (`claude` already signed in on this machine): nothing to do.
2. Headless machines (cluster, robot PC): run `claude setup-token` once (browser prompt, ~1 year token) and
   save it to `harness/.claude_oauth_token` (gitignored), or export `CLAUDE_CODE_OAUTH_TOKEN`.

`ANTHROPIC_API_KEY` is removed from the agent's environment so the subscription is always used. The raw
stream is kept in `claude_stream.jsonl` next to `episode.json`. First run (across -8 cm, yaw 4 deg, noise on):
seated with 3 primitives, 11 turns, 57 s.

## Adding a primitive

Add a `Primitive` to `REGISTRY` (JSON-schema params with min/max, a description that says when it helps) and a
branch in `SimPrimitives.run`. Validation and the budget come for free.

## Adding real perception

Implement `perceive_slab()`, `measure_fill()`, `look(view)` returning the same keys (see PrivilegedPerception)
and pass it to `Harness`. Run it over the recorded GM461 sequences to get state traces for the human demos.
