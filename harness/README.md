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

## Adding a primitive

Add a `Primitive` to `REGISTRY` (JSON-schema params with min/max, a description that says when it helps) and a
branch in `SimPrimitives.run`. Validation and the budget come for free.

## Adding real perception

Implement `perceive_slab()`, `measure_fill()`, `look(view)` returning the same keys (see PrivilegedPerception)
and pass it to `Harness`. Run it over the recorded GM461 sequences to get state traces for the human demos.
