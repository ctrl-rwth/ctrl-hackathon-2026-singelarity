"""Run the harness (planner + motion primitives + privileged slab state) on Derck's 5-primitive suite.

    .venv/bin/python -m benchmarks.harness_bench --per-category 15 --workers 6            # all 75 starts
    .venv/bin/python -m benchmarks.harness_bench --cats P2 --per-category 5 --agent heuristic

Same starts (benchmarks.suite, seed 2026) and the same pass rule as benchmarks/runner.py
(max_edge of the 13 sections' long edges within [-5, 2.5] cm of seated, min > -10 cm, slab within 25 cm).
Physics: elliptic cone, impratio 10, firm tray contacts (as in the runner). Writes runs/harness_bench/<tag>.jsonl
and prints a scoreboard row per category.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def starts(per_category: int, cats: list[str] | None):
    from benchmarks.suite import build_primitive_suite
    out = []
    for g in build_primitive_suite(per_category=per_category):
        code = g.name.split(":")[0]
        if cats and not any(code.startswith(c) for c in cats):
            continue
        for i, s in enumerate(g.settings):
            out.append({"cat": code, "i": i, "along": s.along_cm, "across": s.across_cm, "yaw": s.yaw_deg})
    return out


def run_one(st: dict, agent_name: str, max_primitives: int) -> dict:
    try:
        return _run_one(st, agent_name, max_primitives)
    except Exception as exc:  # noqa: BLE001 - e.g. Abort during the transit before the episode starts
        return {**st, "agent": agent_name, "passed": False, "max_edge_cm": None, "min_edge_cm": None,
                "start_max_edge_cm": None, "end": None, "primitives": 0, "aborts": 1, "steps": [],
                "error": f"{type(exc).__name__}: {exc}"[:200], "secs": 0, "info": {}}


def _run_one(st: dict, agent_name: str, max_primitives: int) -> dict:
    import contextlib
    import io
    from harness.agents import HeuristicAgent
    from harness.perception import NoiseModel, PrivilegedPerception
    from harness.primitives import SimPrimitives
    from harness.tools import Harness
    from sim.tnijdam_primitives import TnijdamPrimitives

    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        sim = TnijdamPrimitives(st["along"], st["across"], st["yaw"])
        start_metrics = sim.bench_metrics()
        out = REPO / "runs/harness_bench/episodes" / f"{st['cat']}_{st['i']:02d}"
        h = Harness(PrivilegedPerception(sim, NoiseModel.off()), SimPrimitives(sim), out, max_primitives=max_primitives)
        agent = HeuristicAgent()
        try:
            info = agent.run(h, "seat the slab")
            err = None
        except Exception as exc:  # noqa: BLE001 - record and move on
            info, err = {}, f"{type(exc).__name__}: {exc}"[:200]
        end = sim.pose()
        m = sim.bench_metrics()
        steps = [(e.get("primitive"), e.get("args"), (e.get("aborted") or e.get("stopped"))) for e in sim.log]
        sim.close()
    return {**st, "agent": agent_name, "passed": m["passed"], "max_edge_cm": m["max_edge_cm"],
            "min_edge_cm": m["min_edge_cm"], "start_max_edge_cm": start_metrics["max_edge_cm"], "end": end,
            "primitives": len(steps), "aborts": sum(1 for s in steps if s[2] and "abort" in str(s[2]).lower()),
            "steps": steps, "error": err, "secs": round(time.time() - t0, 1), "info": info}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=15)
    ap.add_argument("--cats", default="", help="comma list, e.g. P1,P2")
    ap.add_argument("--agent", default="heuristic")
    ap.add_argument("--max-primitives", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    cats = [c.strip() for c in a.cats.split(",") if c.strip()] or None
    todo = starts(a.per_category, cats)
    tag = a.tag or f"{time.strftime('%Y%m%d-%H%M%S')}_{a.agent}"
    path = REPO / "runs/harness_bench" / f"{tag}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex, open(path, "w") as fh:
        futs = {ex.submit(run_one, st, a.agent, a.max_primitives): st for st in todo}
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            print(f"{r['cat']} #{r['i']:02d} start ({r['along']:+.1f},{r['across']:+.1f},{r['yaw']:+.1f}) "
                  f"{'PASS' if r['passed'] else 'fail'} edge {r['start_max_edge_cm']}->{r['max_edge_cm']} "
                  f"prims {r['primitives']} {r['error'] or ''} [{r['secs']}s]", flush=True)
    print(f"\n{'category':22s} pass")
    for c in sorted({r['cat'] for r in rows}):
        rs = [r for r in rows if r["cat"] == c]
        print(f"{c:22s} {sum(r['passed'] for r in rs)}/{len(rs)}")
    print(f"{'overall':22s} {sum(r['passed'] for r in rows)}/{len(rows)}   -> {path}")


if __name__ == "__main__":
    main()
