"""Lean benchmark runner for the harness on the deterministic 5-primitive suite or S01-S21 rig settings.

    .venv-mj4/bin/python -m harness.bench --agent heuristic --per-category 3 --noise off
    .venv-mj4/bin/python -m harness.bench --agent claude-code --primitives P1,P3,P4 --per-category 2
    .venv-mj4/bin/python -m harness.bench --agent heuristic --suite rig --settings S01,S02,S03 --box-state box.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from benchmarks.suite import (  # noqa: E402
    DEFAULT_PRIMITIVE_SEED,
    select_cases,
    select_primitive_cases,
)
from harness.agents import ClaudeAgent, ClaudeCodeAgent, HeuristicAgent  # noqa: E402
from harness.perception import NoiseModel  # noqa: E402
from harness.run import run_cli_episode, run_episode  # noqa: E402


def _make_agent(kind: str, model: str | None, effort: str):
    if kind == "claude-code":
        return ClaudeCodeAgent(model or "opus", effort)
    if kind == "claude":
        return ClaudeAgent(model or "claude-opus-5-5", effort)
    return HeuristicAgent()


def run_benchmark(args) -> dict:
    if args.suite == "primitives":
        spec = None if args.primitives == "all" else args.primitives
        cases = select_primitive_cases(per_category=args.per_category, seed=args.bench_seed, primitives_spec=spec)
    else:
        cases = select_cases(args.tiers, args.settings)

    out_root = Path(args.out_dir) if args.out_dir else (REPO / "runs/harness_bench" / f"{datetime.now():%Y%m%d-%H%M%S}_{args.agent}")
    out_root.mkdir(parents=True, exist_ok=True)
    noise_obj = NoiseModel.off() if args.noise == "off" else NoiseModel()

    records = []
    by_cat: dict[str, list[dict]] = defaultdict(list)

    for idx, (group, s) in enumerate(cases, start=1):
        cat = group.group_id
        print(f"[{idx}/{len(cases)}] {cat} {s.setting_id} (along={s.along_cm}, across={s.across_cm}, yaw={s.yaw_deg})", flush=True)
        agent = _make_agent(args.agent, args.model, args.effort)
        try:
            if args.agent == "claude-code":
                ep = run_cli_episode(
                    agent, s.along_cm, s.across_cm, s.yaw_deg, args.noise,
                    args.max_primitives, args.seed, out_root=out_root, box_state=args.box_state,
                )
            else:
                ep = run_episode(
                    agent, s.along_cm, s.across_cm, s.yaw_deg, noise_obj,
                    args.max_primitives, args.seed, out_root=out_root, box_state=args.box_state,
                )
            rec = {
                "category": cat,
                "setting_id": s.setting_id,
                "start": {"along_cm": s.along_cm, "across_cm": s.across_cm, "yaw_deg": s.yaw_deg},
                "seated": bool(ep.get("seated")),
                "primitives_used": int(ep.get("primitives_used") or 0),
                "end_pose": ep.get("end_true_pose"),
                "error": None,
            }
        except Exception as exc:
            rec = {
                "category": cat,
                "setting_id": s.setting_id,
                "start": {"along_cm": s.along_cm, "across_cm": s.across_cm, "yaw_deg": s.yaw_deg},
                "seated": False,
                "primitives_used": 0,
                "end_pose": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"  ERROR: {rec['error']}", flush=True)
        records.append(rec)
        by_cat[cat].append(rec)

    print("\n| Category | Seated | Mean Primitives | Errors |")
    print("| --- | :---: | :---: | :---: |")
    total_ok = total_n = total_err = 0
    for cat, rows in by_cat.items():
        ok = sum(r["seated"] for r in rows)
        err = sum(r["error"] is not None for r in rows)
        prims = sum(r["primitives_used"] for r in rows) / max(1, len(rows))
        total_ok += ok
        total_n += len(rows)
        total_err += err
        print(f"| {cat} | {ok}/{len(rows)} ({100 * ok / len(rows):.0f}%) | {prims:.1f} | {err} |")
    mean_p = sum(r["primitives_used"] for r in records) / max(1, total_n)
    print(f"| **OVERALL** | **{total_ok}/{total_n} ({100 * total_ok / max(1, total_n):.0f}%)** | **{mean_p:.1f}** | **{total_err}** |")

    summary = {
        "agent": args.agent,
        "suite": args.suite,
        "noise": args.noise,
        "box_state": str(args.box_state) if args.box_state else "ground_truth",
        "seated": total_ok,
        "total": total_n,
        "errors": total_err,
        "records": records,
    }
    out_json = Path(args.out_json) if args.out_json else (out_root / "benchmark_summary.json")
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary: {out_json}")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["heuristic", "claude", "claude-code"], default="heuristic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--suite", choices=["primitives", "rig"], default="primitives")
    ap.add_argument("--primitives", default="all", help="Comma-separated P1..P5 or 'all'")
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--bench-seed", type=int, default=DEFAULT_PRIMITIVE_SEED)
    ap.add_argument("--tiers", default="all", help="For --suite rig")
    ap.add_argument("--settings", default=None, help="For --suite rig, e.g. S01,S02")
    ap.add_argument("--noise", choices=["default", "off"], default="off")
    ap.add_argument("--max-primitives", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--box-state", type=Path, default=None, help="Optional Jakob box snapshot JSON")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    run_benchmark(ap.parse_args())


if __name__ == "__main__":
    main()
