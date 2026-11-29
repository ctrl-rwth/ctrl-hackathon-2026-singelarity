"""Grid search for a pull (heading 270 = towards the robot) that actually moves the slab back.

    .venv/bin/python -m sim.pull_grid --across-cm 8 --ys -0.60 -0.56 -0.52 -0.48 --heights -0.04 -0.02 0.0 --modes right both
Each trial: fresh scene, one stroke, reports slab Δacross and Derck's benchmark metric.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

from sim.tnijdam_primitives import TnijdamPrimitives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--across-cm", type=float, default=8.0)
    ap.add_argument("--along-cm", type=float, default=0.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--xs", type=float, nargs="+", default=[0.2])
    ap.add_argument("--ys", type=float, nargs="+", default=[-0.60, -0.56, -0.52, -0.48])
    ap.add_argument("--heights", type=float, nargs="+", default=[-0.04, -0.02, 0.0])
    ap.add_argument("--modes", nargs="+", default=["right"])
    ap.add_argument("--length", type=float, default=0.12)
    ap.add_argument("--heading", type=float, default=270.0)
    ap.add_argument("--lean", type=float, default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/pull_grid.jsonl"))
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as fh:
        for x, y, h, mode in itertools.product(a.xs, a.ys, a.heights, a.modes):
            t0 = time.time()
            sb = TnijdamPrimitives(a.along_cm, a.across_cm, a.yaw_deg, extra_args=(["--lean-deg", str(a.lean)] if a.lean is not None else []))
            p0, b0 = sb.pose(), sb.bench_metrics()
            r = sb.push(x, y, heading_deg=a.heading, length=a.length, height=h, bimanual=(mode == "both"))
            p1, b1 = sb.pose(), sb.bench_metrics()
            row = {"lean": a.lean, "start": [a.along_cm, a.across_cm, a.yaw_deg], "x": x, "y": y, "h": h, "mode": mode, "heading": a.heading,
                   "length": a.length, "d_across": round(p1["across_cm"] - p0["across_cm"], 2),
                   "d_yaw": round(p1["yaw_deg"] - p0["yaw_deg"], 2), "edge0": b0["max_edge_cm"], "edge1": b1["max_edge_cm"],
                   "passed": b1["passed"], "covered": r.get("covered_cm"), "peak": r.get("peak_push_n"),
                   "stopped": r.get("stopped"), "aborted": (r.get("aborted") or "")[:60], "s": round(time.time() - t0, 1)}
            print(json.dumps(row), flush=True)
            fh.write(json.dumps(row) + "\n")
            sb.close()


if __name__ == "__main__":
    main()
