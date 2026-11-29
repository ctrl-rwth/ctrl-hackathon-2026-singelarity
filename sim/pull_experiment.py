"""Pull primitive experiment: the human pull from the demos, on the sim G1.

Humans (realsim/strategy/primitives.md, 20 pulls in 18 demos) put their hands flat on top of the slab right at its
near (person-side) edge, press down (slab top drops ~1 cm) and drag it towards themselves ~9 cm per stroke
(two hands 65%, ~39 cm apart). Here: slab shifted `--across-cm` away from the robot, wrist on top at the slab's near
edge + `--inset`, commanded `height` above the rim (below the slab top = down-force through the soft arm gains),
then `length` towards the robot (heading 270).

    .venv/bin/python -m sim.pull_experiment --across-cm 6 --heights 0.08 0.05 0.02 --modes right both
"""
import argparse
import json
import time
from pathlib import Path

from sim.tnijdam_primitives import TnijdamPrimitives

TRAY_CENTRE_Y = -0.33375      # harness / slab_env tray-block frame: target tray centre across
SLAB_HALF_W = 0.5175 / 2


def near_edge_y(across_cm: float) -> float:
    return TRAY_CENTRE_Y + across_cm / 100 - SLAB_HALF_W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--across-cm", type=float, default=6.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--heights", type=float, nargs="+", default=[0.08, 0.05, 0.02])
    ap.add_argument("--modes", nargs="+", default=["right", "both"], choices=["right", "left", "both"])
    ap.add_argument("--x", type=float, default=0.20, help="|x| of the hand(s) along the tray")
    ap.add_argument("--inset", type=float, default=0.02, help="hand this far inside the near edge, m")
    ap.add_argument("--length", type=float, default=0.10)
    ap.add_argument("--strokes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("runs/pull_experiment"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    results = []
    for mode in a.modes:
        for h in a.heights:
            t0 = time.time()
            sb = TnijdamPrimitives(0.0, a.across_cm, a.yaw_deg)
            start = sb.pose()
            strokes = []
            for k in range(a.strokes):
                y = near_edge_y(sb.pose()["across_cm"]) + a.inset
                x = -a.x if mode == "left" else a.x
                r = sb.push(x, y, heading_deg=270, length=a.length, height=h, bimanual=(mode == "both"))
                strokes.append({k2: r.get(k2) for k2 in ("covered_cm", "stopped", "peak_push_n", "aborted")} | {"y": round(y, 3)})
            end = sb.pose()
            tag = f"{mode}_h{int(h * 100):02d}"
            sb.snapshot(a.out / f"{tag}.png")
            res = {"mode": mode, "height": h, "start": start, "end": end,
                   "d_across_cm": round(end["across_cm"] - start["across_cm"], 2),
                   "d_yaw_deg": round(end["yaw_deg"] - start["yaw_deg"], 2), "strokes": strokes,
                   "secs": round(time.time() - t0, 1)}
            results.append(res)
            print(json.dumps(res), flush=True)
            sb.close()
    (a.out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
