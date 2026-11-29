"""Drive one harness episode by hand (or by an agent typing into a terminal), with the MuJoCo viewer open.

Each line typed is one tool call: `<tool> [json args]`, e.g.
    perceive_slab
    look {"view": "head"}
    run_primitive {"name": "push", "args": {"x": 0.2, "y": -0.72, "heading_deg": 90, "length": 0.07, "height": 0.03}}
    finish {"success": true, "summary": "seated"}
Results print as JSON; look() images are saved under the episode folder and their path printed.

    python -m harness.live --across-cm -8 --yaw-deg 4 [--no-viewer] [--noise off]
"""
from __future__ import annotations

import argparse
import shlex
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from harness.perception import NoiseModel, PrivilegedPerception  # noqa: E402
from harness.primitives import SimPrimitives  # noqa: E402
from harness.tools import Harness  # noqa: E402
from sim.tnijdam_primitives import TnijdamPrimitives  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--along-cm", type=float, default=0.0)
    ap.add_argument("--across-cm", type=float, default=-8.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--noise", choices=["default", "off"], default="default")
    ap.add_argument("--max-primitives", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--backend", choices=["sim", "robot", "press-sim"], default="sim",
                    help="robot: GM461 + press.py on the G1; press-sim: GM461 + press.py's own simulation (dry run)")
    ap.add_argument("--robot", default="enp195s0f0", help="robot: network interface")
    ap.add_argument("--press-args", default="", help="extra press.py options (sim too), e.g. \"--lean-deg 24\" or stance and height")
    ap.add_argument("--sides", default="left", help="robot: hands in use, e.g. left or left,right")
    ap.add_argument("--slab-thickness", type=float, default=None, help="robot: slab thickness, m (half slab 0.058)")
    a = ap.parse_args()
    out = REPO / "runs/harness" / f"{datetime.now():%Y%m%d-%H%M%S}_{'live' if a.backend == 'sim' else a.backend}"
    if a.backend == "sim":
        sim = TnijdamPrimitives(a.along_cm, a.across_cm, a.yaw_deg, viewer=not a.no_viewer, seed=a.seed,
                                extra_args=shlex.split(a.press_args))
        h = Harness(PrivilegedPerception(sim, NoiseModel.off() if a.noise == "off" else NoiseModel(), seed=a.seed),
                    SimPrimitives(sim), out, max_primitives=a.max_primitives)
        start = sim.pose()
    else:
        from harness.robot import GM461Perception, RobotPrimitives
        sim = None
        perception = GM461Perception(thickness=a.slab_thickness, record=out.with_suffix(".rrd"))
        h = Harness(perception, RobotPrimitives(a.robot if a.backend == "robot" else None, a.press_args,
                                                tuple(a.sides.split(","))), out, max_primitives=a.max_primitives)
        start = perception.perceive_slab()
    print(f"episode folder: {out}\nready. budget {a.max_primitives} primitives.", flush=True)
    shots = 0
    while not h.done:
        try:
            line = input("harness> ").strip()
        except EOFError:
            break
        if not line:
            continue
        tool, _, rest = line.partition(" ")
        try:
            args = json.loads(rest) if rest.strip() else {}
            result, png, _ = h.call(tool, args)
        except Exception as exc:                                  # keep the session alive on a typo
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
            continue
        if png:
            shots += 1
            path = out / f"look_{shots:02d}.png"
            out.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png)
            result = {**result, "image": str(path)}
        print(json.dumps(result, default=str), flush=True)
    if not h.done:
        h.call("finish", {"success": False, "summary": "session ended without finishing"})
    truth = sim.pose() if sim else h.perception.perceive_slab()
    path = h.save({"start_true_pose": start, "end_true_pose": truth, "seated": h.done["final_fill"]["seated"],
                   "claimed_success": h.done["claimed_success"], "primitives_used": h.used, "agent_info": {"agent": "live"},
                   "perception": h.perception.source, "backend": a.backend})
    print(json.dumps({"start": start, "end": truth, "seated": h.done["final_fill"]["seated"]}, default=str), flush=True)
    print(f"episode log: {path}", flush=True)
    if sim:
        sim.snapshot(out / "final_overview.png")
        if sim.robot.viewer is not None:
            input("viewer open: Enter to close ")
        sim.close()


if __name__ == "__main__":
    main()
