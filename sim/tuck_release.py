"""Interrupt a recorded tuck at specified heights and measure the hands-off outcome."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import terra_control as tc
from .astra_operator import Operator
from .terra_practice import SensorPolicy


def lift_at(report, records, height_mm, model):
    op = Operator(report["offset_mm"], model=model, material=report["material"])
    sim = op.sim
    for row in records:
        if json.loads(json.dumps(SensorPolicy.read(sim))) != row["observation"]:
            raise ValueError("Encoder mismatch before the requested lift")
        start = sim.data.ctrl[op.arms].copy()
        target = np.asarray(row["target_rad"])
        for tick in range(1, tc.RAMP_TICKS + tc.HOLD_TICKS + 1):
            sim.data.ctrl[op.arms] = start + min(tick / tc.RAMP_TICKS, 1.) * (target - start)
            op.meter.advance()
            height = float(sim.edge_mm()[1])
            if height <= height_mm:
                # The privileged height triggers only this diagnostic intervention.
                # Lift vertically at the current forward reach, then back away.
                reach = (sim.data.site_xpos[sim.palms[1]] - op.base)[0]
                op.go(reach, .24, roll=.48, pitch=.17, slots=6)
                op.go(.35, .27, roll=.48, pitch=-.2, slots=4)
                for _ in range(500):
                    op.meter.advance()
                last = op.meter.last_loaded_edge_mm
                return dict(lift_threshold_mm=height_mm, at_lift_command_mm=height,
                            at_last_hand_load_mm=last[1] if last is not None else None,
                            final_height_mm=float(sim.edge_mm()[1]),
                            seated_hands_off=op.meter.clear_seated_ticks >= 100)
    return dict(lift_threshold_mm=height_mm, reached=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--heights", type=float, nargs="+", default=[70, 45, 25, 12])
    args = parser.parse_args()
    if not all(np.isfinite(h) and h > 0 for h in args.heights):
        parser.error("Lift heights must be finite and positive")
    report = json.loads((args.run / "result.json").read_text())
    records = [json.loads(line) for line in (args.run / "steps.jsonl").read_text().splitlines()]
    model = tc.build(tc.model_directory(None), encoders=True, material=report["material"])
    for height in args.heights:
        print(json.dumps(lift_at(report, records, height, model)), flush=True)


if __name__ == "__main__":
    main()
