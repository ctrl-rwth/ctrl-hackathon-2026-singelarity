"""Fit the sandwich slab's parameters to the rig measurements (random search, one process per trial).

    python -m sim.slab_lab.fit --trials 64 --workers 16 --out runs/slab_fit.jsonl          # calibration only
    python -m sim.slab_lab.fit --trials 64 --workers 16 --with-grip                        # + flat/claw press-and-drag
    python -m sim.slab_lab.fit --eval '{"young": 2500, "skin_young": 6.6e4}'               # one parameter set

Targets (sandwich.RIG + grip): bottle dent 2.0 cm; overhang droop 3.5 / 7 / 15 cm at 30 / 40 / 50 cm;
flat palm slides (grip -> 0), claw at the edge drags (grip -> 1; replace with the rig's number when measured).
Loss = mean squared relative error over the available targets; an unstable run counts as error 1 per target.
Each trial is independent, so this parallelises over CPU cores as is (Snellius: one node, --workers = cores).
A GPU port would batch the trials as worlds in mujoco_warp (put_model / put_data with nworld = trials).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from sim.slab_lab import sandwich as S

# name: (low, high, log scale)
SPACE = {"young": (1.0e3, 8.0e3, True),            # core, through-thickness (bottle test)
         "skin_young": (2.0e4, 2.0e5, True),       # face sheets (overhang tests); E*t is what matters
         "poisson": (0.0, 0.3, False),
         "skin_thickness": (0.005, 0.005, False)}  # fixed: only skin_young * skin_thickness matters
FIXED = dict(count=[11, 25, 3], dt=0.002, vert_damping=0.0, damping=0.01, radius=0.004, solref=0.01)
GRIP_TARGET = {"flat": 0.0, "claw": 1.0}


def sample(rng):
    p = {}
    for k, (lo, hi, log) in SPACE.items():
        p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log and hi > lo else float(rng.uniform(lo, hi))
    return p


def evaluate(over: dict, with_grip: bool = False) -> dict:
    p = {**S.DEFAULT, **FIXED, **over}
    t0 = time.time()
    errs, out = [], {"params": over}
    with contextlib.redirect_stderr(io.StringIO()):
        b = S.bottle(p)
        out["bottle_cm"] = b
        errs.append(1.0 if b is None else (b - S.RIG["bottle_center_cm"]) / S.RIG["bottle_center_cm"])
        out["droop_cm"] = []
        for o, target in S.RIG["droop_cm"].items():
            dr = S.droop(p, o)
            out["droop_cm"].append(dr)
            errs.append(1.0 if dr is None else (dr - target) / target)
        if with_grip:
            for hand, target in GRIP_TARGET.items():
                r = S.press_drag(p, hand)
                out[hand] = r
                errs.append(1.0 if not r.get("stable") or r.get("grip") is None else r["grip"] - target)
    out["loss"] = round(float(np.mean(np.square(errs))), 4)
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-grip", action="store_true")
    ap.add_argument("--out", default="runs/slab_fit.jsonl")
    ap.add_argument("--eval", default=None, help="JSON parameter overrides: evaluate once and print")
    a = ap.parse_args()
    if a.eval:
        print(json.dumps(evaluate(json.loads(a.eval), a.with_grip), indent=1))
        return
    rng = np.random.default_rng(a.seed)
    trials = [sample(rng) for _ in range(a.trials)]
    best = None
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as fh:
        for f in as_completed([ex.submit(evaluate, t, a.with_grip) for t in trials]):
            r = f.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if best is None or r["loss"] < best["loss"]:
                best = r
                print("best so far:", json.dumps(r), flush=True)
    print("\nBEST", json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
