"""Flat palm vs claw hand on the soft slab (booth_29 failure vs booth_21 success). Run with the MuJoCo 4 venv."""
import argparse
import contextlib
import io
import itertools
import json
import sys

from sim.slab_lab import bench


def args(**kw):
    a = argparse.Namespace(model="flex", count=[11, 25, 4], young=4e3, poisson=0.2, damping=0.0, edge_damping=0.0,
                           radius=0.004, solref=0.01, dt=0.001, press=20.0, drag=0.10, grip_from_edge=0.06,
                           dof="full", hand="flat")
    for k, v in kw.items():
        setattr(a, k, v)
    return a


if __name__ == "__main__":
    grid = dict(hand=["flat", "claw"], dt=[0.002, 0.001, 0.0005], press=[20.0])
    if len(sys.argv) > 1:
        grid.update(json.loads(sys.argv[1]))
    for combo in itertools.product(*grid.values()):
        kw = dict(zip(grid.keys(), combo))
        with contextlib.redirect_stderr(io.StringIO()):
            r = bench.run(args(**kw))
        print(f"{json.dumps(kw):55s} stable {str(r['stable']):5s} sink {r['sink_cm']:5} cm  hand {r['hand_dx_cm']:6} "
              f"slab {r['slab_dx_cm']:6}  grip {r['grip_ratio']}  t={r['sim_s']}  ({r['wall_s']} s)", flush=True)
