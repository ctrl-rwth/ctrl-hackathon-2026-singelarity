"""Sweep robot_pull parameters in parallel (MuJoCo 4 venv).  python -m sim.slab_lab.pull_sweep '{"curl":[0.6,1.2]}'"""
import argparse, contextlib, io, itertools, json, sys
from concurrent.futures import ProcessPoolExecutor

BASE = dict(edge=0.02, inset=0.06, x=0.22, curl=1.0, thumb_pitch=0.0, thumb_yaw=0.2, press=25.0, depth=0.05, pull=0.10,
            pull_speed=0.7, lift_in_pull=0.0, gain=4.0, press_gain=4.0, video=None, no_video=True)


def one(over):
    from sim.slab_lab import robot_pull as R
    a = argparse.Namespace(**{**BASE, **over})
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sim = R.SoftSlabSim(edge_inward=a.edge)
            res = R.pull(sim, a)
            sim.close()
    except Exception as exc:  # noqa: BLE001
        res = {"error": f"{type(exc).__name__}: {exc}"[:150]}
    return over, res


if __name__ == "__main__":
    grid = json.loads(sys.argv[1])
    combos = [dict(zip(grid, c)) for c in itertools.product(*grid.values())]
    with ProcessPoolExecutor(min(8, len(combos))) as ex:
        for over, r in ex.map(one, combos):
            pr, pu = r.get("press", {}), r.get("pull", {})
            print(json.dumps(over), "| palm h", pr.get("hand_h_cm"), "tips h", pr.get("fingertip_h_cm"), "press N", pr.get("contact_N"), pr.get("outcome"),
                  "| hand", pu.get("hand_cm"), "slab", pu.get("slab_cm"), "GRIP", pu.get("grip"), "| pull N", pu.get("contact_N"),
                  r.get("abort") or r.get("error") or "", flush=True)
