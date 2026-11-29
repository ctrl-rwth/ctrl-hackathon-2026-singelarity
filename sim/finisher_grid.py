"""From a start, run the heuristic's presses until the slab stops moving, then try candidate finishing moves.

    .venv/bin/python -m sim.finisher_grid --start 1.6 9.2 -0.4 --workers 8
Each candidate runs in its own process from a fresh scene (presses are re-run), so results are independent.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

CANDIDATES = {
    "press30": [("press", {"force": 30})],
    "drag_top_r_y50": [("push", dict(x=0.2, y=-0.50, heading_deg=270, length=0.08, height=0.0))],
    "drag_top_r_y46_lo": [("push", dict(x=0.2, y=-0.46, heading_deg=270, length=0.10, height=-0.01))],
    "drag_top_both_y50": [("push", dict(x=0.25, y=-0.50, heading_deg=270, length=0.08, height=0.0, bimanual=True))],
    "drag_top_both_y46_lo": [("push", dict(x=0.25, y=-0.46, heading_deg=270, length=0.10, height=-0.01, bimanual=True))],
    "drag_top_both_y46_x15": [("push", dict(x=0.15, y=-0.46, heading_deg=270, length=0.10, height=-0.005, bimanual=True))],
    "drag_then_press": [("push", dict(x=0.25, y=-0.47, heading_deg=270, length=0.10, height=-0.01, bimanual=True)), ("press", {"force": 25})],
    "two_drags": [("push", dict(x=0.25, y=-0.47, heading_deg=270, length=0.10, height=-0.01, bimanual=True)),
                  ("push", dict(x=0.25, y=-0.47, heading_deg=270, length=0.10, height=-0.01, bimanual=True))],
}


def run(name, start, n_press):
    import contextlib
    import io
    from sim.tnijdam_primitives import TnijdamPrimitives
    with contextlib.redirect_stdout(io.StringIO()):
        sb = TnijdamPrimitives(*start)
        last = None
        for _ in range(n_press):
            sb.press(20)
            a = sb.pose()["across_cm"]
            if last is not None and abs(a - last) < 0.3:
                break
            last = a
        before = {**sb.pose(), **{k: v for k, v in sb.bench_metrics().items() if k in ("max_edge_cm", "passed")}}
        res = []
        for prim, args in CANDIDATES[name]:
            r = sb.push(**args) if prim == "push" else sb.press(args["force"])
            res.append({k: r.get(k) for k in ("covered_cm", "peak_push_n", "stopped", "aborted")})
        m = sb.bench_metrics()
        after = {**sb.pose(), "max_edge_cm": m["max_edge_cm"], "passed": m["passed"], "near": m["near"], "far": m["far"]}
        sb.close()
    return {"cand": name, "before": before, "after": after, "res": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, nargs=3, default=[1.6, 9.2, -0.4])
    ap.add_argument("--presses", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    names = a.only or list(CANDIDATES)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run, names, [a.start] * len(names), [a.presses] * len(names)):
            b, f = r["before"], r["after"]
            print(f"{r['cand']:24s} before across {b['across_cm']:+5.2f} edge {b['max_edge_cm']:+5.1f} | after across {f['across_cm']:+5.2f} "
                  f"along {f['along_cm']:+5.2f} yaw {f['yaw_deg']:+5.2f} edge {f['max_edge_cm']:+5.1f} {'PASS' if f['passed'] else '    '} | "
                  + " ; ".join(f"cov {x['covered_cm']} pk {x['peak_push_n']} {x['stopped'] or ''}{(x['aborted'] or '')[:30]}" for x in r["res"]), flush=True)


if __name__ == "__main__":
    main()
