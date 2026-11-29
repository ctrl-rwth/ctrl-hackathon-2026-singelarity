"""Try edge_grab (+ optional presses) on a few benchmark starts, with videos.

    .venv/bin/python -m sim.try_grab                      # default starts, in parallel
    .venv/bin/python -m sim.try_grab --start -2.4 -5.2 7.0 --name p4_00 --kw '{"grip_depth": 0.03}'
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DEFAULT = {"p4_00": (-2.4, -5.2, 7.0), "p3_00": (-1.0, -1.9, 10.8), "p5_00": (6.1, 8.5, 8.1)}


def run(name, start, kw, presses, video):
    import contextlib
    import io
    from sim.grasp import SlabGeometry, edge_grab
    from sim.tnijdam_primitives import TnijdamPrimitives
    with contextlib.redirect_stdout(io.StringIO()):
        sb = TnijdamPrimitives(*start)
        if video:
            sb.start_video(Path("runs/videos") / f"grab_{name}.mp4")
        geo0 = SlabGeometry(sb).summary()
        m0 = sb.bench_metrics()
        sb.caption = "edge_grab: perceive edge, open, descend, engage, close, carry, release"
        g = edge_grab(sb, **kw)
        m1 = sb.bench_metrics()
        pres = []
        for i in range(presses):
            sb.caption = f"press {i + 1}"
            sb.press(20)
            pres.append(sb.bench_metrics()["max_edge_cm"])
        m2 = sb.bench_metrics()
        sb.caption = "done: " + ("PASS" if m2["passed"] else "not seated")
        for _ in range(30):
            sb.robot.tick()
        end = sb.pose()
        sb.close()
    return {"name": name, "start": start, "geo": geo0, "edge0": m0["max_edge_cm"], "after_grab_edge": m1["max_edge_cm"],
            "after_grab_pose": g.get("end"), "stages": g["stages"], "press_edges": pres, "end": end,
            "passed": m2["passed"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, nargs=3)
    ap.add_argument("--name", default="custom")
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--presses", type=int, default=2)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    jobs = {a.name: tuple(a.start)} if a.start else DEFAULT
    kw = json.loads(a.kw)
    with ProcessPoolExecutor(len(jobs)) as ex:
        for r in ex.map(run, jobs.keys(), jobs.values(), [kw] * len(jobs), [a.presses] * len(jobs), [not a.no_video] * len(jobs)):
            print(json.dumps(r, default=str))


if __name__ == "__main__":
    main()
