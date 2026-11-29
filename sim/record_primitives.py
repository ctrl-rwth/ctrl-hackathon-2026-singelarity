"""Record sim videos of the motion primitives (runs/videos/*.mp4).

    .venv/bin/python -m sim.record_primitives            # all clips in parallel
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path("runs/videos")

PULL = dict(x=0.25, y=-0.47, heading_deg=270, length=0.10, height=-0.01, bimanual=True)

CLIPS = {
    # P2 start from Derck's suite: presses slide it back, far edge stays on the rail; two-hand pull + press seats it
    "p2_press_pull_press": {"start": (1.6, 9.2, -0.4), "plan": [("press", {"force": 20})] * 8 + [("pull", PULL), ("press", {"force": 25})],
                            "stall_presses": True},
    "p1_press": {"start": (0.4, -1.9, -1.3), "plan": [("press", {"force": 20})] * 3},
    "push_away": {"start": (0.0, -8.0, 0.0), "plan": [("push", dict(x=0.2, y=-0.72, heading_deg=90, length=0.10, height=0.0))]},
}


def record(name):
    import contextlib
    import io
    from sim.tnijdam_primitives import TnijdamPrimitives
    spec = CLIPS[name]
    log = []
    with contextlib.redirect_stdout(io.StringIO()):
        sb = TnijdamPrimitives(*spec["start"])
        sb.start_video(OUT / f"{name}.mp4")
        last, stalled = None, False
        for i, (prim, args) in enumerate(spec["plan"]):
            if prim == "press" and spec.get("stall_presses") and stalled and i < len(spec["plan"]) - 1:
                continue
            m0 = sb.bench_metrics()["max_edge_cm"]
            sb.caption = f"{i + 1}. {prim}  " + (", ".join(f"{k}={v}" for k, v in args.items() if k != 'bimanual')
                                                 + ("  (two hands)" if args.get("bimanual") else ""))
            if prim == "press":
                sb.press(args["force"])
            else:
                sb.push(**args)
            p, m = sb.pose(), sb.bench_metrics()
            log.append({"step": i + 1, "primitive": prim, "args": args, "edge_before": m0, "edge_after": m["max_edge_cm"],
                        "across": p["across_cm"], "along": p["along_cm"], "yaw": p["yaw_deg"], "passed": m["passed"]})
            if prim == "press" and last is not None and abs(p["across_cm"] - last) < 0.3:
                stalled = True
            last = p["across_cm"]
        sb.caption = "done: " + ("PASS" if sb.bench_metrics()["passed"] else "not seated")
        for _ in range(40):
            sb.robot.tick()
        sb.close()
    (OUT / f"{name}.json").write_text(json.dumps(log, indent=1))
    return name, log[-1]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(CLIPS)
    with ProcessPoolExecutor(len(names)) as ex:
        for name, last in ex.map(record, names):
            print(name, "->", last)
