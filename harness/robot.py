"""Harness backends for the real robot: GM461 side camera as perception, press.py on the G1 as primitives.

The primitives run press.py (the robot-tested copy, PRESS_DIR, default the js/slab-calib worktree) as a child
process in this terminal, so its safety prompts (Enter / Ctrl-C) appear to the operator as usual. Results are
read back from the run file press.py writes.

    python -m harness.live --backend robot --robot enp195s0f0 --press-args "--standoff 0.2 --rim-height 0.798"
"""
from __future__ import annotations

import io
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

PRESS_DIR = Path(os.environ.get("PRESS_DIR", Path.home() / "code/ctrl-hackathon-singelarity-a"))
PYTHON = os.environ.get("PRESS_PYTHON", str(PRESS_DIR / "deployment/.venv/bin/python"))


def _gm461():
    sys.path.insert(0, str(PRESS_DIR / "tools/gm461"))
    import gm461
    return gm461


class GM461Perception:
    """perceive_slab / measure_fill / look from one GM461 measurement (tray tags -> box frame -> height map)."""

    source = "gm461"

    def __init__(self, along=0.20, thickness=None, record=None):
        self.g = _gm461()
        if thickness is not None:
            self.g.SLAB_THICKNESS = thickness
        self.cam = self.g.Camera(None)
        import atexit                                         # the camera helper runs in its own session: close it
        atexit.register(self.close)                           # with us, or it holds the camera after we exit
        self.along = along
        self.last = None
        self.pose = None
        if record:                                            # the camera, the whole session, into a rerun file
            import threading
            import rerun as rr
            self.rr = rr
            rr.init("harness gm461")
            rr.save(str(record))
            rr.log("/box", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            rr.log("/box/tray", rr.LineStrips3D(self.g.box_lines(), colors=[(80, 200, 80), (230, 180, 0), (200, 80, 80)]),
                   static=True)
            self.recording = True
            threading.Thread(target=self._record, daemon=True).start()
            print(f"recording the camera to {record}", flush=True)
        else:
            self.rr = None

    def close(self):
        self.recording = False
        try:
            self.cam.close()
        except Exception:
            pass

    def _record(self):
        import cv2
        rr, k = self.rr, 0
        t0 = time.time()
        while self.recording:
            try:
                calib, depth, rgb = self.cam.latest()
                rr.set_time("wall", duration=time.time() - t0)
                rr.log("/camera/rgb", rr.Image(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)).compress(jpeg_quality=80))
                rr.log("/camera/depth", rr.DepthImage(depth, meter=1000.0 / float(calib.get("DepthScaleUnit", 1.0))))
                if self.pose is not None and k % 4 == 0:      # box-frame points about once a second
                    pts = self.g.depth_to_box(depth, calib, self.pose, step=3)
                    keep = (pts[:, 2] > -0.3) & (pts[:, 2] < 0.8)
                    rr.log("/box/points", rr.Points3D(pts[keep], radii=0.004))
                k += 1
            except Exception as exc:                          # never let recording break the session
                print(f"(recording: {exc})", flush=True)
                time.sleep(1.0)
            time.sleep(0.25)

    def _measure(self):
        for _ in range(3):
            out, calib, depth, rgb, seen, extra = self.g.measure(self.cam, self.along)
            if "error" not in out:
                self.last = (out, rgb, seen)
                if extra is not None:
                    self.pose = extra[4]["T_box_rgb"]
                if self.rr is not None:
                    self.rr.log("/measurements", self.rr.TextLog(json.dumps(out, default=str)))
                return out
            time.sleep(0.5)
        raise RuntimeError(out["error"])

    def perceive_slab(self) -> dict:
        out = self._measure()
        s = out["slab"]
        known = s["across_cm"] is not None
        return {"visible": known, "along_cm": None, "across_cm": s["across_cm"], "yaw_deg": s["yaw_deg"],
                "too_far": s["too_far"], "top_above_rim_cm": s["max_proud_cm"],
                "near_edge": s["near_edge"], "far_gap_cm": s["far_gap_cm"],
                "grip_edge": {"x": -self.along, "edge_inward_cm": out.get("inward_cm"), "edge_top_cm": out.get("top_cm"),
                              "note": "near edge where the left hand grips: pass these to pull with this x"},
                "seated_top_cm": s.get("seated_top_cm"),
                "note": "across from the far-edge gap (too close) or the near edge (too far); along is not measured; "
                        "yaw + = the robot's left end further away; near_edge keys are press.py along, + = robot's LEFT",
                "sigma": {"pos_cm": 1.0, "yaw_deg": 2.0, "height_cm": 2.0}, "source": self.source}

    def measure_fill(self) -> dict:
        s = self._measure()["slab"]
        return {"inside_frac": s["fill_frac"], "max_proud_cm": s["max_proud_cm"],
                "edge_proud_cm": {"near": max([v["top_cm"] for v in s["near_edge"].values() if v["top_cm"] is not None],
                                              default=None)},
                "seated": s["seated"], "seen_frac": s["seen_frac"], "source": self.source}

    def look(self, view: str = "side") -> tuple[dict, bytes | None]:
        import cv2
        self._measure()
        out, rgb, seen = self.last
        vis = rgb.copy()
        for i, c in seen.items():
            cv2.polylines(vis, [c.astype("int32")], True, (255, 0, 255), 2)
        vis = cv2.resize(vis, (640, 480))
        ok, png = cv2.imencode(".png", vis)
        return {"view": "side (GM461, beyond the tray's right end)", "width": 640, "height": 480,
                "source": self.source}, png.tobytes() if ok else None


class RobotPrimitives:
    """push -> press.py sweep, press -> press.py pass, on the robot, with this session's stance/height settings."""

    backend = "robot"

    def __init__(self, robot: str | None, press_args: str = "", sides=("left",)):
        self.robot = robot
        self.common = shlex.split(press_args)
        self.sides = sides

    def _run(self, command, args):
        kind = "robot" if self.robot else "sim"                # no robot: press.py's own simulation (dry run)
        before = set((PRESS_DIR / "runs").glob(f"*-{command}-{kind}.json"))
        cmd = [PYTHON, "press.py", command, *(["--robot", self.robot] if self.robot else []), *self.common, *args]
        print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        # stdin stays the operator's terminal (prompts are answered there); stdout is relayed live and kept
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C is press.py's (safe stop), not ours
        proc = subprocess.Popen(cmd, cwd=PRESS_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        text = bytearray()
        while True:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            text += chunk
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
        code = proc.wait()
        signal.signal(signal.SIGINT, previous)
        new = sorted(set((PRESS_DIR / "runs").glob(f"*-{command}-{kind}.json")) - before)
        run = json.loads(new[-1].read_text()) if new else {}
        run["_stdout"] = text.decode(errors="replace")
        return code, run

    def _run_grip(self, args):
        kind = "robot" if self.robot else "sim"
        before = set((PRESS_DIR / "runs").glob(f"*-grip-{kind}.json"))
        cmd = [PYTHON, "grip.py", *args, *(["--robot", self.robot] if self.robot else []), *self.common]
        print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        # Ctrl-C belongs to grip.py (it opens the hand and backs out); the harness must not die under it
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            code = subprocess.call(cmd, cwd=PRESS_DIR)        # grip.py asks the operator (nudge, grip, slab moved)
        finally:
            signal.signal(signal.SIGINT, previous)
        new = sorted(set((PRESS_DIR / "runs").glob(f"*-grip-{kind}.json")) - before)
        return code, (json.loads(new[-1].read_text()) if new else {})

    def run(self, name: str, args: dict) -> dict:
        if name == "push":
            side = "right" if args["x"] > 0 else "left"
            if side not in self.sides:
                return {"aborted": f"the {side} hand is not in use on this robot (working: {', '.join(self.sides)}); "
                                   f"use x {'<' if side == 'right' else '>'} 0"}
            code, run = self._run("sweep", ["--x", str(args["x"]), "--y", str(args["y"]),
                                            "--heading-deg", str(args["heading_deg"]), "--length", str(args["length"]),
                                            "--height", str(args.get("height", 0.03))])
            import re
            log = run.get("_stdout", "")
            out = {"side": side, "exit_code": code, "stopped": run.get("stopped")}
            m = re.search(r"can cover (\d+) of (\d+) cm", log)
            if m:
                out["planned_cm"] = int(m.group(1))
            m = re.search(r"swept (\d+) cm(?:, stopped: ([^\n,]+))?(?:, push up to (\d+) N)?", log)
            if m:
                out["covered_cm"] = int(m.group(1))
                out["sweep_stopped"] = m.group(2)
                out["peak_push_n"] = int(m.group(3)) if m.group(3) else None
            elif code != 0 or run.get("stopped"):
                out["aborted"] = run.get("stopped") or log.strip().splitlines()[-1:]
            return out
        if name == "pull":
            side = "right" if args["x"] > 0 else "left"
            if side not in self.sides:
                return {"aborted": f"the {side} hand is not in use on this robot (working: {', '.join(self.sides)})"}
            if args.get("edge_inward_cm") is None:
                return {"aborted": "on the robot a pull needs edge_inward_cm and edge_top_cm (perceive_slab.near_edge)"}
            # grip.py's edge grasp with the settings that held the slab on 29 Nov (lean 24, fingers tipped up)
            grip = ["run", "--side", side, "--along", f"{-args['x']:.3f}",
                    "--edge-inward", f"{args['edge_inward_cm'] / 100:.3f}", "--edge-top", f"{args.get('edge_top_cm', 3.0) / 100:.3f}",
                    "--lean-deg", f"{args.get('lean_deg', 21):.0f}", "--speed", "0.35", "--palm-gap", "0.0", "--insert", "0.07", "--fingers-up", "10", "20",
                    "--in-limit", "12", "--fingers", "0.0", "--thumb-bend", "0.4", "--distance", f"{-args['distance']:.3f}",
                    "--pull-lift", f"{args.get('lift', 0.03):.3f}", "--pull-limit", "20"]
            code, run = self._run_grip(grip)
            res = run.get("result", {})
            return {"side": side, "exit_code": code, "stopped": run.get("stopped"),
                    **{k: res[k] for k in ("planned_cm", "hand_moved_cm", f"{side}_moved_in_cm", "fingers_after_grip",
                                           "peak_holding_back_n", "slab_moved_cm") if k in res}}
        if name == "steer":
            side = "right" if args["x"] > 0 else "left"
            if side not in self.sides:
                return {"aborted": f"the {side} hand is not in use on this robot"}
            code, run = self._run_grip(["run", "--steer", "--side", side, "--along", f"{-args['x']:.3f}",
                                        "--inward", f"{args.get('inward_cm', 8) / 100:.3f}",
                                        "--steer-force", f"{args.get('force_n', 40):.0f}",
                                        "--lean-deg", f"{args.get('lean_deg', 15):.0f}", "--speed", "0.35"])
            return {"side": side, "exit_code": code, "stopped": run.get("stopped"), "presses": run.get("result", {}).get("steer")}
        if name == "press":
            points = {"left": [0.12, 0.30], "right": [-0.12, -0.30]}
            segments = ",".join(f"{p:.2f}" for s in self.sides for p in points[s])
            extra = ["--segments", segments, "--force", str(args.get("force", 20.0))]
            if args.get("push_n"):
                extra += ["--press-push", str(args["push_n"])]
            if args.get("inward_cm") is not None:
                extra += ["--inward", f"{args['inward_cm'] / 100:.3f}"]
            if args.get("overpress_cm") is not None:
                extra += ["--overpress", f"{args['overpress_cm'] / 100:.3f}"]
            code, run = self._run("pass", extra)
            return {"exit_code": code, "stopped": run.get("stopped"), "points": run.get("results", [])}
        raise KeyError(name)
