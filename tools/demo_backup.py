"""The backup demo: measure the slab, push it square with one hand, press it in, measure again.

Fixed rules, no policy, the operator confirms every step. It calls press.py for each robot move,
so every safety prompt, guard and Ctrl-C of press.py applies unchanged, and each move is a run of
its own with its own log under runs/.

    python tools/demo_backup.py --robot enp195s0f0          on the robot, left arm, side camera
    python tools/demo_backup.py --robot IF --no-camera      type the slab's offset instead of measuring it
    python tools/demo_backup.py --no-camera --across -6     dry run in simulation, slab 6 cm too close

Steps:
  1. stance (tray EMPTY): press.py stance; you type what you see, it gives standoff, turn and rim
     height, and every later step uses those numbers. --skip-stance leaves it out; then give
     --standoff, --yaw-deg and --rim-height yourself if they differ from press.py's.
  2. You place the slab: far edge in the cavity, near edge on or near the near rail.
  3. Measure (tools/gm461/gm461.py snapshot): how far the slab is from where it belongs.
  4. While it is more than --tolerance too close (at most --max-pushes times): one push on its near
     face with the wrist's underside, 25 cm to the arm's side of the centre, then measure again.
     A slab that sits too FAR is pulled back first, at most --max-pulls times: grip.py takes its
     near edge with the left hand and pulls up to 8 cm (it asks you at each stage). If the edge is
     more than 15 cm in, or with --no-pull, you are asked to move the slab by hand.
  5. The finishing press with the same arm at its two press points (press.py pass, --press-push).
     With a slab cut thinner than the cavity is deep (--slab-thickness, metres) the wrist cannot
     follow it to the bottom: it reaches about the rim top and no lower.
  6. Measure again and print before and after: share of the cavity filled, highest point above
     the rim, seated or not. That is the fill quality to report.

Options not listed here go to press.py as they are (for example --speed 0.35, --standoff 0.20).
Never pass --yes on the robot. Before starting: eduVPN off, robot in FSM 802, the pressing hand a
fist (python grip.py fingers --robot IF), 0.75 m free at both sides and 0.5 m behind the robot.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
NEAR_FACE = -0.5925                      # across position (press.py sweep's --y) of the near inner face
CLEAR = 0.07                             # the wrist comes down this far in front of the slab's near face
STOP_SHORT = 0.04                        # and stops this far in front of where the face belongs
FURTHEST = 0.10                          # a slab further out than this hangs too far over the near rail
GRIP_ALONG = 0.20                        # where along the near edge the hand grips for a pull, metres
GRIP_REACH = 15.0                        # the edge can be gripped up to this far in from the near inner face, cm


def ask(text, on_robot):
    """Wait for the operator. In simulation nothing is asked."""
    if on_robot:
        input(f"\n>>> {text}\n    Enter to go on, Ctrl-C to stop here. ")
    else:
        print(f"\n>>> {text}")


def newest(pattern, since):
    files = [f for f in RUNS.glob(pattern) if f.stat().st_mtime >= since - 1]
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def press(command, options, robot, extra):
    """One press.py run. Returns (exit status, its saved .json as a dict or None)."""
    line = [sys.executable, str(REPO / "press.py"), command] + [str(v) for v in options] + extra
    if robot:
        line += ["--robot", robot]
    print("\n$ " + " ".join(line[1:]).replace(str(REPO) + "/", ""))
    started = time.time()
    status = subprocess.run(line, cwd=REPO).returncode
    saved = newest(f"*-{command}-{'robot' if robot else 'sim'}.json", started)
    return status, json.loads(saved.read_text()) if saved else None


def measure(args, on_robot, label):
    """The slab's state: {"across_cm", "yaw_deg", "too_far", "fill_frac", "max_proud_cm", "seated"}.

    From the side camera, or typed in (--no-camera, or when the camera gives no answer). In a dry
    run without a camera the offset is --across and each push is taken to have worked.
    """
    if not args.no_camera:
        started = time.time()
        line = [sys.executable, str(REPO / "tools" / "gm461" / "gm461.py"), "snapshot", "--along", str(GRIP_ALONG)]
        if args.slab_thickness is not None:
            line += ["--slab-thickness", str(args.slab_thickness)]
        try:
            subprocess.run(line, cwd=REPO, timeout=60, stdout=subprocess.DEVNULL)
            saved = newest("gm461/*-gm461.json", started)
            whole = json.loads(saved.read_text()) if saved else {}
            slab = whole.get("slab")
            if slab:                                              # the near edge where the hand would grip
                slab["edge"] = {"inward_cm": whole.get("inward_cm"), "top_cm": whole.get("top_cm")}
        except (subprocess.TimeoutExpired, OSError, ValueError) as problem:
            print(f"camera: {problem}")
            slab = None
        if slab and slab.get("across_cm") is not None:
            print(f"{label}: " + describe(slab))
            return slab
        print("The camera gave no slab measurement (tags hidden, camera not connected?).")
    lying = 100 * ((0.116 if args.slab_thickness is None else args.slab_thickness) - 0.116)   # top of a slab on the bottom
    if not on_robot:
        return {"across_cm": args.across, "yaw_deg": 0.0, "too_far": args.across > 3, "fill_frac": None,
                "max_proud_cm": None, "seated": None, "typed": True,
                "edge": {"inward_cm": args.across + 1.0, "top_cm": lying}}
    while True:
        typed = input(f"\n>>> {label}: how far is the slab from where it belongs, in cm?\n"
                      "    (- = too close to the robot, + = too far; measure at the far edge) ")
        try:
            across = float(typed.replace(",", "."))
            break
        except ValueError:
            print("A number, please: for example -6 or 0")
    typed = input("    Highest point of the slab above the rim top, in cm (Enter to skip): ")
    try:
        proud = float(typed.replace(",", "."))
    except ValueError:
        proud = None
    edge = None
    if across > 3:                                                # a pull needs the near edge
        try:
            inward = float(input("    Near edge of the slab, 20 cm left of the centre: cm in from the near inner face: ").replace(",", "."))
            typed = input(f"    Its top, cm above the rim top (- = below; Enter for {lying:+.1f}): ").replace(",", ".")
            edge = {"inward_cm": inward, "top_cm": float(typed) if typed.strip() else lying}
        except ValueError:
            pass
    return {"across_cm": across, "yaw_deg": None, "too_far": across > 3, "fill_frac": None, "max_proud_cm": proud,
            "seated": None if proud is None else bool(proud < 1.5 and abs(across) < 2), "typed": True, "edge": edge}


def describe(slab):
    across, yaw = slab["across_cm"], slab.get("yaw_deg")
    where = "where it belongs" if abs(across) < 0.05 else f"{abs(across):.1f} cm too {'close' if across < 0 else 'far'}"
    parts = [where]
    if yaw is not None:
        parts.append(f"turned {yaw:+.1f} deg")
    if slab.get("fill_frac") is not None:
        parts.append(f"{100 * slab['fill_frac']:.0f} % of the cavity filled")
    if slab.get("max_proud_cm") is not None:
        parts.append(f"highest point {slab['max_proud_cm']:+.1f} cm above the rim")
    if slab.get("seated") is not None:
        parts.append("SEATED" if slab["seated"] else "not seated")
    return ", ".join(parts)


def push_for(across_cm, sign, x):
    """press.py sweep options for a push that brings a slab `across_cm` (negative) too close back.

    The wrist comes down CLEAR in front of the slab's near face, 3 cm above the rim (at rim
    height it would land on the part of the slab that hangs over the rail), and moves away from
    the robot until it is STOP_SHORT in front of where that face belongs; the measurement after
    it decides whether another push follows.
    """
    off = min(-across_cm / 100, FURTHEST)
    return ["--x", f"{sign * x:.2f}", "--y", f"{NEAR_FACE - off - CLEAR:.3f}", "--height", "0.03", "--heading-deg", "90",
            "--length", f"{off + CLEAR - STOP_SHORT:.3f}", "--slab-on-top", "0.10", "--approach", "0.22",
            "--sweep-approach", "0.22"]


LEAN_CHECK = """
import sys
import g1_arms as g, press as P
directory = g.model_directory(None)
for lean in (24, 21, 18, 15, 12):
    cfg = P.parse(["ready"] + sys.argv[1:] + ["--lean-deg", str(lean)])
    cfg.face, cfg.sim_fingers = "palm", 0.0
    if P.plan(g.Body(directory, cfg.face), P.Checker(P.TrayScene(directory, cfg), cfg), cfg) is not None:
        print("LEAN", lean)
        break
"""


def grip_lean(extra):
    """The most forward lean, up to 24 degrees, at which the arms can still be brought over the tray palm down
    for this stance. More lean reaches further in; at a high rim the arms then no longer clear the tray."""
    print("\nFinding the forward lean for the grasp (up to a minute)...")
    found = subprocess.run([sys.executable, "-c", LEAN_CHECK] + [v for v in extra if v != "--yes"], cwd=REPO,
                           capture_output=True, text=True).stdout
    leans = [line.split()[1] for line in found.splitlines() if line.startswith("LEAN ")]
    return leans[0] if leans else None


def pull(across_cm, edge, arm, robot, extra, lean):
    """One grip.py edge grasp and pull towards the robot. grip.py asks the operator itself (nudge, grip, pull).
    Returns its exit status."""
    distance = min(across_cm / 100, 0.08)
    line = [sys.executable, str(REPO / "grip.py"), "run"] + extra + [
        "--side", arm, "--along", str(GRIP_ALONG), "--lean-deg", str(lean), "--edge-inward", f"{edge['inward_cm'] / 100:.3f}",
        "--edge-top", f"{edge['top_cm'] / 100:.3f}", "--palm-gap", "0.0", "--insert", "0.07", "--fingers-up", "10", "20",
        "--in-limit", "12", "--fingers", "0.0", "--thumb-bend", "0.4", f"--distance=-{distance:.3f}", "--pull-lift", "0.03",
        "--pull-limit", "20"]
    if robot:
        line += ["--robot", robot]
    print("\n$ " + " ".join(line[1:]).replace(str(REPO) + "/", ""))
    return subprocess.run(line, cwd=REPO).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="Other options go to press.py.")
    parser.add_argument("--robot", metavar="INTERFACE", help="Run on the robot through this network interface")
    parser.add_argument("--arm", choices=("left", "right"), default="left", help="The arm that pushes and presses")
    parser.add_argument("--no-camera", action="store_true", help="Type the slab's offset instead of measuring it")
    parser.add_argument("--across", type=float, default=-6.0, help="Dry run without a camera: the slab's offset, cm")
    parser.add_argument("--skip-stance", action="store_true", help="Leave out the stance check")
    parser.add_argument("--tolerance", type=float, default=1.5, help="Push while the slab is more than this too close, cm")
    parser.add_argument("--max-pushes", type=int, default=3)
    parser.add_argument("--push-x", type=float, default=0.25, help="Where the push lands: metres to the arm's side of the centre")
    parser.add_argument("--force", type=float, default=35.0, help="Finishing press: force at which a press stops, N")
    parser.add_argument("--press-push", type=float, default=15.0, help="Finishing press: force added once the slab is met, N")
    parser.add_argument("--no-press", action="store_true", help="Leave out the finishing press")
    parser.add_argument("--no-pull", action="store_true", help="A slab that sits too far: ask for it to be moved by hand")
    parser.add_argument("--max-pulls", type=int, default=2)
    parser.add_argument("--grip-lean", default=None, help="Forward lean for the grasp, degrees (default: the most that works, up to 24)")
    parser.add_argument("--slab-thickness", type=float, default=None, help="Slab thickness for the camera's seated test, metres "
                        "(default: as deep as the cavity, 0.116; the slab cut to half is about 0.058)")
    args, extra = parser.parse_known_args()
    sys.stdout.reconfigure(line_buffering=True)                  # keep our lines in order with press.py's
    if "--yes" in extra and args.robot:
        raise SystemExit("--yes is not for the robot: every step is confirmed at the keyboard.")
    on_robot = args.robot is not None
    sign = -1 if args.arm == "left" else 1                       # sweeps: the robot's left is -x
    points = "0.12,0.30" if args.arm == "left" else "-0.12,-0.30"  # press points: the robot's left is +
    log = {"arm": args.arm, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "steps": []}

    thickness = 0.116 if args.slab_thickness is None else args.slab_thickness
    print(f"Slab thickness {100 * thickness:.1f} cm: seated, its top lies {100 * (0.116 - thickness):.1f} cm below the rim top.")
    if thickness < 0.10:
        print("The wrist reaches down to about the rim top, not below it: it can push the near edge of this slab into the\n"
              "cavity's mouth but cannot follow it to the bottom. Whether it ends seated is for the measurement to say.")
    try:
        if not args.skip_stance:
            ask("Step 1, stance. The tray must be EMPTY. Each wrist hovers over the near inner edge in turn and you type "
                "what you see.", on_robot)
            status, run = press("stance", [], args.robot, extra)
            found = (run or {}).get("results") or []
            if found:
                stance = found[0]
                extra += ["--standoff", str(stance["standoff"]), "--yaw-deg", str(stance["yaw_deg"]),
                          "--rim-height", str(stance["rim_height"])]
                log["stance"] = stance
                print(f"\nUsing --standoff {stance['standoff']} --yaw-deg {stance['yaw_deg']} --rim-height {stance['rim_height']} "
                      "from here on. Do not move the robot's feet.")
                if abs(stance["yaw_deg"]) > 4 or not 0.15 <= stance["standoff"] <= 0.24:
                    raise SystemExit("That stance is too far off to work from: stand the robot square, 20 cm from the tray, "
                                     "and start again.")
            elif status and on_robot:
                raise SystemExit("The stance check did not finish: start again.")

        ask("Step 2. Place the slab: far edge in the cavity, near edge on or near the near rail. Then step back.", on_robot)
        before = measure(args, on_robot, "Before")
        log["before"] = now = before

        pushes = pulls = 0
        while pushes < args.max_pushes:
            across = now["across_cm"]
            edge = now.get("edge") or {}
            can_grip = (not args.no_pull and pulls < args.max_pulls and args.arm == "left"
                        and edge.get("inward_cm") is not None and edge.get("top_cm") is not None)
            if (across > 3 or now.get("too_far")) and can_grip and edge["inward_cm"] <= GRIP_REACH:
                pulls += 1
                ask(f"Pull {pulls} of at most {args.max_pulls}: the slab sits {across:.1f} cm too far. The left hand takes its "
                    f"near edge ({edge['inward_cm']:.1f} cm in, top {edge['top_cm']:+.1f} cm) and pulls "
                    f"{100 * min(across / 100, 0.08):.0f} cm towards the robot. grip.py asks at each stage.", on_robot)
                lean = args.grip_lean or grip_lean(extra)
                if lean is None:
                    ask("No way was found to bring the hand over the tray for a grasp from this stance. Pull the slab back by "
                        "hand, then step back.", on_robot)
                    args.no_pull = True
                    if not on_robot:
                        break
                    now = measure(args, on_robot, "After pulling it back")
                    continue
                args.grip_lean = lean
                status = pull(across, edge, args.arm, args.robot, extra, lean)
                log["steps"].append({"pull": pulls, "slab_before": now, "status": status})
                if on_robot or not args.no_camera:
                    now = measure(args, on_robot, f"After pull {pulls}")
                else:                                             # dry run: take the pull to have worked
                    now = {**now, "across_cm": across - 100 * min(across / 100, 0.08), "too_far": False}
                    print(f"(dry run: slab now taken to be {describe(now)})")
                continue
            if across > 3 or now.get("too_far"):
                ask(f"The slab sits {across:.1f} cm too FAR. The robot cannot bring it back: pull it towards the robot by "
                    "hand, then step back.", on_robot)
                if not on_robot:
                    break
                now = measure(args, on_robot, "After pulling it back")
                continue
            if across >= -args.tolerance:
                print(f"\nThe slab is within {args.tolerance:.1f} cm across: no push needed.")
                break
            if -across / 100 > FURTHEST + 0.02:
                ask(f"The slab is {-across:.0f} cm too close, more than the robot can push from here. Move it to within "
                    f"{100 * FURTHEST:.0f} cm by hand, then step back.", on_robot)
                if not on_robot:
                    break
                now = measure(args, on_robot, "After moving it")
                continue
            pushes += 1
            ask(f"Step 3, push {pushes} of at most {args.max_pushes}: the {args.arm} wrist comes down in front of the slab's "
                f"near face and travels {-across - 100 * STOP_SHORT + 100 * CLEAR:.0f} cm away from the robot.", on_robot)
            status, run = press("sweep", push_for(across, sign, args.push_x), args.robot, extra)
            log["steps"].append({"push": pushes, "slab_before": now, "status": status, "run": (run or {}).get("results")})
            if status and on_robot:
                ask("That push did not finish (see above). Go on to measuring anyway?", on_robot)
            if on_robot or not args.no_camera:
                now = measure(args, on_robot, f"After push {pushes}")
            else:                                                 # dry run: take the push to have worked
                now = {**now, "across_cm": -100 * STOP_SHORT + 3.0, "too_far": False}
                print(f"(dry run: slab now taken to be {describe(now)})")

        if thickness < 0.10 and not args.no_press:
            print("\nNo finishing press for this thin slab: the wrist cannot reach its seated height.")
            args.no_press = True
        if not args.no_press:
            ask(f"Step 4, the finishing press: the {args.arm} wrist presses the near edge at its two points, up to "
                f"{args.force:.0f} N, with {args.press_push:.0f} N added once it meets the slab. The hand must be a fist.",
                on_robot)
            status, run = press("pass", ["--segments", points, "--force", args.force, "--press-push", args.press_push],
                                args.robot, extra)
            log["steps"].append({"press": True, "status": status, "run": (run or {}).get("results")})

        after = measure(args, on_robot, "After") if on_robot or not args.no_camera else now
        log["after"] = after
        print("\n" + "=" * 72 + "\nFill quality, before and after\n" + "=" * 72)
        rows = (("offset across", "across_cm", lambda v: f"{v:+.1f} cm"), ("turn", "yaw_deg", lambda v: f"{v:+.1f} deg"),
                ("cavity filled", "fill_frac", lambda v: f"{100 * v:.0f} %"),
                ("highest point above the rim", "max_proud_cm", lambda v: f"{v:+.1f} cm"),
                ("seated", "seated", lambda v: "yes" if v else "no"))
        for name, key, show in rows:
            cells = ["-" if state.get(key) is None else show(state[key]) for state in (before, after)]
            print(f"  {name:28s} {cells[0]:>12s}  ->  {cells[1]:>12s}")
        print(f"  pulls made: {pulls}; pushes made: {pushes}" + ("" if args.no_press else "; finishing press: done"))
    except KeyboardInterrupt:
        print("\nStopped at the keyboard.")
        log["stopped"] = "keyboard"
    finally:
        RUNS.mkdir(exist_ok=True)
        path = RUNS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-demo-backup-{'robot' if on_robot else 'sim'}.json"
        path.write_text(json.dumps(log, indent=1))
        print(f"\nSaved: {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
