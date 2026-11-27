# Singelarity: Insulate the Wall

First experiment: move the G1's left palm toward a visible target in MuJoCo.

## Run on macOS

Use Python 3.12 and the `mjpython` launcher for the interactive window:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/mjpython reach_demo.py
```

The robot assets come from the [organizers' repository](https://github.com/ctrl-rwth/ctrl-hackathon-2026/tree/main/insulate-the-wall/inspire-hand-dfq).
The script looks for that checkout next to this repository or its parent directory.
For another location, pass `--model-dir /path/to/inspire-hand-dfq`.
The model is loaded in memory; the organizers' files are not modified or copied.

Click the simulation window to give it keyboard focus:

| Key | Action |
| --- | --- |
| W / S | Move target forward / backward by 3 cm |
| A / D | Move target left / right by 3 cm |
| Q / E | Move target up / down by 3 cm |
| R | Reset robot and target |
| Space | Pause / resume |

The sphere turns green when the cyan palm marker is within 1 cm. Each new target
starts a smooth four-second arm motion. Coordinates are in metres: +X is forward,
+Y is the robot's left, and +Z is up. Drag the mouse to orbit; scroll to zoom.

```bash
.venv/bin/mjpython reach_demo.py --target 0.40 0.25 1.05
.venv/bin/python reach_demo.py --headless
```

The headless command simulates six seconds and exits successfully only when the
palm is within 1 cm, the state is finite, and MuJoCo reports no warnings.

## How it works

Damped least-squares inverse kinematics solves the seven left-arm joint angles
for the palm position. Position motors follow a smooth joint trajectory to that
pose, with gravity compensation. The pelvis stays fixed, as in the supplied model.
The target is a visual marker without collisions.

This experiment controls palm position only. Hand orientation, collision-free path
planning, grasping, balance, and insulation deformation are future work. Some
targets are unreachable, and paths can intersect the robot. The estimated gains
and gravity compensation are for this simulation; this is not a hardware controller.
