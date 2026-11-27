# Singelarity · Insulate the Wall

We are building a Unitree G1 policy for fitting deformable insulation into a timber tray.

| Directory | What lives here |
| --- | --- |
| [sim/](sim/) | MuJoCo scenes, slab calibration, training and headless evaluations |
| [policies/](policies/) | Learned policies and standalone inference |
| [robot/](robot/) | Hardware deployment and calibration handoff |
| [assets/](assets/) | Measured dimensions, captures, reconstructed meshes and demo previews |
| [tools/](tools/) | Capture and mesh reconstruction tools |
| [notes/](notes/) | Project and hardware reference notes |

From the repository root on macOS, run the scripted two-hand transfer with the organizers' G1 model installed locally.

```bash
uv venv --python 3.12
uv pip install -r sim/requirements.txt
.venv/bin/mjpython -m sim.g1_transfer
```

The [simulation guide](sim/README.md) covers model setup, the headless checks and the other demos.
