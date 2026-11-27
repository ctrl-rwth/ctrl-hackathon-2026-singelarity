# Singelarity · Insulate the Wall

We are building a Unitree G1 policy for fitting deformable insulation into a timber tray.

| Directory | What lives here |
| --- | --- |
| [sim/](sim/) | MuJoCo scenes, slab calibration, training and headless evaluations |
| [policies/](policies/) | Learned policies and standalone inference |
| [robot/](robot/) | Hardware deployment and calibration handoff |
| [assets/](assets/) | Measured dimensions, captures, reconstructed meshes and demo previews |
| [tools/](tools/) | Capture and mesh reconstruction tools |
| [notes/](notes/) | Project notes, including [G1 sim-to-real findings](notes/g1-sim2real.md) |

From the repository root on macOS, run the two-hand raised-edge experiment with the organizers' G1 model installed locally.

```bash
uv venv --python 3.12
uv pip install -r sim/requirements.txt
.venv/bin/mjpython -m sim.raised_edge --watch recover
```

To replay or train the learned bimanual controller in mjlab, follow the [two-hand policy guide](policies/README.md#two-hand-raised-edge-policy).

The [simulation guide](sim/README.md) covers model setup, the headless checks and the other demos.
