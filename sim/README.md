# sim: MuJoCo scenes for the tray, the slab and the G1

Run from the repo root with the root venv (`uv pip install -r sim/requirements.txt`, MuJoCo 3.2.7).

| file | what |
|---|---|
| `panel_scene.py` | Measured, movable wall trays (`assets/panels/dimensions.json`) and a separate insulation slab |
| `flexible_slab.py` | Slab built from coupled lengthwise strips with compressible surface cells |
| `level_b_eval.py` | Full G1 (press.py's PD control + Inspire hands) pushing the deformable slab in one scene |
| `motion_primitives.py` | G1 manipulation primitives: bimanual yaw couple, scoop-lift-slide, top taps, flatten press |
| `tnijdam_primitives.py` | G1 standing at the tray with the slab on top; `push` / `press` / pull one call at a time (used by `harness/`) |
| `grasp.py` | Edge grasp of the slab with both hands, squaring it into the cavity |
| `slab_lab/` | Soft-body slab on MuJoCo 4 (separate venv): calibration, grip and pull studies. See its README |

The calibrated slab used for training and the harness is `slab_model.py` in the repo root.

```bash
.venv/bin/python -m sim.tnijdam_primitives --viewer          # G1 at the tray, run primitives
.venv/bin/python -m sim.level_b_eval --out runs/rerun/level-b-g1.rrd
```
