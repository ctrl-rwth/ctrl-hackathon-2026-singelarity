# slab_lab: a soft-body insulation slab we can calibrate and grip

Standalone MuJoCo scenes (no robot) to get the slab right before it goes back into the G1 scene.
State: 28 Nov 2026, late evening. Needs **MuJoCo 4.0.1** (the repo's main venv is 3.2.7, so use a second venv).

```bash
uv venv --python 3.12 .venv-mj4
uv pip install --python .venv-mj4/bin/python "mujoco==4.0.1" numpy pillow        # + "mujoco-warp==4.0.1" for GPU work
.venv-mj4/bin/python -m sim.slab_lab.sandwich both      # bottle + overhang droop + flat/claw grip, default parameters
.venv-mj4/bin/python -m sim.slab_lab.video              # mp4s in runs/videos/ (needs ffmpeg)
.venv-mj4/bin/python -m sim.slab_lab.fit --trials 64 --workers 16 --with-grip
```

## Model (`sandwich.py`)
- **Core**: `flexcomp type="grid" dim="3"`, 1.21 x 0.5175 x 0.116 m, 1.48 kg (20 kg/m3), Young ~4 kPa. Soft through the
  thickness, so a hand can dent it.
- **Skins**: two `flex dim="2" elastic2d="stretch"` membranes built on the core's top and bottom vertex layers (shared
  vertex bodies, so they are bonded exactly). They carry the bending. E_skin * t = 2 EI / (w t^2) = 330 N/m from the
  measured EI = 1.15 N m2 (default 66 kPa x 5 mm).
- **Integrator**: `discrete` (MuJoCo 4: implicit flex elasticity). Stable at dt = 2 ms with material damping.
  Explicit Euler is CFL-limited (wool is light: dt < element / sqrt(E / rho), about 1 ms for the core alone and worse
  with skins) and material/edge damping make it blow up.

## Targets and where we are
Latest, 11x25x4 mesh, CG, dt 2 ms: droop 3.5 / 8.2 / 17.0, bottle 0.77, flat grip 0.07, claw grip 0.19.

| test | rig | sim (7x13x3 mesh, default parameters) |
|---|---|---|
| overhang droop 30 / 40 / 50 cm | 3.5 / 7.0 / 15.0 cm | 3.5 / 7.2 / 16.2 cm |
| 0.5 kg bottle (6.5 cm dia) dent at the centre | 2.0 cm | 0.3 cm (9x19x3: 0.55) **too stiff locally** |
| flat palm pressed 20 N, dragged 10 cm | slides over the wool (booth_29) | grip 0.07 (9x19x3) |
| clawed fingertips at the near edge, dragged | slab follows (booth_21) | grip 0.21 (9x19x3) **too weak** |

grip = slab travel / hand travel. Wool on timber mu = 1.3 (tilt test), hand mu = 1.0, wool contact mu = 0.8.

## Open problems (for the fit)
1. **Dent too shallow**: mesh cells (5-10 cm) are larger than the bottle; the skin also resists local dents.
   Try finer x/y mesh, softer core, softer top skin than bottom skin, lower Poisson.
2. **Grip**: a smooth elastic mesh has no fibres to catch on. Options: finer surface mesh + smaller vertex radius,
   `condim` 4/6, a depth-dependent friction rule for fingertip-flex contacts, calibrated to a rig pull test.
3. **Speed**: use `solver="CG"` (default here; Newton is 5-10x slower with flex). Full test suite (bottle, 3 droops,
   2 grips) at 11x25x4: ~40 s at dt 2 ms, ~20 s at dt 5 ms on one M5 Pro core. PGS and noslip do not work with flex.
   mujoco_warp 4.0.1 loads this model (skins included) but has no Metal backend; on CUDA, batch trials as worlds.
4. Parameters marked as guesses: `poisson`, vertex `radius`, contact `solref`, hand shapes in `hand_xml`.

## Robot in the loop (`robot_pull.py`)
G1 + Inspire hands with the real control path (g1_arms joint law, press.py IK / collision checker) on the soft slab,
MuJoCo 4. Needs the organizers' model next to the repo (`../ctrl-hackathon-2026`).

```bash
.venv-mj4/bin/python -m sim.slab_lab.robot_pull                         # press-and-drag on top: grip 0.07-0.16
.venv-mj4/bin/python -m sim.slab_lab.robot_pull --pinch --thickness 0.058 --table-up 0.05 --table-front 0.15 \
    --edge 0.06 --back-off 0.11 --reach -0.035 --pull 0.08 --curl 1.2 --thumb-yaw 1.0       # edge pinch-pull: grip 0.68
```
- **Press-and-drag on top does not work** in this physics (and a flat palm slides on the real slab too): pressing
  harder also loads the slab onto the timber (mu 1.3), so friction to overcome grows as fast as the grip.
  Fingers 5 cm deep with a x4-x10 stiff arm still give grip <= 0.16.
- **Edge pinch-pull works**: thumbs under the overhanging near edge, fingers on top, squeeze, pull. The squeeze force
  is internal to the hand. Half-thickness slab (5.8 cm, fits the 8.5 cm jaw): hands 8.1 cm, slab 5.5 cm.
- Arm gains are Unitree's teleop values (kp 80 shoulders/elbow, 40 wrists): ~300-400 N/m at the hand, so 20 N of
  push-back holds the hand ~6 cm off target. Pressing and pulling use `--gain` / `--press-gain` multipliers (x4);
  whether the real robot allows that is unverified.
- Reach with both hands at a 20 cm standoff: inward -6..+14 cm, 0..13 cm above the rim.

## Pull in the real tray (29 Nov, pitch clips)
The slab lies a bit too far from the robot: far edge up on the far rim, near side down in the cavity. The G1 grips
the near edge the way the human demos do (booth_03 / booth_06: fingers hooked over the near top corner) and pulls it
towards itself; the far edge comes off the rim and the slab drops in. Clips in `assets/previews/slab_lab/`.

```bash
.venv-mj4/bin/python -m sim.slab_lab.tray_pull --thickness 0.116 --across-cm 7 --width-clearance 0.015 \
    --standoff 0.28 --tray-mu 0.3 --wool-mu 0.3 --hand-mu 2 --thumb-first --thumb-close 0.6 --curl 1.2 \
    --back-off 0.05 --h-offset 0.062 --reach -0.015 --pull 0.08 --gain 8 --lift-in-pull 0.02 --view top \
    --no-probe --video runs/videos/tray_far7.mp4          # slab moves 5.5 cm towards the robot and drops in
```
- TEST settings, not realistic: low tray / wool friction (0.3), hand friction 2, slab 1.5 cm narrower than the
  cavity (the flex vertex radius makes it collide 8 mm wider than modelled, so it could never drop in otherwise).
- Full batt (11.6 cm) only: with the half batt the near edge rests on the cavity floor 5.7 cm below the rim, out of
  reach of the palm-down hands (forearm meets the near rail). `tray_scoop.py` tried fingers-down; never seated.
- Most of the travel comes from the close (fingers hooking the corner drag it ~4 cm), the pull adds the rest.
- More than ~7 cm onto the far rim needs a second grip-and-pull stroke (not built).
- `--start-ready` starts the video with the hands already open in front of the edge.
- With the slab too close (near edge over the near rim, `--across-cm -9`) the same pinch pulls it out 4 cm; a push
  with the pinch grasp stalls (wrists twist around the gripped edge).

## Files
- `tray_pull.py`  real tray geometry + soft slab: edge measurement, pinch / claw / press-after, test friction flags.
- `tray_scoop.py` fingers-down scoop under the near edge (experiment, never seated).
- `rerun_pull.py` records a pull to rerun (`--tray` for the tray scene); `view.py` MuJoCo viewer at a grasp stage.
- `robot_pull.py`, `pull_sweep.py`  G1 pull primitives on the soft slab and a parallel parameter sweep.
- `sandwich.py`  model builder + tests (`bottle`, `droop`, `press_drag`), CLI `calibrate | grip | both`, `--sweep`.
- `fit.py`       random search over core/skin stiffness against the targets, parallel over CPU cores.
- `video.py`     renders the four tests.
- `bench.py`, `compare_hands.py`  earlier core-only experiments (explicit integrator), kept for reference.
