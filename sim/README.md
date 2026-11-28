# MuJoCo simulation

Explore two measured wall trays and a separate insulation slab in MuJoCo.
The G1 grasps the flexible slab with two hands. The recovery benchmark tests how it behaves when a short edge catches on the tray rim.

Run these commands from the repository root.

## Start with an aligned two-hand press

In the first task the slab already lines up with the tray. The far end rests on
the backing and the near end sits slightly high between the side walls. Both
hands descend, press, and lift. The benchmark compares a scripted vertical stroke
with waiting from the same pose. A pass requires the whole slab to stay seated
with the hands clear throughout the last second. The active stroke must also load
both hands together for at least 0.1 s.

```bash
.venv/bin/mjpython -m sim.aligned_press --watch press
.venv/bin/python -m sim.aligned_press
```

With an initial 20 mm rise, the slab settled to 18.5 mm above the rim before
the stroke. Waiting left it 6.8 mm high after seven seconds. Pressing seated it
and left it 0.2 mm high. The 12 mm start also seated under gravity. The 28 mm
start missed the full hold criterion with the scripted press. This fixture
uses a provisional 2.1 mm soft contact margin at the two outer sides of the
near end to approximate fibres contacting the timber across the proxy clearance.

Use the 20 mm start for the first learned skill and compare it against both
baselines. For later skills, score horizontal alignment independently of seating.
Test sideways alignment, pulling toward the robot, and pushing away from it with
separate starts and results. Then combine repositioning with the downward press.
Corner recovery is a later difficulty level.

## Raised-edge recovery

The fixed G1 faces the short end of a level tray. The slab settles under gravity with the near end on the rail and the far end on the backing. Both palms approach 26 cm apart. Three scripted baselines share each start: wait, press straight down, or sweep 9 cm inward and press. We sum the normal contact forces on each hand separately. For an active maneuver to pass, all selected hands must exert at least 1 N simultaneously for a total of at least 0.1 seconds, and the whole slab must stay seated without robot contact for the final second. Sampling is at 100 Hz.

```bash
.venv/bin/mjpython -m sim.raised_edge --watch recover
.venv/bin/python -m sim.raised_edge
.venv/bin/python -m sim.raised_edge --aim-shift-mm 25
```

Press **R** to replay. Use `--hands 1` for the earlier right-hand diagnostic. With the revised friction and bend damping, none of the three baselines seated the slab across the five release offsets. In the nominal 25 mm sweep, the hands carried load together for 1.76 s. The edge was still 110 mm above the rim after withdrawal. In `recover` mode the controller checks seating after withdrawal. If it fails, it changes wrist pitch for a sustained two-handed tuck, then tries a short finishing press if needed. This hand-coded controller seated 4 of the 5 starts in native MuJoCo 3.2.7. For the 25 mm release, successive post-release heights were 110, 38 and 0 mm. The largest offset failed the full one-second seating check. These are deterministic fixed-pelvis trials assessed with simulator state. For the trained one-hand press and two-hand raised-edge controllers, see the [policy guide](../policies/README.md).

![Two-hand sweep, tuck and finishing press with left and right hand contact forces](../assets/previews/g1-raised-edge.gif)

The provisional slab-to-wood sliding friction coefficient is **1.4**, raised from 0.8 following observation at the rig. The coefficient applies to the OSB backing and four timber rails on both trays. Use `--slab-tray-friction 0.8` in the benchmark or panel viewer to compare. Both the flexible and rigid slabs use the contact override. Finger-to-slab contact retains its own parameters. The [hardware measurement notes](../notes/g1-sim2real.md) describe a free-slide test to calibrate this estimate.

### Evaluate with mjlab

Install the alternative physics backend in a separate environment. From the repository root:

```bash
uv venv --python 3.12 .venv-mjlab
uv pip install --python .venv-mjlab/bin/python -r sim/requirements-mjlab.txt
.venv-mjlab/bin/python -m sim.mjlab_edge --device cpu --ticks 155
.venv-mjlab/bin/python -m sim.mjlab_edge --device cpu --action recover
```

The adapter uses mjlab Simulation and MuJoCo Warp for every physics step. Both engines use the same two-hand controller, fixture, and release check. This single-world evaluator reads contacts back to the CPU for scoring. It provides a reference for Juell's training environment. On a CUDA machine, select `--device cuda:0`. Upstream supports Mac CPU evaluation and recommends Linux with an NVIDIA GPU for training. [mjlab installation guide](https://mujocolab.github.io/mjlab/v1.6.0/source/installation.html)

In the 25 mm case, mjlab 1.6.1 on the Mac CPU reported post-release heights of 110, 95 and 2.1 mm. The slab failed the seating check after the last press. Native MuJoCo passed the same case. Both runs used the same scripted actions and feedback rules.

## Contact-only carry and placement

The replay below was recorded with the earlier material model. Under the higher wood friction and revised bend damping, the pickup alone still passes, but the contact-only carry fails its exclusive hand-support check at 5.55 s. The assisted transfer also fails its rim-clearance check. The headless commands report these failures.

```bash
.venv/bin/mjpython -m sim.g1_transfer
.venv/bin/python -m sim.g1_transfer --headless
```

![G1 lifting, carrying, and seating the flexible slab](../assets/previews/g1-contact-transfer.gif)

The left hand supports the slab and the right hand presses down. The G1 turns
180° with its pelvis fixed. As it approaches the empty tray, it uses the simulated
poses of the tray and slab to correct the horizontal position and heading. It
lowers both hands, slides the supporting hand out, and opens and raises the upper
hand. Press **R** in the viewer to repeat the run.

During the turn the headless check requires opposing hand forces, finger contact
on both hands and clearance above the rims. During the last second it checks that
the tray alone supports the slab, all 13 sections are inside, and the bottom of
each section is within 2 mm of the backing. This motion is tuned for the two
level trays in the demo. Small tray shifts can leave an edge caught on a rail.

## Contact-only pickup

Run this trial on the Mac to see the fingers from the side. Press **R** to replay.
The headless command runs the same physics and checks the grip.

![Side view of the G1 closing both hands and lifting the insulation](../assets/previews/g1-contact-pickup.gif)

```bash
.venv/bin/mjpython -m sim.g1_pickup
.venv/bin/python -m sim.g1_pickup --headless
```

Two timber rests present the stock slab 10.2 cm above the source tray rim,
leaving room for the G1 to slide its left hand underneath. Its right hand closes
from above. The simulated fingers and palms transmit the load through contact and
friction. This scene contains no hand-to-slab attachment or slab handle. It uses
the same slab dimensions, mass and bending model as the tray scene.

The trial ends holding the slab. During the final 2.5 seconds, the check requires
finger contact on each hand, opposing vertical forces, at least 10 cm of center
lift and no load-bearing contact with any other object or robot link. The two
rests are a staging assumption. Picking a slab that sits flush in a full tray
would require a different way to get underneath it.

## G1 assisted transfer

From the team repo on macOS, run the demo with the Python environment described below.

```bash
.venv/bin/mjpython -m sim.g1_transfer --assisted
.venv/bin/python -m sim.g1_transfer --assisted --headless
```

The viewer plays the transfer once. Press **R** to replay. Both commands use the organizers'
`insulate-the-wall/inspire-hand-dfq` model. Pass `--model-dir /path/to/inspire-hand-dfq`
if the organizers' checkout is elsewhere.

For this trial the two level trays sit on separate stands, with their centers 1.06 m
apart and both rims 79.8 cm above the floor. The G1 stands between them with its pelvis
fixed. It reaches from above, closes both hands and activates one temporary grip
constraint per hand after both hands contact the insulation. The arms lift the flexible
slab, the waist turns 180 degrees, and the wrists level and center the slab using its
simulated pose. The robot releases both constraints, opens its hands and withdraws.

The headless check requires clearance throughout the turn, contact with the destination
backing after release, and all slab sections seated inside the cavity. The assisted
grip represents the fingers catching the fibers. Finger retention, slip and standing
balance still need physical validation. The robot uses simulation-specific servo gains
and gravity compensation, with collisions against the scene and self-collision disabled.

## Measured tray scene

```bash
uv venv --python 3.12
uv pip install -r sim/requirements.txt
.venv/bin/mjpython -m sim.panel_scene
```

This scene is self-contained and does not need the organizers' robot assets.
Each tray is a rigid body with a free joint. The insulation bends along its
length and compresses locally through its thickness. Held mode allows placement and tilt adjustments; free mode lets gravity
and contacts determine how the object settles. The stand is an approximate fixture.

| Measurement | Value |
| --- | --- |
| Tray outer length × width | 131 × 61.75 cm |
| Cavity length × width | 121 × 51.75 cm |
| Rim width | 5 cm |
| Cavity depth | 11.6 cm |
| Total tray depth | 12.8 cm |
| Starting top-rim height above floor | 79.8 cm |

Backing thickness is inferred as 1.2 cm from the two depth measurements. All assets
use metres, with X along the tray length, Y across its width, and Z upwards.
The tray body's origin is at the centre of its outer bounding box. Position and
orientation can change independently of these measured dimensions.

Click the viewer first:

| Key | Action |
| --- | --- |
| 1 / 2 / 3 | Select tray 1 / tray 2 / insulation slab |
| W / S, A / D, Q / E | Move selected object along X, Y, Z by 2 cm |
| Arrow keys | Tilt selected object by 3 degrees |
| Z / X | Rotate selected object around vertical axis |
| H | Toggle held / free |
| R | Reset all objects |
| Space | Pause / resume |

Movement automatically holds a free object at its current pose before moving it.
Press **3**, then tap **Q** several times to lift the slab by its center and see
both ends droop. Press **H** to release it. Lift objects clear of the tray before tilting. A held object can push
against other objects; held mode represents an external positioning fixture.

```bash
.venv/bin/mjpython -m sim.panel_scene --rim-height 0.798
.venv/bin/python -m sim.panel_scene --headless
```

Meshes, textures, and dimensions are in [`assets/panels`](../assets/panels).
The geometry follows the supplied measurements. Surface textures are projected
from the reference photographs; the insulation's small surface ripples are
illustrative. Two native photogrammetry previews recovered partial surfaces only,
so those scans were not used as complete tray meshes.

Separate box collision shapes represent the backing and four rails, preserving
the cavity opening. Visual meshes are excluded from collision calculations.
The team confirmed that the insulation slab measures 121 × 51.75 × 11.6 cm, matching
the cavity length, width and depth. The collision geometry has 2 mm horizontal clearance per side. The
slab has three parallel strips with 13 hinged sections each. Adjacent strips resist
differences in bending, so one corner can move while the opposite side stays supported.
Each section carries three compressible surface cells. The textured skin follows
all 117 cells. The model uses the mean of the two weighed slabs (1.440 and 1.515 kg),
giving a total mass of 1.4775 kg. Frame density and contact friction are estimates.
Use `--rigid` for a solid slab. Archived corner start banks and replays without
a material version use the original full-width sections.

The team recorded the following bending measurements. We interpret the first
distance as the length hanging over the edge and the second as the vertical drop
at the free tip. The notes do not identify which slab or spot each pair came from.

| Overhang (cm) | Drop (cm) |
| ---: | ---: |
| 30 | 3.5 |
| 40 | 7 |
| 50 | 15 |

In a separate indentation test, the team placed a bottle containing 500 g of water
near the edge and then in the center. At the center the team reported about 2 cm
of indentation. At the edge the bottle sank 2 cm below the wooden rim. If the
reading refers to the bottle base and the unloaded surface was flush with the
rim at that spot, the remaining local thickness was about 9.6 cm. The total
bottle mass and contact footprint are still unknown.

Run `.venv/bin/python -m sim.check_slab` to compare the model with these experiments.
The overhang check lets the whole slab settle on a straight table edge under gravity,
then measures the free tip. A single effective bending rigidity of 1.15 N m² gives
tip drops of about 2.0, 6.0 and 14.3 cm. The largest discrepancy is 1.5 cm at the shortest overhang.

The center indentation check uses a guided 0.50 kg load with an assumed 5 × 5 cm
flat base. It settles about 2.1 cm below the nominal surface. The measured bottle
depth sets the surface spring stiffness. For a supported corner, run
`.venv/bin/python -m sim.slab_dent` to compare the materials under the same
12 N downward force. The revised material dents about 41 mm at the pressed spot
and less than 1 mm at a point 57 mm toward the center. About 13 mm of the dent
remains 0.4 s after release. The hard-load response and recovery time are model
predictions. Each cell returns to its resting thickness, so permanent compaction
would need a further material model and measurements.

[Watch the supported corner test](../assets/previews/slab-dent-comparison.mp4)
or [watch the G1 policy on the revised slab](../assets/previews/g1-corner-coupled-strips.mp4).

The [capture set](../assets/captures/README.md) includes the original scene photos and
selected frames from both videos. The [SAM 3D visual meshes](../assets/sam3d/README.md)
were reconstructed from individual masked video frames. Rebuild the measured
assets from this checkout:

```bash
.venv/bin/python tools/build_panel_assets.py --photos-dir assets/captures/photos
```

## G1 arm reach

## Run on macOS

Use Python 3.12 and the `mjpython` launcher for the interactive window:

```bash
uv venv --python 3.12
uv pip install -r sim/requirements.txt
.venv/bin/mjpython -m sim.reach_demo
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
.venv/bin/mjpython -m sim.reach_demo --target 0.40 0.25 1.05
.venv/bin/python -m sim.reach_demo --headless
```

The headless command simulates six seconds and exits successfully only when the
palm is within 1 cm, the state is finite, and MuJoCo reports no warnings.

## How it works

Damped least-squares inverse kinematics solves the seven left-arm joint angles
for the palm position. Position motors follow a smooth joint trajectory to that
pose, with gravity compensation. The pelvis stays fixed, as in the supplied model.
The target is a visual marker without collisions.

The single-arm target experiment controls palm position only. Some
targets are unreachable, and paths can intersect the robot. The estimated gains
and gravity compensation are for this simulation; this is not a hardware controller.

## Batched corner recovery with PPO

Generate physically checked mirrored catches on the native MuJoCo model. Separate seeds create disjoint training and evaluation banks. The order in each pair is robot-left, robot-right. The near rail and backing must support the slab while both hands are clear.

```bash
python -m sim.corner_starts .build/corner-train.npz --pairs 32 --seed 103
python -m sim.corner_starts .build/corner-test.npz --pairs 50 --seed 211
python -m sim.corner_ppo --worlds 32 --updates 30 --output .build/corner-ppo
python -m sim.corner_report .build/corner-ppo
```

Use the mjlab environment and pass `--model-dir` to model-loading commands if the organizer model is elsewhere. The synchronized batch resets after each complete stroke and release. A 10 Hz actor receives four recent packets of estimated near-edge positions, visibility and age, arm encoder readings, palm positions from kinematics, previous action and stroke phase. Five top-edge points simulate a calibrated RGB-D estimator with millimetre-scale noise, calibration bias, palm occlusion and dropped samples. Their noise parameters are provisional. Hardware still requires the actual timestamped tracker.

Six bounded outputs adjust both palms around a common stroke. Fixed-reference Jacobians map these translations to joint corrections. The critic also sees slab geometry cost and starting rail loads. Reward combines progress in fitting the slab inside the cavity, a small bonus for pushing toward the supported corner, and a terminal bonus for hands-off seating. The scorer checks full-footprint containment, backing support, bottom height, clearance from the robot and rim height every 20 ms across the final second. The pelvis is fixed and the tray is level.

Evaluation reuses each unseen start and sensor seed across four controllers. `fixed` applies the nominal stroke, `edge` uses visible edge asymmetry, `policy` uses the deterministic actor, and `swap` exchanges visual packets within each mirrored pair while preserving each robot's proprioception. CSV contact locations are sampled at 10 Hz and weighted by solver load. Positive lateral coordinates point to the robot's left. The report computes paired left-minus-right differences and the bootstrap interval across complete pairs. A passive contact shift also occurs with a fixed stroke. Inspect the change in commanded targets and the comparison with swapped vision before attributing a shift to learning.

For the longer two-stroke experiment, use the fresh confirmation bank and a new output directory.

```bash
python -m sim.corner_starts .build/corner-confirm.npz --pairs 50 --seed 499
python -m sim.corner_ppo --stroke sweep-tuck --worlds 48 --updates 80 \
  --eval-bank .build/corner-confirm.npz --output .build/corner-ppo-tuck
python -m sim.corner_report .build/corner-ppo-tuck
python -m sim.corner_replay .build/corner-ppo-tuck/replay-policy.npz
```

This variant adds a second nominal tucking stroke and rewards shifting the measured centre of hand load toward the supported corner while both palms have contact. The actor still chooses its six corrections from the same sensor inputs. The paired replay uses simulation states saved on the GPU for the first held-out pair. Render it on a machine with a graphics context.

## Palm contact curriculum on mjlab

Run each primitive independently. The seat task starts aligned, with one end
14–30 mm high before the one-second settling period. The horizontal tasks
start with a 16–40 mm offset on flat OSB. Their goal is to align both ends to
within 8 mm of their targets. The sideways task samples both signs. Pull starts
farther from the G1 and push starts closer. For the horizontal tasks the timber
rim is lowered to isolate sliding before combining it with insertion.

```bash
for task in touch seat-firm sideways pull push; do
  python -m sim.palm_curriculum --task "$task" --worlds 24 --updates 16 --cases 24 \
    --model-dir /path/to/inspire-hand-dfq --output ".build/palm-$task"
done
```

The firmer seating fixture extends the edge-contact geometry over the first two
sections and uses a shallower reference 10 cm farther inside the opening. The
touch task uses this supported start and asks for 0.1 s of simultaneous 1–5 N
hand-base contact followed by a full second of release. The two-palm touch score
also requires peak hand-base load below 5 N throughout the episode. This is an
experimental light-contact target. The mesh cannot distinguish which face of
the hand base made contact.

Each task trains its own PPO actor with six bounded Cartesian offsets around a
mirrored press. Inputs are four frames of the existing noisy, intermittently
visible slab landmarks, joint positions and velocities, palm positions,
previous actions and phase. The nominal stance is 15 cm closer than the corner
fixture. The application sends position targets and leaves gravity compensation
to the limited actuator dynamics. The pelvis remains fixed in simulation.

The evaluator replays an idle robot, the nominal vertical stroke, and the learned
policy from identical held-out states. It scores the last second hands-off and
also reports a stricter two-palm result. The stricter result requires at least
0.1 s with both palms carrying over 1 N and excludes detected digit, non-hand
body and robot-to-wood loads over 0.05 N. These are task-scoring thresholds.
The export records contact peaks and each arm joint's peak torque and duration
at or above 95% of its model effort limit. The arrays are ordered shoulder pitch,
roll and yaw, elbow, wrist roll, pitch and yaw, left arm first. A passing
simulation still needs hardware validation. [G1 and RH56DFQ load specifications](../notes/g1-sim2real.md#g1-arm-and-dfq-hand-loads-for-pressing)

## Pull from the filled tray across the shared seam

The G1 faces the middle of the empty tray’s long side. The two level trays touch
along their long rims. One batt is already fitted flush in the far tray. Its
base follows that tray and its top compresses. The loose batt starts lengthwise
along the seam, half over the installed batt and half over the empty tray.
Pulling toward the chest moves its center 30.875 cm into alignment. Friction
between the batts and bending across their width still need real measurements.

From the repository root, compare waiting with a scripted two-hand pull or open
the interactive Mac replay:

```bash
.venv/bin/python -m sim.seam_pull
.venv/bin/mjpython -m sim.seam_pull --watch pull
```

The mjlab task uses `--task seam-pull` with `sim.palm_curriculum`. It varies
the start by ±1 cm across the seam, checks support on both rims and the
installed batt, and tracks five visible-edge samples on the loose batt.
The hold score requires the whole batt to fit the near tray, contact its
backing and stay clear of the robot for the final second.

The seam task uses the `biaxial` slab model. Each lengthwise section has two
outer hinges for bending across the width. The other tasks retain their
existing slab models. Compare the measured overhangs and center dent, then
run the passive edge and drag checks with:

```bash
.venv/bin/python -m sim.check_slab --slab-model biaxial
.venv/bin/python -m sim.seam_physics
```

Use `--wood-friction` and `--batt-friction` with `sim.seam_pull` to vary the
loose slab’s contact with the wood and the installed batt. The defaults of
1.4 and 0.8 are provisional. The drag check reports the force at 5 mm of
center-of-mass travel during a 2 N/s horizontal force ramp.
