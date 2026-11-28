# MuJoCo simulation

Explore two measured wall trays and a separate insulation slab in MuJoCo.
The G1 grasps the flexible slab with two hands. The recovery benchmark tests how it behaves when a short edge catches on the tray rim.

Run these commands from the repository root.

## Raised-edge recovery

The fixed G1 faces the short end of a level tray. The slab settles under gravity with the near end on the rail and the far end on the backing. Both palms approach 26 cm apart. Three scripted baselines share each start: wait, press straight down, or sweep 9 cm inward and press. We sum the normal contact forces on each hand separately. For an active maneuver to pass, all selected hands must exert at least 1 N simultaneously for a total of at least 0.1 seconds, and the whole slab must stay seated without robot contact for the final second. Sampling is at 100 Hz.

```bash
.venv/bin/mjpython -m sim.raised_edge --watch recover
.venv/bin/python -m sim.raised_edge
.venv/bin/python -m sim.raised_edge --aim-shift-mm 25
```

Press **R** to replay. Use `--hands 1` for the earlier right-hand diagnostic. With the legacy material (use `--material legacy` to reproduce these results), none of the three baselines seated the slab across the five release offsets. In the nominal 25 mm sweep, the hands carried load together for 1.76 s. The edge was still 110 mm above the rim after withdrawal. In `recover` mode the controller checks seating after withdrawal. If it fails, it changes wrist pitch for a sustained two-handed tuck, then tries a short finishing press if needed. This hand-coded controller seated 4 of the 5 starts in native MuJoCo 3.2.7. For the 25 mm release, successive post-release heights were 110, 38 and 0 mm. The largest offset failed the full one-second seating check. These are deterministic fixed-pelvis trials assessed with simulator state. For the trained one-hand press and two-hand raised-edge controllers, see the [policy guide](../policies/README.md).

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
slab uses 13 hinged sections and three spring-loaded surface pads per section.
A textured skin follows the sections and pads. This approximates lengthwise bending
and local indentation. Widthwise bending, tearing and robot finger grips are outside
this model. Use `--rigid` to run the original solid slab. The slab body uses the mean of two weighed slabs (1.440 kg and
1.515 kg), giving a simulation mass of 1.4775 kg. Frame densities and friction
are estimates.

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

Run `.venv/bin/python -m sim.check_slab --material legacy` to reproduce the original material comparison below.
The overhang check lets the whole slab settle on a straight table edge under gravity,
then measures the free tip. A single effective bending rigidity of 1.15 N m² gives
tip drops of 2.1, 6.1 and 14.8 cm for the three overhangs. This underestimates the
shortest test by 1.4 cm.

The center indentation check uses a vertically guided 0.50 kg load with an assumed
5 × 5 cm flat base on one pad. Its base settles about 2.2 cm below the unloaded
nominal surface. The spring stiffness comes from the center bottle measurement.
Bending rigidity stays at 1.15 N m². Hinge damping was raised from 0.08 to 2.25 N m s/rad after the team observed excessive spring-back. The free-rebound check fixes the centre of the slab in zero gravity and releases a 134 mm tip deflection. Peak travel past flat fell from 110 mm to 0.5 mm. This isolates bending from wood friction. The coefficient is provisional. Physical recovery time, permanent creasing, and compression under other footprints still need measurement.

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

## Terra direct joint control

Run a closed-loop vision experiment on the raised-edge fixture. At each decision
the local Codex CLI sends one 640 × 480 RGB image and arm telemetry to
`gpt-6.1-terra` using the current ChatGPT login. The image comes from a fixed
external camera looking across the near rim. On hardware this would require a
camera in a comparable position. The telemetry contains encoder positions and
velocities, previous joint targets, joint limits, and palm positions and
Jacobians computed from robot kinematics in the pelvis frame.

From the worktree root, with [the simulation dependencies installed](#measured-tray-scene)
and the organizers' robot model available, run a matched pair:

```bash
codex login status
python -m sim.terra_control --controller hold --material legacy --steps 6
python -m sim.terra_control --controller terra --material legacy --steps 6
```

Use the Python interpreter from the simulation environment. If the CLI needs
authentication, run `codex login` and select ChatGPT. The local CLI handles
the credentials. Model access depends on the signed-in account. This follows
the subscription-based CLI approach in [PostTrainBench](https://github.com/aisa-group/posttrainbench#subscription-based-agents-non-api).

The fixture starts in the existing two-hand hover with a slab edge caught on
the near rail. Terra chooses seven position increments per arm in radians.
Each increment is limited to ±0.18 rad and the resulting target is clipped to
the joint and actuator ranges. The position servos interpolate for 0.36 s and
hold for 0.14 s per decision. Fingers, torso reference and base stay fixed.
The sim pauses during inference. Invalid replies or a model timeout end the
trial before that command reaches the servos.

Each run prints its own directory under `.build/terra/`. It contains the
camera frames, observations, requested increments, applied targets, inference
times, and the final evaluation. The evaluator measures overhang, height above
the rim, simultaneous loading of both hands, and whether the entire slab stays
seated without robot contact for the final simulated second. The model receives
only the color frame and robot telemetry. Use `--offset-mm` to repeat at other
starts with the same setting for both controllers.

In the first live six-decision trial at a 25 mm release offset, Terra reduced
overhang from 22.4 to 0.4 mm and both hands carried load together for 2.17
simulated seconds. The edge finished 109.9 mm above the rim and failed the
hands-off seating check. Holding the initial pose finished at 21.4 mm overhang
and 116.7 mm above the rim. Each subscription query took 4.65–5.15 wall-clock
seconds. These figures describe one matched start.

[Watch Terra's 50-decision trial from two angles](../assets/previews/terra-50-decision-tuck.mp4).
On the same 25 mm start, the edge slipped below the rim around 10.5 s. Terra
later touched the seated slab again and finally lifted both hands clear for
3.34 s. Final overhang and protrusion were both zero and the full slab passed
the one-second hands-off seating check. Holding the initial pose for the same
26 simulated seconds left the edge 115 mm above the rim. This is one trial
with the one-piece deformable batt. A timed-out query at decision 24 was
retried after reproducing the first 23 camera frames and arm readings.

### Where the hands carried load

In the 50-decision replay, **neither palm carried any slab load**. The left
and right thumbs reached 30.7 and 41.4 N respectively and accounted for about
98% of the hand-to-slab normal impulse. Terra commanded only the arms. The
thumb references stayed at zero while contact deflected the simulated thumb
joints. The distal left thumb flexed up to 31.5°.

Replaying the same arm targets with the organizers' original position-servo
gains on the same fixture left the slab 109.9 mm above the rim. The right
thumb peaked at 54.3 N. Both sets of gains are simulation estimates. The
fixture also fixes the pelvis and applies bias compensation to the robot
joint degrees of freedom. The bottle indentation measurement constrains one
local compression case, while thumb contact and large edge loads still need
calibration.

Terra run reports now include peak normal load and integrated normal load
for each hand's palm link, thumb links and remaining fingers at 100 Hz.
These sum contact-normal magnitudes on the slab. A wrist sensor would measure
a resultant wrench. Evaluate the contact distribution alongside seating when
selecting a motion for a broad palm press.

## Firmer insulation for the Terra trials

The default Terra and interactive tray fixtures use the `firm` profile. It
keeps the small-load bending and compression springs. Local thickness travel
enters a stiff stop at 22 mm, and each lengthwise hinge enters a stiff stop
at 7°. Both limits and the damping under rapid loading are provisional.
`--material legacy` reproduces the earlier Terra videos. The whole batt still
bends and compresses as one piece.

| Test | Original | Firmer | Rig measurement |
|---|---:|---:|---:|
| 30 cm overhang, tip drop | 20.8 mm | 20.8 mm | 35 mm |
| 40 cm overhang, tip drop | 61.0 mm | 61.0 mm | 70 mm |
| 50 cm overhang, tip drop | 147.6 mm | 146.4 mm | 150 mm |
| 500 g load, local indentation | 22.1 mm | 22.1 mm | 20 mm |
| 2 kg load, same assumed footprint | 47.0 mm | 29.8 mm | Unmeasured |

Run `python -m sim.check_slab --material firm` and repeat with `legacy`.
The original 50-command successful tuck was replayed open-loop on both
materials. Peak local bend fell from 12.9° to 7.6° and deepest pad compression
from 27.7 mm to 23.0 mm. With the firmer batt the edge ended 110.5 mm above
the rim. [Matched side-view replay](../assets/previews/terra-material-comparison.mp4)

## Practice with direct sensor input and saved memory

Terra sees the fixed RGB camera, the two arms' encoder angles and velocities,
and six driven finger angles per hand. From the second decision onward it
also sees the preceding image and its previous requested joint targets. It
selects 14 absolute arm-joint targets in radians. The simulator interpolates
and limits the targets, and keeps the fingers' open references fixed. MuJoCo
contact labels and loads go only to the evaluator and the replay. The
[robot reference used in every call](terra_robot_reference.md) describes the
organizers' fixture and the Unitree and Inspire interfaces.

From the worktree root:

```bash
python -m sim.terra_practice --practice-episodes 4 --practice-steps 12 --steps 50
python -m sim.terra_practice --practice-episodes 0 --memory PATH/TO/memory.md --steps 50
python -m sim.terra_replay PATH/TO/evaluation
```

Install FFmpeg or pass its executable path with `--ffmpeg` to render the MP4.
The replay checks the logged observations, final seating and contact scores.
Each practice episode resets the sim, runs a focused movement exercise, then
gives Terra a numbered camera contact sheet and the applied commands and
encoders. Its cumulative written notes carry into the next episode. The
evaluation starts in a fresh scene with those notes frozen. The [saved four-episode memory](../notes/terra-practice-memory.md) can be supplied with `--memory`. The session
directory contains each intermediate memory and the raw sensor/action trace.
Increasing `--practice-episodes` repeats the four exercises. Omit
`--memory` and set `--practice-episodes 0` for an empty-memory comparison.

The `broad_palm_seat` score requires a hands-off seat, at least 0.10 s with
both palms carrying at least 1 N apiece, and more than half of each hand's
slab-contact normal impulse through its palm. These are task-quality criteria.
The force needed to damage the physical thumb depends on the point and
direction of application, posture and linkage. A supplier lists 6 N of
active thumb grip for the RH56DFQ-2L/2R. We found no verified external
thumb-bending load rating for our setup. [DFQ part specifications](https://stokesrobotics.com/repair-parts/inspire-dfq-dexterous-hand-for-h2/)

During the explicit palm-prompt trial with the earlier kinematic inputs, the
peak simulated external slab-contact moment about the proximal thumb yaw
axis was 1.23 N·m on the left and 1.33 N·m on the right. These estimates
include the contact lever arms and tangential forces. The joint actuator
clamp of ±1 N·m in the organizer model limits motor effort. Passive joint
constraints can carry additional load. The model has no linkage damage or
overload release. [Palm and thumb force replay](../assets/previews/terra-broad-palms.mp4)

### Recorded 50-decision trials

All three direct joint trials used the same initial offset. Each row is one
rollout. Peak forces below are simulated slab-contact normals in newtons,
listed left/right. The four non-thumb fingers are summed per hand at each
physics step before taking the peak.

| Material and practice memory | Palms | Thumbs | Other fingers | Hands off for 1 s with slab seated |
| --- | --- | --- | --- | --- |
| Legacy, empty | 0 / 0 | 0 / 0 | 69.1 / 68.7 | No |
| Legacy, four episodes | 0 / 0 | 5.3 / 3.6 | 30.1 / 29.9 | No |
| Firm, same four episodes | 0 / 0 | 0 / 0 | 65.3 / 65.4 | Yes |

The firm run finished with zero overhang and zero height above the rim.
Its other fingers delivered 113.1 and 112.9 N·s of normal impulse. It
failed the two-palm criterion. These three trials leave the independent
effect of practice on the firm material unknown. [Verified side-view replay](../assets/previews/terra-calibrated-firm.mp4)

### RoboCurve control interfaces

The Inspect Robots observation builder puts measured state beside held
setpoints so an agent can see tracking error. A published YAM run shows a
top camera, two wrist views, joint effort and measured angles. The standard
agent requests a motion and the backend generates and checks intermediate
commands. [Agent implementation](https://github.com/robocurve/inspect-robots/blob/772019598e42ccc7921a043dee3a2ea2692020ea/plugins/inspect-robots-agent/src/inspect_robots_agent/policy.py) · [YAM robot adapter](https://github.com/robocurve/inspect-robots-yam) · [Annotated real-robot run](https://openai.robocurve.org/gpt-6-astra/runs/transcripts/rig-3_198ac66c)

On the bottle task, RoboCurve tested a version that could issue several
moves per turn using tools originally written by Codex. With the same
200-call allowance it stood all three bottles in 10/10 trials, compared
with 5/10 using the standard interface. Multiple changes were tested
together. [RoboCurve's controlled comparison](https://robocurve.org/blog/codex-vs-inspect-robots/)

For a G1 comparison, keep the existing single-target baseline and test
short, interruptible sequences of absolute joint targets. Expose the applied
setpoint, encoder readback and tracking error, including how much the rate
limiter changed the request. Use fresh observations during contact. Compare
on the same tray starts with equal simulated motion time and model-call
budgets. Add effort or extra camera views only if the physical setup can
supply them. Reserve anatomical contact loads for scoring.

## Terra coding agent with Inspect Robots

The remote runs a persistent Terra coding session for each episode. It sees
front and side RGB, arm and hand encoders, applied arm targets, tracking
error and palm kinematics computed from the robot model. It can write
Python motion helpers and run them repeatedly. The remote accepts one to
four 14-angle waypoints per command. Each waypoint gets the same half-second
slew and hold as the direct-joint baseline. Inspect Robots clamps joint
bounds and discards queued waypoints when encoder tracking error exceeds
0.09 rad after a move. This threshold prompts another observation. It is
an experimental tuning parameter.

The practice agent saves its helpers in `skills.py` and observations in
`memory.md`. A fresh test session receives those two files in a new
workspace after the fixture resets. The agent can adapt its movements
during the test. The force measurements and seat check belong to the
evaluator. At the end the evaluator holds the final arm command for one
second and checks the slab position and hand clearance.

From the repository root, with Codex signed in and the organizers' robot
model available locally:

```bash
uv pip install -r sim/requirements-inspect.txt
.venv/bin/python -m sim.terra_inspect --practice-episodes 1 --practice-steps 16 --steps 50
.venv/bin/python -m sim.terra_replay PATH/TO/test --ffmpeg PATH/TO/ffmpeg
```

The command prints the run directory. Each episode contains a native Inspect
evaluation log, the original joint targets and encoders in `steps.jsonl`,
the coding agent's transcript, and the measured outcome. Use
`--practice-episodes 0 --skills-from PATH/TO/practice` to reuse a prior
session. Repeated practice cycles through 18, 37, 14 and 32 mm initial
offsets. The default test starts at 25 mm. Model inference uses the
existing local Codex subscription. [Inspect Robots](https://github.com/robocurve/inspect-robots)

### First coding-agent transfer

Terra practiced for 15 moves at 18 mm, wrote a damped least-squares helper
for moving each palm, and saved notes about the slab springing back. In a
fresh 25 mm test it imported that helper, chose 21 single-waypoint moves
out of 50 available, then called finish. The edge ended flush with the rim
and remained seated with the robot clear for the final second.

| 25 mm firm-slab trial | Moves used | Hands-off seat | Both palms ≥ 1 N together | Peak thumb load, left / right |
| --- | ---: | --- | ---: | ---: |
| Previous direct-joint controller | 50 | Yes | 0.00 s | 0 / 0 N |
| Inspect Robots coding agent | 21 | Yes | 0.38 s | 176.2 / 186.6 N |

The direct-joint baseline loaded the four non-thumb fingers. On the coding
agent's trial, thumbs carried 97.9% of total hand-to-slab normal impulse,
palms 0.9%, and the four other fingers 1.2%. Palm peaks reached 12.5 N on
the left and 2.6 N on the right. Both trials missed the broad-palm score.
These are simulated external contact loads. This single pair of trials also
differs in cameras, kinematic feedback and prior practice.

[Verified replay](../assets/previews/terra-inspect-test.mp4) ·
[Practice helper and notes](../policies/terra-remote/practice) ·
[Test targets, encoder trace and score](../policies/terra-remote/test)
