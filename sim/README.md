# MuJoCo simulation

Explore two measured wall trays and a separate insulation slab in MuJoCo.
The G1 can lift the flexible slab with both hands and set it into the empty tray.

Run these commands from the repository root.

## Contact-only carry and placement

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

Run `.venv/bin/python -m sim.check_slab` to compare the model with these experiments.
The overhang check lets the whole slab settle on a straight table edge under gravity,
then measures the free tip. A single effective bending rigidity of 1.15 N m² gives
tip drops of 2.1, 6.2 and 15.5 cm for the three overhangs. This underestimates the
shortest test by 1.4 cm.

The center indentation check uses a vertically guided 0.50 kg load with an assumed
5 × 5 cm flat base on one pad. Its base settles about 2.2 cm below the unloaded
nominal surface. The spring stiffness comes from the center bottle measurement.
Compression under other footprints and rebound speed still need independent tests.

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
