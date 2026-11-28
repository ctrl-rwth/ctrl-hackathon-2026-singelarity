# Insulation policies

## Right-hand press

From a calibrated hover pose, press a seated slab to a requested indentation of 8–18 mm, hold, then withdraw. This tests local contact and rebound.

Run one decision from the repo root with standard Python.

```bash
python3 -m policies.press --level 0 --depth-mm 0 --goal-mm 14
```

Supply the previous commanded level (initially 0), measured indentation in millimetres relative to the unloaded surface, and requested indentation. Every 120 ms the learned table chooses one step deeper, hold, or one step shallower on a calibrated right-arm path. Output includes the next level and seven joint position targets in radians. The sim interpolates to them in six 20 ms increments. The evaluation wrapper handles the 4.08 s press and hold phase, then retracts by one level per decision and waits 480 ms for recovery. [Hardware handoff](../robot/README.md)

Train or reproduce the comparison against keeping the hand at its ready pose.

```bash
.venv/bin/python -m sim.press train
.venv/bin/python -m sim.press evaluate
```

Training uses fitted Q iteration over measured changes in simulated indentation at each waypoint, with a reward for tracking the requested depth and a small cost for moving. The policy learns when to advance, hold or retreat. The arm path and withdrawal are prescribed. Training varies level-tray height by ±2 mm and slab mass across the measured range. Evaluation uses four other height/mass combinations and four fractional-millimetre goals. A pass requires right-hand contact and a tracking error of at most 3 mm at each of the last five samples, followed by hand separation and local residual indentation below 2 mm.

The checked-in table was retrained on 330 transitions with the higher slab-to-tray friction. It passed 16 of 16 held-out simulated trials with a worst hold error of 2.15 mm. Holding the ready pose passed 0 of 16. The test uses a fixed pelvis and level tray. Real-robot performance is unmeasured.

## Two-hand raised-edge policy

From the short end of a level tray, the G1 gets up to three two-handed attempts to seat a caught slab. At each decision it observes the overhang and maximum height above the rim in millimetres. Its action chooses a paired hand contact position, inward travel, wrist pitch and press depth from four predefined strokes. Inverse kinematics and position control execute the chosen stroke with the palms 26 cm apart. The hands then withdraw for one second.

From the repository root, after [installing mjlab and the organizers' robot model](../sim/README.md#evaluate-with-mjlab), replay the saved policy on a Mac, retrain it, or run a matched comparison.

```bash
.venv-mjlab/bin/mjpython -m sim.train_edge watch --offset-mm 30
.venv-mjlab/bin/python -m sim.train_edge train --workers 3
.venv-mjlab/bin/python -m sim.train_edge evaluate --workers 3
```

Training explores each stroke first at offsets of 10, 25 and 40 mm, then alternates strokes on unsuccessful attempts. Fitted Q iteration estimates returns for one, two or three remaining attempts. It interpolates between the three nearest measured states per action. The reward combines reductions in overhang and height with a bonus for sustained seating and costs for extra strokes or insufficient bimanual contact. The checkpoint includes the observed transitions and their fitted values. Inference uses only the two edge measurements and the remaining attempt count.

Evaluation uses separate initial offsets of 15, 30 and 36 mm. The scripted recovery and learned policy use the same fixture, contact thresholds and seating criterion in mjlab. The pelvis is fixed, the material parameters are held constant, and edge measurements come directly from the simulator. The policy assumes the tray is aligned with the robot.

The Mac CPU run fitted the policy from 32 stroke outcomes in 12 training rollouts. On all three held-out starts it chose the inner press twice, with both hands loaded during the episode. Each passed the one-second hands-off seating check. The scripted controller passed two of the three. All three tests produced the same learned sequence, so they demonstrate a repeatable two-stroke solution for this fixture. They leave state-dependent choice of contact location across different catches unverified.

| Held-out release offset | Height after first learned press | Learned seating | Scripted seating |
| --- | --- | --- | --- |
| 15 mm | 37.0 mm | Pass, 2 strokes | Fail, 3 strokes |
| 30 mm | 38.1 mm | Pass, 2 strokes | Pass, 3 strokes |
| 36 mm | 40.8 mm | Pass, 2 strokes | Pass, 3 strokes |

## Near-corner PPO

The [batched mjlab experiment](../sim/README.md#batched-corner-recovery-with-ppo) trains independent palm corrections on paired left- and right-corner catches. The actor takes a tensor of shape `(batch, 4, 66)`, ordered oldest observation first. For each frame, the inputs are five edge points with scaled rim-relative XYZ, visibility and age (25 values), fourteen joint angles, fourteen scaled joint velocities, two tray-relative palm positions (6), previous normalized palm command (6) and normalized stroke time (1). Arm and hand blocks are ordered robot-left first. Apply tanh to the network mean to recover its six normalized deterministic outputs. The simulator interpolates the resulting targets with joint limits. The physical sensor and controller adapters still need calibration.

The saved 5090 run uses the two-stroke controller. To evaluate the trained weights on the exact confirmation starts on a CUDA host, run from the repository root.

```bash
python -m sim.corner_ppo --checkpoint policies/corner-ppo/checkpoint.pt \
  --stroke sweep-tuck --worlds 48 --eval-bank policies/corner-ppo/confirmation-starts.npz \
  --output .build/recheck-corner-ppo
```

### RTX 5090 result

Across 50 fresh mirrored pairs (seed 499), changing from a right catch to a left catch shifted the requested lateral palm offsets left by 29.3 mm for the left hand and 35.0 mm for the right hand, averaged over the stroke. Swapping only the visual histories reversed those shifts to −37.1 and −30.8 mm. With correct vision, the corresponding **measured, load-weighted contact locations** changed by +24.8 mm and −4.9 mm per hand. Combining both hands, the contact centre shifted −14.2 mm. The fixed stroke shifted −79.7 mm on exactly the same physical starts. The learned correction relative to that passive shift was +65.5 mm (95% paired bootstrap interval +43.3 to +88.4 mm).

All four controllers seated 0/100 after withdrawal. The agent learned to redistribute contact in response to its vision input. Seating remains open. The native starting states also had more than 1 N of upward rail support in the middle 80 cm of the tray in all 100 cases. These are compound jams with a dominant near corner. For the next curriculum, start with a single near-corner snag and the remaining edges already inside, then add long-edge jams.

One training seed, 48 parallel worlds, 80 PPO updates, 3,840 training episodes. The earlier single-sweep experiment scored 0/100 on its separate scouting bank. The final comparison includes 400 held-out rollouts, with all 100 starting corners reconfirmed in the GPU solver. Camera landmarks, missed detections and occlusion are emulated. These results apply to the fixed-pelvis simulation.

[Trained checkpoint](corner-ppo/checkpoint.pt) · [Per-trial measurements](corner-ppo/evaluation.csv) · [Paired contact plot](corner-ppo/paired-contacts.png) · [First held-out pair replay](../assets/previews/g1-corner-ppo.gif)

## Palm contact, pressing and repositioning

Each task has its own six-output PPO checkpoint under `palm-ppo/`. The runs use
the DFQ hand-base meshes for pressing and record external loads on each thumb,
the remaining fingers, and the wooden fixture. The learned outputs adjust a
nominal stroke. The press results apply to a fixed G1 pelvis and a simulated
camera. The horizontal tasks take place on a flat backing surface.

[Per-task results](palm-ppo/summary.csv) · [Simulation and scoring](../sim/README.md#palm-contact-curriculum-on-mjlab) · [Joint and hand specifications](../notes/g1-sim2real.md#g1-arm-and-dfq-hand-loads-for-pressing)

To replay the held-out shallow press and the confirmed light contact on a Mac
with the repo's mjlab environment and imageio-ffmpeg installed, run:

```bash
.venv-mjlab/bin/python -m sim.palm_replay policies/palm-ppo/seat-firm .build/press.mp4
.venv-mjlab/bin/python -m sim.palm_replay policies/palm-ppo/touch-confirm .build/touch.mp4 --case 1
```

To evaluate a saved actor on a new bank of starts, choose a fresh output
directory and seed:

```bash
python -m sim.palm_curriculum --task touch --worlds 24 --cases 48 --seed 410 \
  --checkpoint policies/palm-ppo/touch/checkpoint.pt --model-dir /path/to/inspire-hand-dfq \
  --output .build/touch-410
```

### RTX 5090 results

The six actors trained for 2,400 simulated episodes in total, using 24
parallel worlds. Each experiment used seed 91 and a disjoint held-out bank
(seed 1091). The frozen touch actor also ran on 48 fresh starts (seed 1409).
Each row below uses the same evaluation starts for all three controllers.

| Task | Cases | Wait, task outcome | Nominal stroke, task outcome | PPO, task outcome | PPO, full contact check |
| --- | ---: | ---: | ---: | ---: | ---: |
| Light touch and release | 24 | 0 | 0 | 5 | 5 |
| Frozen light touch, second bank | 48 | 0 | 0 | 13 | 13 |
| Seat, initial fixture | 24 | 19 | 24 | 24 | 0 |
| Seat, firmer fixture | 48 | 0 | 11 | 12 | 0 |
| Sideways alignment | 24 | 0 | 0 | 0 | 0 |
| Pull toward the robot | 24 | 0 | 0 | 0 | 0 |
| Push away | 24 | 0 | 0 | 0 | 0 |

On the firmer seating fixture, twelve trials stayed seated after withdrawal.
None passed the full contact check. Across the 48 PPO trials, median peak
left/right hand-base loads were 4.0/4.0 N and median other-finger loads
were 2.5/2.6 N. Both thumbs registered zero across this evaluation. Median
final horizontal alignment errors were 25.7 mm sideways, 32.1 mm pulling and
24.8 mm pushing; the goal was 8 mm. The matched waiting median was 25.3 mm.

The experiment uses mjlab 1.6.1, MuJoCo and MuJoCo Warp 3.11.0, Warp 1.19.0
and PyTorch 2.15.0. Training used 16 updates for each horizontal task and
the initial seating fixture, 24 for the firmer fixture and 12 for light touch.
The nominal horizontal baseline runs the same vertical stroke with zero
learned correction. All checkpoints are experimental.

[Confirmed light-contact example, case 1](../assets/previews/g1-palm-ppo-touch.mp4) · [Seated slab with finger contact, case 0](../assets/previews/g1-palm-ppo-press.mp4)
