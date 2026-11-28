# Two-palm tuck on the G1

The default G1 tuck and tray viewer use the measured 1210 × 517.5 mm opening as the unloaded slab footprint. The thickness is 116 mm. In an aligned hands-off test starting 25 mm above the rim, the centre settled flush within five seconds. The recorded experiments below specify their original material profiles.

## Camera-guided tuck with flexible side edges

[Watch the two-angle replay](../../assets/previews/astra-flex-edge-tuck.mp4). The camera caption shows the median surface height above the rim at the left and right edges of the reachable end. The G1 leads with one hand, withdraws, then uses three overhead RGB-D readings to set the next palm heights. When the readings differ by more than 4 mm it commands the higher side 20 mm lower than the other hand. On a missing reading it uses equal heights. The controller assumes a fixed, surveyed tray and clean rendered images. Only the evaluator can inspect the underside and true contact forces.

| 27 mm start | First camera reading, left / right | Lower palm target | Worst final underside error | Peak leading thumb |
| --- | --- | --- | --- | --- |
| Left hand first | 54 / 80 mm | Right | 0.45 mm | 37.7 N |
| Right hand first | 85 / 61 mm | Left | 0.27 mm | 39.5 N |

Both starts passed one second seated with hands clear. Repeating each start with equal palm targets also passed, so these two cases establish that the camera steers the hands but give no evidence of a success-rate gain. At the last hand load the edge was still 9–10 mm proud. A shallower left-leading stroke (80 mm pelvis-relative height and 0.66 rad wrist roll) reduced peak thumb load to 7.5 N, but left a 2.44 mm underside error and missed the seating check. The recorded successful stroke is a simulation comparison. Allowable physical thumb loads remain unverified.

```sh
python -m sim.astra_operator --material flex-edge --inspect-edges left --offset-mm 27 --output .build/edge-left
python -m sim.terra_replay .build/edge-left --ffmpeg ffmpeg
```

[Left-first trace and report](flex-edge-left/) · [Right-first report](flex-edge-left/mirrored-right.json)

## Encoder-triggered follow-through

[Watch the two-angle replay](../../assets/previews/astra-follow-through.mp4). During the inward sweep the controller checks the two palm heights every half second using joint positions and fixed-base forward kinematics. If both palms are initially above 85 mm relative to the pelvis and then descend below that level, the G1 changes wrist pitch and follows the slab down with both palms farther inside the tray. Otherwise it finishes the sweep and withdraws. The controller uses a known tray pose. Simulator contact loads and slab geometry are used for evaluation.

At the nominal wood friction coefficient of 1.4, the previous and new controllers both passed the one-second hands-off seat on all 31 integer release offsets from 10 through 40 mm. The old sweep still had 7.9–14.3 mm above the rim at its last measured hand load. The new motion reached zero residual height on every start and held the final seat under both palms for 0.90–1.56 s before withdrawal. Both variants registered zero robot-to-frame and non-hand-to-slab loads. On the 27 mm run the new motion peaked at 58.9 and 57.2 N at the palms and 5.1 and 7.5 N at the thumbs.

At wood friction 1.1, both controllers left the edge caught on all three stress-test starts (18, 27 and 36 mm). At 1.7 both seated all three after unloading. These tests vary one contact coefficient on a single horizontal fixture. [Paired evaluation](follow-through-evaluation.jsonl)

Run `python -m sim.astra_operator --material fitted --offset-mm 27 --output .build/follow-demo` to reproduce the fitted-batt controller. Add `--sweep-only` for the previous fitted-batt motion. The 100 Hz evaluator counts uninterrupted time with the slab seated and at least 1 N on each palm, discarding this duration if seating is subsequently lost. Release height is the highest slab corner above the rim at the last sample with total hand load above 0.1 N.

## Earlier fitted-batt sweep

[Watch the revised 27 mm tuck](../../assets/previews/astra-fitted-tuck.mp4). The earlier operator lowers both palms onto the edge and moves them inward by 65 mm under load. With the fitted material and the old joint commands, the edge finishes 110 mm high. With the new motion it is 9 mm high at unloading and seats 0.19 s later. It passed on six more starting offsets (15, 20, 24, 30, 34 and 38 mm) in the same fixed fixture. [Evaluation by offset](fitted-evaluation.json).

The fitted model has 13 spring-loaded edge pads on each side. The unloaded fibre envelope extends 1 mm beyond each long rail, with 450 N/m of lateral stiffness per pad. These are provisional contact assumptions. Batts with the measured average mass still weigh 1.4775 kg.

## Earlier clearance model

[Watch the 27 mm replay](../../assets/previews/astra-palm-tuck.mp4). The near short edge starts 118 mm above the rim. Both open hands sweep forward, press, lift vertically and retract. After withdrawal, the slab rests inside the tray on its backing.

The operator chooses palm poses from two simulated camera views. Inverse kinematics converts each pose into seven absolute joint references per arm using the current joint positions and the fixed pelvis frame. The left arm mirrors the right. Practice can return contact and geometry diagnostics. The recorded test uses a frozen sequence of eight poses, with 36 half-second command slots and a final one-second hold. It assumes a known tray pose, gravity compensation and the simulator’s firm segmented slab model. Finger targets stay fixed. A moving robot or tilted tray would require additional localization and control.

## Operate and replay

From the repository root, use the Python environment and organizer G1 model described in the [simulator guide](../../sim/README.md). For interactive use, instantiate `Operator(27)` from `sim.astra_operator`. Call `op.look()` for the camera pair, and `op.go(x, z, roll, pitch, y=-0.13, slots=1)` to move. Positions use metres relative to the fixed pelvis and angles use radians. `op.finish()` holds the current targets for one second and scores the trial. Pass a new directory to the constructor to record encoder readings and applied targets.

```sh
python -m sim.astra_operator --material firm --offset-mm 27 --output .build/astra-demo
python -m sim.terra_replay .build/astra-demo --ffmpeg ffmpeg
```

Use `--material fitted` to try the fitted model and its revised controller.

## Contact and seating on the earlier model

An early stroke reached 256 N against the frame. Another avoided the frame but put 88 N through the wrists against the insulation. Shortening the sweep and changing the pitch cleared both contacts in the tested fixture.

The frozen motion passed the existing palm and hands-off seating criteria on 30 of 31 integer release offsets from 10 through 40 mm. Four offsets were used during development. On the remaining 27 it passed 26. At 12 mm, the edge finished inside the rim but missed the continuous one-second seating criterion. All offsets used one tray pose and the same material. The simulator sampled peaks every 2 ms and estimated impulse every 10 ms.

On the filmed run both palms loaded together for 7.30 s. Left and right peak palm loads were 43.0 and 42.1 N, thumb peaks were 2.9 and 5.1 N, and the other fingers peaked at 15.6 N per hand. Palms carried 86.5% and 82.7% of their respective hand impulses. These are simulated normal forces. Physical joint torques and allowable thumb loads still need validation.

[Scores by offset](evaluation.json) · [Recorded loads](test-27/result.json) · [Encoder and command trace](test-27/steps.jsonl)

## Friction practice gym

Run `python -m sim.friction_gym --split practice --skill pulse` from the repository root. The output is one JSON record per case. Use `--skill idle` to see what gravity does from the same start, or `--skill sweep` for a continuous press. The exact-fit slab, horizontal tray, OSB backing and hand friction stay fixed. Only the timber contact coefficient and starting offset vary. A failed staging check is reported separately.

For interactive practice, build the model with `tc.build(tc.model_directory(None), encoders=True, material="exact-fit")`, then call `start_case(model, mu, offset)` from `sim.friction_gym`. Use `op.look()` for the camera view, `SensorPolicy.read(op.sim)` from `sim.terra_practice` for encoders, and `op.go(x, z, roll, pitch, left_z=..., slots=...)` for a palm command in pelvis coordinates. The operator converts the pose to bounded arm joint targets. Use only camera and encoder readings to choose actions. Call `grade(op)` after withdrawing. The evaluator holds the last command until the 50-slot budget expires, then checks for one continuous second seated with hands clear.

Freeze a skill before running `--split heldout`. Those four cases use different friction coefficients and offsets from practice. Once you tune to their outcomes, use fresh cases for the next generalization claim. The 54° tilt measurement anchors sliding onset on the timber rim. Sidewall pressure and drag inside the cavity are still uncalibrated.
