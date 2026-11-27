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
