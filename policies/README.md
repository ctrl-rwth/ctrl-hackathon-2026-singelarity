# Right-hand press policy

From a calibrated hover pose, press a seated slab to a requested indentation of 8–18 mm, hold, then withdraw. This tests local contact and rebound. Seating a protruding edge is a later task.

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
