# press.py hardware test, 2026-11-28 evening

Robot on `eth0` (USB gigabit adapter, profile g1-hub), default settings unless noted.

| run | what | outcome |
|---|---|---|
| 20261128T173725Z-calibrate-sim | calibrate in simulation | all 4 points reachable; lowest -1 cm (±0.12) / +1 cm (±0.30); no unwanted contact |
| 20261128T174258Z-calibrate-robot | calibrate | stopped by operator at "tray empty?" prompt (arms only engaged, no motion) |
| 20261128T174527Z-calibrate-robot | calibrate, tray empty | completed, 72.8 s. Reached -2.0 / 0.0 / -2.0 / -0.2 cm. Free-air force mean -1.3..-2.1 N, peaks to 7.8 N. **Robot stood slightly angled: arm caught on the tray** (contacts at +0.12 @ +9.9 cm and -0.30 @ +12.4 cm; right_shoulder_roll 17.1 deg lag on return, at the 0.30 rad abort limit). `free-air-robot.json` is therefore contaminated at +0.12 and -0.30: re-run calibrate with the robot straight. |
| 20261128T175035Z-probe-robot | probe, slab in tray, --speed 0.35 | +0.12: met slab at -0.0 cm, stopped -0.6 cm (6 N). +0.30: no resistance to end of travel +0.8 cm. -0.12: met slab -0.4 cm, stopped -0.9 cm (6 N). -0.30: no resistance to +0.5 cm. Inner points: slab already about at rim height. Outer points: arm cannot reach below rim from this stance. |
| 20261128T175139Z-pass-robot | pass, slab in tray, --speed 0.35, force 20 N | aborted during 'press +0.12': left_wrist_roll 0.68 rad off target. At t=18.84 s force was ~0 N (no contact yet) and BOTH wrists (right arm idle) plus waist/elbows deviated together, growing to >100 deg within 2 s: all joints lost torque at once. Robot reported **critical battery**: most likely the robot went into damping, not a press overload. |

Next: charge battery; stand robot straight; re-run `calibrate` (tray empty); `probe` empty tray to verify reference (readings << 3 N, no contact); then `pass` with slab. Outer points need closer --standoff or more --lean-deg to get below the rim (new calibrate needed after changing those).
