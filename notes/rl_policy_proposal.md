# Slab placement policy: proposal for the training environment

Status 2026-11-28. Where the RL work stands, what the training environment has to contain so a
policy survives the move to the robot, and in which order to build it. Written from the
discussion between the user, the Claude sessions working on `slab_env.py` / `slab_mjlab.py`, and
a Gemini review.

## Where we are

The policy picks one **sweep** per step: a start point, a heading and a length, carried out as
a push on the slab's side or a drag on its top (`slab_policy.sweep_from_action`). `press.py`
plans the arm motion for it (`press.plan_sweep`) and `deployment/policies/slab.py` runs the
loop on the robot: read slab pose, choose sweep, plan, sweep, repeat until ready to press.

Training environments:

| | `slab_env.py` (CPU, SB3 PPO) | `slab_mjlab.py` (GPU, mjlab + RSL-RL PPO) |
|---|---|---|
| Physics | Derck's soft slab and measured trays, MuJoCo 3.2.7 | the same model in MuJoCo Warp, 4096 worlds |
| Speed | ~225 sweeps/s on a genoa node | ~370 sweeps/s on one H100 |
| Hand | a force-limited 9 x 9 x 12 cm box | the same box |

Scores on the same 288 starts (72 per start case), most likely sweep, with
`slab_env.py evaluate` and `tools/sweep_check.py` (share of sweeps the arm planner can make in full):

| Policy | toward | along | diagonal | away | total | full sweeps |
|---|---|---|---|---|---|---|
| CPU `pinned-0303` (in `deployment/slab.json`) | 69 | 48 | 61 | 0 | **178** | 92% |
| GPU checkpoint 240 | 68 | 42 | 51 | 0 | 161 | 98% |
| GPU checkpoint 319 (final) | 66 | 44 | 45 | 0 | 155 | 98% |

No policy solves "away" starts from the single front stance. Later CPU checkpoints drift towards
drags the arms can only partly make (76% full sweeps for the last weights).

## Two scenarios

1. **Near the tray**: the slab lies on or beside the target tray (today's `slab_env` starts).
2. **On the second tray**: the second tray is already filled with a seated slab; the new slab
   lies on top of it and must be slid across onto the first tray. No lifting out of a cavity.
   From the far long side the hand reaches about 30 cm into the block, so one push leaves the
   slab overhanging cavity 1 by only 15-20 cm, still out of reach from the front. The sequence
   likely needs the end stances and pushes that turn the slab about alternating ends. A planner
   check that such a sequence exists comes before any training.

## The pipeline and its gaps

```
depth / lidar -> perception -> slab pose, tray pose -> policy -> sweep -> arm planner -> arm_sdk -> slab moves
                 (error model)                                    (feasibility)  (compliance, sway, fist)
```

Principle: train the policy against the interfaces it has on the robot. Its input is whatever the
perception module delivers, with that module's errors; its output goes into the real executor,
with the executor's limits. Everything in between is modelled by error and feasibility models
fitted to real data, not by simulating the camera or the whole robot during training.

| Gap | Today in training | On the robot |
|---|---|---|
| Slab pose | true pose + 4 mm / 1 deg Gaussian noise, every step | nothing writes `slab_pose.json` yet; head RealSense with limited view, arms occlude the tray |
| Robot placement | exact stance | placed by hand or walked there, cm-level error; balance controller sways the pelvis while leaning |
| Sweep execution | box follows any reachable path exactly | arm planner may cut it short; kp 60 arm gives under load; closed fist, forearm can hit rails |
| Drag force | up to 30 N down | `press.run_sweep` abandons a sweep at 20 N on the way down |
| Friction | timber 0.4-0.9, hand 0.6-1.4, randomised | unmeasured; slab-on-slab (scenario 2) unknown |

## What goes into the training environment

**Executor**
- **Arm feasibility cut-off** (done, untested in training): `tools/sweep_reach.py` plans the
  longest sweep with `press.plan_sweep` for a grid of the policy's front-stance actions (26 start
  positions across x 9 depths x 24 headings x push/drag) and stores the length covered.
  Training cuts each sweep there; sweeps the planner cannot start do nothing. `slab_mjlab.py
  --arm-reach` uses it; `slab_policy.sweep_limit` will apply the same table (minimum over
  neighbouring cells) in `slab_env`, `sweep_check`, viz and on the robot.
- **Drag force** randomised per episode, about 12-22 N, never above what the robot applies.
- **Later, a hand proxy closer to the robot**: the closed-fist collision shape plus the forearm,
  driven through a spring matching the arm's end-point stiffness at kp 60, with speed limits and
  lag, instead of a box on a perfect path.

**Observation** (actor; the critic keeps the true state)
- Slab offset and yaw relative to the cavity, a confidence or "not seen" flag, sweeps left.
- The last sweep and how far the slab moved in response (adapts to unknown friction within an
  episode). Added as a second input layout; `slab_policy.decide` picks the layout from the
  policy's input size, so the current 5-number policies keep working.
- Pose errors from an **error model fitted to the perception module**, not a fixed Gaussian:
  state-dependent bias, larger errors far from the camera, occasional misses.
- Edge heights relative to the rim only with scenario 2, where the slab hangs from the filled
  tray over the empty cavity. In scenario 1 the failures are slabs still on top when the sweeps
  run out, which heights do not fix.
- Not a full height grid: perception is a separate module, and a pose plus confidence is a
  cleaner contract than a stitched, field-of-view-masked grid.

**Placement**
- Randomise the robot's true pose against the tray (about +-5 cm, +-5 deg); plan and observe in
  the estimated frame, execute in the true one; add pelvis sway during the lean.

**Stances (scenario 2)**
- One continuous policy conditioned on the stance (one-hot), not a discrete "walk" action
  inside PPO (RSL-RL's PPO is continuous only).
- An outer layer picks the stance: walk when another stance's critic value exceeds the current
  one's by more than the cost of walking, or, as a fallback, a rule on the reach tables (stand
  where the slab's trailing edge is reachable). This keeps the robot from flipping stances; a
  person can reposition the robot if walking is not ready.
- Walking is a jump to the new stance plus placement error and a time cost, not simulated legs.
- Reach tables for each stance (`tools/sweep_reach.py`, generalised).
- Curriculum: start from scenario 1 starts, move starts gradually onto the second tray. Leave
  "away" starts out of the scenario 1 mix until stances exist.

**Goal**
- Today success is "seated" or "near edge up", handed to `press.py`. Later: make "press at a
  point" an action and reward the final fill measured by the same touch heights the robot
  records, which is the judged quantity.

## Fidelity levels

| Level | Use | Contents |
|---|---|---|
| A | train (GPU, `slab_mjlab.py`) | soft slab, executor cut-off and force limits, perception error model, placement error, stances |
| B | validate, fine-tune | full G1 running `press.py` trajectories through PD actuators against the same soft slab |
| C | robot | same perception and executor code |

Choose policies by their level B score, not level A.

## Biggest risk: contact physics

- **Drags may only work in simulation.** Dragging a 1.5 kg slab across timber with 12-22 N
  down needs the hand to grip about 1.7-2.3 times better than the slab grips the rails. In
  simulation the box sinks 3 cm into the soft pads and can catch on the dent; a real fist may
  slip across the wool instead. No simulation has yet run a drag with the real arm against a slab.
- **Wool on wool** (scenario 2) may grip too hard to slide, or pull the seated slab out with it.
- **Fit**: if the real slab sits tighter in the cavity than the simulated one, it may perch on
  the rails where the simulation lets it drop in. To be checked against the slab model.

Answers needed before long scenario 2 runs:
1. **Bench test, ten minutes, by hand**: with a kitchen scale under the hand, push and drag a slab
   on the rails and on a seated slab at 15-25 N. Does a drag move the slab or slip? Does wool slide
   on wool without dislodging the slab below? Rough friction values (tilt test: timber, wool on
   wool, fist on wool).
2. **Push-only ablation** in `slab_mjlab.py`: if side pushes alone solve scenario 1, drop drags,
   the move least likely to transfer.
3. Free-air runs of `press.py` calibrate / sweep on the robot, to confirm the force and tracking
   limits that training assumes.

## Data to collect on the robot

- Perception error: the slab at 20-30 poses measured by tape, recorded with the estimator.
- Arm tracking and end-point stiffness: free-air sweeps, and pushing against a scale.
- Friction tilt tests (timber, wool on wool, fist on wool).
- Repeatability of walking to a stance.

## Interface for perception (robot-side teammate)

Per observation, an extension of `slab_pose.json`:

| Field | |
|---|---|
| tray pose in the robot frame | after every walk; the lidar is suited to this |
| slab pose relative to each tray's cavity | along, across, yaw |
| confidence / not seen | |
| edge heights relative to the rim | scenario 2 |
| timestamp | already in the file |

Plus the known-pose recordings above, from which the error model for training is fitted.

## Ownership

- `slab_env.py`, `slab_policy.py`, `deployment/policies/slab.py`: observation layouts,
  `sweep_limit`, force range (the slab_env session).
- `slab_mjlab.py`, `tools/sweep_reach.py` and its tables, GPU training, scenario 2 feasibility
  check (the slab_mjlab session).
- Perception and its error data: robot-side teammate.
- Fallback demo (press step without sweeps): fourth team member.

## Next steps

1. Finish the front-stance reach table; commit it next to `slab_policy.py`.
2. GPU runs: with the cut-off and 12-22 N drags; push-only ablation; without "away" starts.
3. Bench test and friction measurements (people).
4. Last-sweep-and-displacement observation in both environments.
5. Scenario 2: feasibility check of a push sequence across stances, then stance reach tables,
   filled second tray in the scene, stance-conditioned training with the outer stance layer.
6. Combined G1 + soft slab scene (level B) for validation and recordings.
