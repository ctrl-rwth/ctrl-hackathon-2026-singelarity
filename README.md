# Singelarity: Insulate the Wall

Team repo for the [CTRL hackathon 2026](https://github.com/ctrl-rwth/ctrl-hackathon-2026) task
**insulate-the-wall**: a Unitree G1 humanoid (with Inspire RH56DFQ hands) walks up to a timber wall
mock-up and presses an insulation batt into its cavity.

**Approach slides:** https://claude.ai/artifact/Q3TxWnjQd3wrVepUhjunCU

![The G1 localizing itself around the wall mock-up: head camera with detected ArUco tags (left), fused EKF pose in the box frame (right), 8x speed](assets/media/localization.gif)

<table>
<tr>
<td width="50%"><img src="assets/media/sim_pull.gif" alt="Simulated G1 pulling the insulation slab into the tray with both hands"></td>
<td width="50%"><img src="assets/media/lidar_boxfit.jpg" alt="Real Livox MID-360 scan with the fitted mock-up box (quality 0.97)"></td>
</tr>
<tr>
<td>MuJoCo: G1 edge grasp and pull on the soft slab (<code>sim/slab_lab</code>)</td>
<td>Real lidar scan, mock-up found by <code>deployment/g1/boxfit.py</code></td>
</tr>
</table>

```
          perception                       decision                         action
 head RealSense, Livox MID-360,     harness/: LLM or heuristic        press.py / grip.py: collision-checked
 ArUco tags, GM461 side camera ──>  planner over perception    ──>    arm plans, force-guarded presses,
 deployment/g1: localization,       tools + a primitive registry      sweeps, pulls (sim or robot)
 slab world model                   slab_policy.py: PPO sweeps        deployment/: walking, arm_sdk, hands
```

## Repository layout

| path | what |
|---|---|
| **Robot runtime** | |
| [`deployment/`](deployment/) | `G1Robot` wrapper (sim / DDS backends), `run_policy.py`, localization (ArUco + lidar EKF), `walk_to`, slab world model, rerun logging. See [`deployment/README.md`](deployment/README.md) and [`deployment/docs/slab-tracking.md`](deployment/docs/slab-tracking.md) |
| [`press.py`](press.py) | Near-edge press: plans and runs force-limited wrist presses along the slab, in sim or on the robot (`--robot IF`) |
| [`grip.py`](grip.py) | Grip tests: fists / claw / edge grasp and pull with the Inspire hands |
| [`g1_arms.py`](g1_arms.py) | Upper-body kinematics, gravity feedforward, safe trajectory playback (`SimRobot` / `RealRobot` over `rt/arm_sdk`) |
| **Planning** | |
| [`harness/`](harness/) | LLM planner (Claude API, Claude Code over MCP, or heuristic) over perception tools and a primitive registry. See [`harness/README.md`](harness/README.md) |
| [`slab_policy.py`](slab_policy.py) | Policy contract: tray frame, reach region, sweep mapping, numpy-only `.npz` inference |
| [`slab_env.py`](slab_env.py), [`slab_mjlab.py`](slab_mjlab.py) | Sweep training environments: CPU (SB3) and 4096-world GPU (mjlab / RSL-RL PPO) |
| `slab_reach_front*.npz` | Reach tables the sweep policy uses |
| **Simulation** | |
| [`slab_model.py`](slab_model.py) | Calibrated flexible insulation slab (10 mm oversize, timber friction 1.3) |
| [`sim/`](sim/) | MuJoCo tray scene (`panel_scene`), Level B eval scene, G1 motion primitives at the tray (`tnijdam_primitives`) |
| [`sim/slab_lab/`](sim/slab_lab/) | Soft-body slab on MuJoCo 4: calibration, grip and pull studies. See its README |
| [`runs/tests/`](runs/tests/) | Calibration and press-in studies (dent, creep, springback, booth replays) |
| **Real to sim** | |
| [`realsim/`](realsim/) | GM461 stereo export, FoundationStereo depth, tray + slab tracking, hand tracking, demo strategy extraction |
| [`tools/`](tools/) | Reach maps, sweep checks, fake G1 over DDS, GM461 grabber, run index, cluster training job |
| [`viz/`](viz/) | Record any sim or robot run into rerun (`python -m viz.record ...`), web player |
| **Data and notes** | |
| [`runs/robot_2026-11-29/`](runs/robot_2026-11-29/) | Every robot and dry run from the 28/29 Nov session, with a timeline README |
| `runs/5090_live/`, `runs/slab_ppo/` | Policy checkpoints used by `deployment/policies/slab.py` |
| `assets/` | Measured tray dimensions, meshes and textures, reference motions, demo videos |
| [`notes/`](notes/) | [Technical proposal](notes/proposal.md), [RL policy proposal](notes/rl_policy_proposal.md), [harness + primitives handoff](notes/tnijdam_handoff.md), reach maps |

## Setup

Two Python environments, because the robot SDK pins Python 3.10:

```bash
git clone --recurse-submodules <this repo>

# robot runtime (Python 3.10, cyclonedds 0.10.2)
cd deployment && uv sync && cd ..

# simulation, planning, press/grip tools (repo root)
uv venv --python 3.12
uv pip install -r sim/requirements.txt -r viz/requirements.txt
```

`sim/slab_lab` needs MuJoCo 4 in a third venv and `realsim/` has its own `pyproject.toml`; see their READMEs.
Several scripts look for the organizers' G1 model at `../ctrl-hackathon-2026/insulate-the-wall/`.

## Quick start

No robot:

```bash
.venv/bin/python -m harness.run --agent heuristic --across-cm -8 --yaw-deg 4     # planner + primitives in sim
.venv/bin/python press.py preview                                                # the near-edge press pass
.venv/bin/python slab_env.py evaluate --episodes 12 --policy runs/slab_ppo/pinned-0303.zip
cd deployment && uv run run_policy.py --policy wave --sim --spawn                # robot loop on the fake backend
```

On the robot (laptop on the G1 ethernet, `192.168.123.0/24`; read the
[boot checklist](deployment/README.md#robot-boot-checklist-what-worked-28-nov-2026) first):

```bash
cd deployment
uv run run_policy.py --policy noop --iface <nic> --camera remote --lidar --spawn    # observe + log only
uv run run_policy.py --policy walk_to --iface <nic> --camera remote --lidar --box \
    --tags config/tags_box.json --plan config/walk_plan.json --walk --send         # walk to the wall
cd .. && .venv/bin/python press.py ready --robot <nic>                              # arms to the waiting pose
```

Nothing moves without `--send` / `--robot`. Arms only go through `rt/arm_sdk`, so the built-in
balance controller keeps the legs.

## Data

Large recordings (`deployment/logs/*.rrd`, GM461 clips, `realsim/out/`) are not in git. The GM461 booth
recordings are partner data: keep them and anything derived from them off public services.

## License

MIT, see [LICENSE](LICENSE). `deployment/third_party/unitree_sdk2_python` keeps its own license.
