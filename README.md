# Singelarity: Insulate the Wall

Team repo for the [CTRL hackathon 2026](https://github.com/ctrl-rwth/ctrl-hackathon-2026) task
**insulate-the-wall**: a Unitree G1 humanoid (with Inspire RH56DFQ hands) walks up to a timber wall
mock-up and presses an insulation batt into its cavity.

**Approach slides:** https://claude.ai/artifact/Q3TxWnjQd3wrVepUhjunCU

```
 head RealSense ─┐                                   ┌─> rt/arm_sdk      (arms + waist)
 Livox MID-360  ─┤                                   ├─> rt/inspire/cmd  (hands)
 rt/lowstate    ─┼─> G1Robot.observe() ─> policy ─>──┼─> LocoClient.Move (walking)
 ArUco tags     ─┤        │                          │
 GM461 ext cam  ─┘        └── localizer + world model ┘   everything logged to rerun (.rrd)
```

## What's in here

| path | what |
|---|---|
| [`deployment/`](deployment/) | Everything that runs against the real robot: `G1Robot` wrapper, sim / DDS backends, policies, localization, slab tracking, tools. **Start here.** |
| [`deployment/README.md`](deployment/README.md) | Setup, running policies, DDS topics, network, robot boot checklist, localization + walking |
| [`deployment/docs/slab-tracking.md`](deployment/docs/slab-tracking.md) | Tray + slab tracking and the live world model: how it works, findings, open issues |
| `deployment/third_party/unitree_sdk2_python` | Unitree SDK, git submodule |

## Quick start

```bash
git clone --recurse-submodules <this repo>
cd deployment
uv sync                                                    # Python 3.10 (forced by cyclonedds 0.10.2)

uv run run_policy.py --policy wave --sim --spawn           # no robot: fake backend + rerun viewer
uv run scripts/demo_sim_scene.py                           # no robot: full walk + lidar + slab demo
```

On the robot (laptop on the G1 ethernet, `192.168.123.99/24`):

```bash
uv run run_policy.py --policy noop --iface <nic> --camera remote --lidar --spawn     # observe + log only
uv run run_policy.py --policy walk_to --iface <nic> --camera remote --lidar --box \
    --tags config/tags_box.json --plan config/walk_plan.json --walk --send          # walk to the wall
```

Nothing is ever sent to the robot without `--send` (and `--walk` for locomotion). Arms go through
`rt/arm_sdk` only, so the built-in balance controller always keeps the legs. See the
[boot checklist](deployment/README.md#robot-boot-checklist-what-worked-28-nov-2026) before powering up.

## Status

| piece | state |
|---|---|
| Observe / log / arm + hand commands over DDS | works on hardware |
| Head camera (RealSense via PC2 TCP streamer), lidar | works on hardware |
| ArUco + lidar box-fit localization (EKF in the box frame) | validated on recordings |
| `walk_to` with waypoints, look-at, safety fence | sim + loopback DDS; first real walks in progress |
| Slab world model (head depth + external GM461 camera) | validated on recordings, live run pending |
| Press-in policy | on team branches (see below) |

## Branches

Main holds the deployment stack. Work in progress lives on personal branches:

| branch | what |
|---|---|
| `js/rl-policy-experiments`, `js/harness-sim`, `js/slab-calib` | MuJoCo / mjlab press policy (PPO), slab env |
| `derck/*` | mesh generation, perception harness, grip-pull, eval benchmark, visualizations |
| `tnijdam/*` | harness, motion primitives, slab lab |
| `gemini/press-in`, `press-test` | press-in experiments |

## Data

Recordings (`deployment/logs/*.rrd`, several GB) are not in git. Ask on the team chat for the
`tags_walk_*` and GM461 booth clips.
