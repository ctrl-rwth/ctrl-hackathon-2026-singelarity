# Handoff: tnijdam's work (state 28 Nov 2026, ~21:00)

Read this first when picking the work up on another machine or in a new Claude session.
Deadline: hand-in Sun 29 Nov 12:00 (repo + README + ≤2 min video on real hardware).

## Who does what
- Thijmen (tnijdam): harness (LLM planner over tools) + motion primitives from the human videos.
- Juell: real-to-sim alignment from the recordings and his robot logs.
- Derck: benchmark of increasing difficulty (PR #3, `derck/eval-benchmark`).
- Jakob: robot deployment (main: localization, `press.py` hardware tests on `press-test`).

## Branches (all pushed except where noted)
- `tnijdam/primitives` (from `derck/generate-mesh`): `sim/tnijdam_primitives.py`, the G1 standing at the tray
  with the slab on top (Level B scene: PD G1 + Inspire hands + deformable slab) and `push` / `press` calls that use
  `press.py`'s planner and executor (same code Jakob ran on the robot).
- `tnijdam/harness` (on top of primitives): `harness/`, see `harness/README.md`.
  - Tools the planner sees: `perceive_slab`, `measure_fill`, `look`, `list_primitives`, `run_primitive`, `finish`.
  - Perception today = sim truth + vision-sized noise (`PrivilegedPerception`); a `VisionPerception` with the same
    methods is the todo for the robot and the recordings.
  - Planners: heuristic, Claude via API (`--agent claude`, needs a key), and **Claude Code on the subscription**
    (`--agent claude-code`, tools served over MCP by `harness/mcp_server.py`, no API key).
  - First results (one start: across −8 cm, yaw 4°): heuristic seated in 4 primitives; Claude Code in 3 (57 s).
  - Decision: custom harness, no Inspect Robots (it is action-chunk based; we plan at primitive level).
- `realsim/` (in `tnijdam/harness`, code only; data is gitignored): GM461 stereo export, FoundationStereo runner,
  depth loading, tray-frame + slab tracking (`realsim/track/`), hand tracking (`realsim/handtrack/`, MediaPipe Tasks).

## Findings that matter
- Recordings: 32 GM461 takes in `~/gm461_recordings` (5.1 GB, 4.1 fps, IR pair + RGB, no hardware depth).
  Video library (private artifact): https://claude.ai/artifact/HqRYXyWwRavDrwTcUMjoRF
- FoundationStereo depth exists for all 32 (96% valid vs 73% SGBM): `realsim/out/pairs/<rec>/fs_23-51-11_hiera/`.
- booth_16 and booth_21 use different strategies (booth_21: slab on the far rail, two hands wide on top pull it
  back, then press; booth_16: standing, mostly one hand from above pushing down/in, then sweep-press). Hand + slab
  tracking was started to measure this properly; it is not finished.
- Sim, two-hand pull-back (slab shifted 6 cm away): from the only stance with a clear arm path (standoff 0.20,
  lean 12°) the hands reach 15–20 cm into the tray at −4..+2 cm vs the rim, and barely move the slab (≤0.4 cm,
  ≤5 N): palms slide over the wool. Needs finger grip, a different stance, or more downward force.
- Slab bending data (overhang 3.5/7/15 cm at 30/40/50 cm) scales ~L^2.4–3.4, not L^4: a single-EI hinge model
  cannot fit all three points; the wool is shear-compliant.
- PR #3 benchmark: levels L1–L7 (one degree of freedom each) and categories P1–P5 (seeded random). P2 "pull"
  = our grab-pull move, currently solved by an RL sweep policy, not a two-hand grab. Pass = max edge ≤ 2.5 cm
  (ours: < 1 cm proud and ≥ 97% covered; agree on one).

## Open items
1. Finish hand + slab tracking; segment each demo into a primitive sequence (who touches where, which direction).
2. Grab-pull primitive that actually moves the slab in sim (finger grip / stance), add to `harness/primitives.py`.
3. Robot backend for the harness (`press.py --robot`) + real perception (ArUco tags on the slab is the fast route).
4. Run the harness on Derck's benchmark starts; Claude Code vs heuristic vs RL.
5. IVI: `chmod 755 /ssdstore/tnijdam` on ivi-cn022 (a cluster agent set 700 by mistake). Needs UvA network/VPN:
   `ssh ivi 'srun -p cees -A ceesusers -w ivi-cn022 -t 2 chmod 755 /ssdstore/tnijdam'`.

## Set up on a new machine (macOS, Apple silicon)
```bash
mkdir -p ~/Github && cd ~/Github
gh repo clone dweprinz/ctrl-hackathon-singelarity && cd ctrl-hackathon-singelarity
git switch tnijdam/harness
git clone --depth 1 https://github.com/ctrl-rwth/ctrl-hackathon-2026 ../ctrl-hackathon-2026   # organizers' G1 model
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r sim/requirements.txt anthropic "mcp>=1.2,<2" pillow mediapipe opencv-contrib-python-headless
.venv/bin/python -m harness.run --agent heuristic --across-cm -8 --yaw-deg 4     # smoke test, ~40 s
```
For `--agent claude-code`: be logged in to `claude` on that machine (or put a `claude setup-token` token in
`harness/.claude_oauth_token`).

Data (not in git), copy from the first Mac (AirDrop, a USB disk, or rsync if Remote Login is on):
- `~/gm461_recordings/` (5.1 GB): raw recordings.
- `realsim/out/pairs/` (9.3 GB): exported pairs + FoundationStereo depth. Without it, re-export with
  `realsim/stereo/export_pairs.py` (needs `rerun-sdk==0.44.*` and `datafusion>=54,<55`) and rerun depth.
- `realsim/out/videos/` (14 MB) and `realsim/track/`, `realsim/handtrack/` outputs if you want the tracking so far.

The machine has 8 GB of RAM: run heavy jobs (MediaPipe, depth, MuJoCo sweeps) one at a time.
