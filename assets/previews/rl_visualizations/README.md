# Unitree G1 Deformable Insulation — RL Policy Visualizations

Live 50 Hz closed-loop rollouts of trained PPO neural-network policies controlling a Unitree G1 (17 upper-body joints + 2× Inspire RH56 hands) on MuJoCo 4.0.1 3D deformable rockwool insulation:

- **`06_REAL_RL_lab_2x2.mp4`** — 2×2 synchronized rollout of 4 trained PPO policies:
  - Top-Left: Domain-randomized bimanual press-in (`4.01M` steps, `dr350_press_best.npz`)
  - Top-Right: Outward ironing/wipe (`594k` steps, `v3_wipe_honest_best.npz`, macro view)
  - Bottom-Left: Bimanual pull on full-height `116 mm` batt (`610k` steps, `slablab_pull/best.npz`)
  - Bottom-Right: Bimanual press-in (`831k` steps, `half_press_s2_best.npz`, top-down view)
- **`06a_RL_dr350_press.mp4`** — Solo closed-loop rollout of the `4.01M`-step domain-randomized PPO press-in policy (`18,336` randomized worlds, `0 N` tray collision) exported for real Unitree G1 `arm_sdk` deployment (`0.32 ms/tick`).
- **`09_RL_fleet_training_wall.mp4`** — Parallel RL fleet visualization starting on a single Unitree G1 (`dr350_press`) and smoothly zooming out to 16 simultaneous closed-loop 50 Hz rollouts across randomized deformable rockwool offsets and trained PPO policies.
