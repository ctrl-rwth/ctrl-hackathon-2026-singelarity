# Long-side G1 alignment practice

The harness uses the four pose families from `js/rl-policy-experiments` at `217e53e` in a front stance. It runs the articulated G1 with the measured trays and the exact-fit flexible batt. Set `--friction` to change slab-to-timber contact. The two hands follow separate joint targets from inverse kinematics. Their contact targets use a calibrated, simulated overhead RGB-D camera looking at the slab texture. The controller estimates centre, yaw and surface height under each planned contact. Simulator geometry supplies evaluation labels.

Run the matched three-sweep trials from the repository root. Both runs include five seconds of settling after the last sweep.

```sh
python -m sim.front_alignment --seed 0 --sweeps 3 --idle
python -m sim.front_alignment --seed 0 --sweeps 3
```

The alignment band from the RL branch accepts up to 20 mm along error, −40 to +5 mm across error, and 3° yaw error. Check the height-based outcome and strict backing check separately. On seed 0 the toward start met the alignment band. The other three active trials missed it. All eight active and idle trials ended on top. Peak loads are sampled every 10 ms during arm motions. The kinematics permit unvalidated hand loads and omit self-collision. This is a fixed-stance simulation experiment.

[Matched start poses, camera readings, loads and final scores](baseline.jsonl)
