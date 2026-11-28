# Gemini Neon handoff · G1 insulation pull

**Start with material calibration.** The team’s current question is whether the simulated batt bends and slides like the real one when it rests halfway across two trays. A working two-hand pull is the next milestone. The strongest missing evidence is a side view of the actual overhang and a horizontal pull-force measurement.

## Scene and code

Use the team checkout on `derck/generate-mesh`. The organizers’ checkout supplies the G1 model. Commit `482617c` added the filled-tray fixture. Commit `c88a623` contains the latest physics and benchmarks. These commits were local when this handoff was written.

The fixed-pelvis G1 faces the middle of the **long edge of the empty receiving tray**. Behind it, across the shared rim, is a second tray with a fitted batt. The loose batt starts lengthwise along the seam, half on the fitted batt and half over the opening. The G1 must pull it 30.875 cm toward its chest. The installed batt has a fixed base and compressible top cells. The loose batt moves freely under contact. Each opening is 121 × 51.75 × 11.6 cm. Rim height is 79.8 cm.

| File | What to change or inspect |
|---|---|
| [sim/seam_pull.py](../sim/seam_pull.py) | Tray layout, installed batt, friction parameters, scripted pull and waiting baseline |
| [sim/flexible_slab.py](../sim/flexible_slab.py) | The new `biaxial` model shares a lengthwise backbone and adds widthwise bending to each section. Local surface cells compress under load. |
| [sim/seam_physics.py](../sim/seam_physics.py) | Passive edge profile, mixed-support friction sensitivity and isolated flat drag tests |
| [sim/check_slab.py](../sim/check_slab.py) and [dimensions.json](../assets/panels/dimensions.json) | Team measurements, overhang and bottle checks |
| [sim/palm_curriculum.py](../sim/palm_curriculum.py) | The mjlab task is `seam-pull`. The older task named `pull` uses a flat staging surface and a much smaller offset. |

## Reproduce locally

Run from the team repository root. The existing Mac virtual environment supplies native MuJoCo. If model discovery fails, pass `--model-dir /path/to/ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq` to the seam commands.

```bash
.venv/bin/python -m sim.check_slab --slab-model biaxial
.venv/bin/python -m sim.seam_physics
.venv/bin/python -m sim.seam_pull
.venv/bin/mjpython -m sim.seam_pull --watch pull
```

![Same passive start after five seconds with each model](seam-bend-comparison.jpg)

## What the runs showed

- **Resting shape.** After five seconds hands-off, the previous model dropped 69, 0.5 and 69 mm at the two ends and midpoint of the unsupported long edge, in end–middle–end order. The new model gives 4.9 mm at all three points. Widthwise stiffness assumes the same bending rigidity per unit breadth as lengthwise. The rig measurement will determine how much sag and variation there should be.
- **Existing measurements.** For lengthwise overhangs of 30, 40 and 50 cm, measured drops were 3.5, 7 and 15 cm. The updated simulation gives 2.07, 6.08 and 14.45 cm. It is still too stiff at the shortest overhang. The 500 g center load produces a 2.09 cm dent against about 2 cm observed. The bottle contact footprint is assumed. The two weighed batts were 1.440 and 1.515 kg. The sim uses their mean, 1.4775 kg.
- **Friction.** Wood and batt sliding coefficients start at 1.4 and 0.8. A simulated force ramp of 2 N/s reaches 5 mm of slab-center travel at 15.9 N on flat OSB, 11.8 N on the installed batt and 11.8 N in the halfway fixture. Halving only the wood coefficient gave 11.8 N in the halfway fixture. Halving only batt friction gave 10.8 N. All of these are simulation outputs. The 5 mm criterion includes deformation and contact slip, so it cannot identify static friction on its own.
- **Controller status.** Waiting leaves the batt in place. The scripted stroke had 3.34 s of bilateral contact and ended 7 mm farther from the G1; it failed to seat the slab. Two CPU mjlab worlds completed a full episode with zero action corrections. No PPO policy has been trained on the revised physics. Earlier 5090 results belong to other fixtures.

## First experiment to run with the team

1. Reproduce the halfway start at the rig with the G1 clear. After five seconds, use a horizontal reference at the supported top-surface height. Measure the vertical drop to the top of the free long edge at both ends and the midpoint. Take a low side photo with a ruler. These three values can distinguish uniform sag from the end curl the team noticed.
2. Use one weighed batt and a luggage or spring scale. Pull slowly and horizontally with a broad strap distributing the force. Record force at first sustained motion and during steady sliding. Repeat three times on exposed flat OSB and three times on another batt, clear of the rim. Record pull direction and whether the scale reads N or kgf. Repeat once in the halfway fixture as a separate check on rim contact.
3. Fit widthwise bending to the edge profile and friction to the isolated pulls. Re-run the overhang and dent checks, then predict the halfway pull. Record any mismatch before changing parameters again. Once the passive shape and drag agree with the rig, compare a two-hand pull with waiting and score displacement after release. For eventual hardware trials, see the [G1 hand-load notes](g1-sim2real.md#g1-arm-and-dfq-hand-loads-for-pressing).
