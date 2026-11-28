# Why the raised edge finishes seating after release

The filmed 27 mm start used the firm segmented batt and a fixed, horizontal tray. Replaying its 36 recorded commands at the default wood friction of 1.4 reproduced the final seat. At 13.28 s total hand load last exceeded 0.1 N. The highest collision corner was still 70.2 mm above the rim, with 1.9 mm of horizontal overhang. First geometric seating occurred at 17.86 s. With the hands parked for the same 19 s, the slab finished 116.4 mm high. The stroke dislodges the batt, and the simulation completes much of the descent after unloading.

## A controlled friction change

Each run below followed the same dynamics and commands through 13.28 s. After that instant only the slab-to-wood sliding coefficient changed, on all timber rails and the OSB backing. Time is measured from the start of the recorded commands. Contacts and geometry were sampled at 100 Hz.

| Coefficient after unloading | First geometric seat | Final height above rim | Seated hands-off for one second |
|---:|---:|---:|:---|
| 0.8 | — | 32.9 mm | No |
| 1.4 | 17.86 s | 0 mm | Yes |
| 2.0 | 16.59 s | 0 mm | Yes |
| 3.0 | 15.17 s | 0 mm | Yes |

Higher friction can change which part sticks while the bent batt rotates. These runs establish sensitivity, but do not isolate that mechanism. All four coefficients also left the idle batt caught when applied from the start. Run `python -m sim.tuck_friction` to reproduce both controls and the release comparison with the recorded joint targets.

## What the wood can catch

The simulated collision envelope is 1,206 × 513.5 mm inside a 1,210 × 517.5 mm opening. In the centered pose there is nominally 2 mm of clearance at each edge. Summed normal load on the two long rails stayed at zero at every sample of the recorded tuck. Sliding resistance needs a normal force. Raising the coefficient cannot create that missing side pressure. Timber and OSB currently share one coefficient in both sliding directions. Geometry consists of smooth boxes, with bending hinges and vertical compression springs. The model has no lateral edge compression or fibre snag at the lip. [MuJoCo contact model](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)

The challenge README identifies a timber wall. The exact batt composition is unconfirmed. Glass or stone mineral wool is plausible from the photos and application. The packaging or a product code would identify it. Commercial mineral-wool batts can deliberately grip timber elastically. ROCKWOOL describes a 10 mm oversize installation for one product. Our team's reported fitted dimensions are the reference for this fixture. The 10 mm figure is specific to a different product. [ROCKWOOL Flexirock installation](https://www.rockwool.com/de/produkte/flexirock-035/) · [Knauf timber frame walls](https://knauf.com/en-GB/applications/walls/external-walls/timber-frame-walls)

## Calibrate against the actual rig

1. **Flat drag.** Lay one weighed batt on the actual OSB, free of the rails. Use a wide sling or clamp that spreads the load across the leading edge. Pull horizontally and slowly with a luggage scale. Film the scale and a mark on the underside against a ruler. Record the peak just as the underside first slips, then the typical force during the next 5–10 cm. Repeat three times. Repeat against matching timber with the same batt face if a suitable board is available. For flat, rail-free contact, effective friction is approximately horizontal force divided by batt weight, 14.1–14.9 N for the two samples. On a scale displaying kgf, divide the scale reading by the batt mass in kg.
2. **Fit and catch.** Measure the unloaded width at three positions without squeezing the edges, then measure the clear opening at those positions. Set up the near-edge catch seen in the replay. With a ruler in a side video, record horizontal overlap and height at the instant hands lift and at 1 and 5 s after. Repeat three times. A real edge that remains perched is a calibration target even without a force scale.
3. **Use the measurements separately.** Fit flat breakaway and moving drag for the OSB and timber. Add compliant edge contact only to the extent the measured fit and in-frame resistance justify it. Validate on the held-out release video. If the flat drag fits and the edge still releases too easily, investigate local catching, lip shape and bending rebound before introducing a snag force. The bottle test constrains local indentation rather than sliding resistance.

## Single-rim tilt and hands-off catch

The team rested the batt on the 5 cm top face of one timber rim and slowly tilted the tray. It held until sliding started at 54°. If the batt slid without tipping or catching an edge, the incline balance gives an effective static coefficient of tan(54°) = 1.38. The support width affects local pressure and possible fibre indentation. It does not enter the ideal incline calculation. This measurement covers breakaway on the rim. Moving drag, OSB contact and the lateral pressure of the fitted batt still need independent measurements.

The `cut-face` profile keeps the existing wood coefficient of 1.4. Vertically rounded strips on lateral springs maintain contact through most of the batt thickness. The assumed effective interference is 2 mm per side, with 600 N/m per strip and 10% of each segment's mass on each side spring. Those parameters represent an effective fit. The team reported nominal batt dimensions equal to the opening. Total mass remains 1.4775 kg. The tuck starts with the far end on the backing and the near end caught on the rim. Older traces retain their original profiles and staging.

- **Tilt check.** With the batt centred lengthwise on one 5 cm timber rim, the model starts sustained sliding at 52°. The bench changes gravity direction in 1° increments and detects more than 5 mm of downhill centre-of-mass travel during the second half of a one-second hold. The test orientation, tilt rate and slide threshold on the real rig were not recorded.
- **Gravity check.** Released level from 20 mm clear of the opening, the simulated centre falls 24.7 mm before the first rail contact, then travels about 0.7 mm farther in five seconds. Released flat inside the rails with its top 25 mm proud, it settles 19.6 mm proud. The earlier fitted profile reaches the backing in both tests.
- **G1 check.** At the 27 mm offset the open palms sweep inward, press lower and move back toward the near edge before lifting. The 47-command trace seats for 0.74 s under both palms and stays seated through withdrawal. Peak palm loads are 49 and 53 N, and peak thumb loads are 2.7 and 7.6 N. The robot registers zero normal load on the tray. Offsets of 10, 20, 27 and 40 mm all finish seated. At 10 and 20 mm the final seat occurs without a sustained simultaneous palm load.
- **Interrupted tuck.** Starting withdrawal at 70, 45, 25 and 12 mm leaves the highest point 37.9, 17.3, 3.8 and 0 mm above the rim, respectively, after withdrawal and a five-second hold. The previous filmed fitted run seats at all four cutoffs. The last centimetre can still settle unaided. These distances are simulator outputs, not measurements on the rig.

Reproduce the contact checks with `python -m sim.check_rim_friction` and the interrupted replay with `python -m sim.tuck_release policies/astra-palm-tuck/cut-face-27`.

## Centered rim catch and repeated taps

The team observed that a carefully aligned batt can rest on the timber rim and that several downward taps can get it into the opening. Tap force, location, timing and travel per tap have not been measured. Both experiments below use the existing cut-face material.

In the aligned bench, the underside starts 1 mm above the horizontal rim. Gravity catches the batt. After 5 s the highest point is 110.4 mm above the rim. With no taps it stays 109.8 mm proud at the end of the matched trial. The comparison applies 100 ms half-sine test loads to the highest centreline surface patch, with 500 ms between taps. The tested 30 N peak is an assumed force, and the bench has direct access to patch positions.

- After seven taps the edge is 64.3 mm high. Stopping there leaves it 59.2 mm high five seconds later. Continuing from the same state brings it within 1.1 mm of the rim after eleven taps and flush after twelve. The maximum backing gap is below 1 mm after the final hold.
- With 15 N peak loads the highest edge remains 95.1 mm proud after twelve taps and the hold. The force sensitivity is a simulation result.
- The fixed-base G1 has a separate near-edge trial. With a 27 mm offset it lifts and replants both hands for three downward presses after the initial sweep. The batt seats under both palms for 0.66 s and stays seated through withdrawal. The same sequence seated the 20 and 40 mm offsets too. When withdrawal starts at 45 mm in the 27 mm case, the edge ends at 25.5 mm, versus 17.3 mm with the earlier continuous sweep. The offset batt still travels appreciably after unloading.

Run `python -m sim.rim_taps` for the aligned comparison, or add `--video rim-taps.mp4` to render it. Run `python -m sim.astra_operator --material cut-face --pulsed --output .build/pulsed` for a fresh G1 trial.

## Insertion order and caught edges

The team reports that the first side inserted typically seats more neatly than the trailing side. The 54° rim tilt measures the onset of sliding under the slab's weight. During insertion the timber also squeezes the batt sideways. A local edge can remain caught while a neighbouring patch settles. The size and location of a backing gap on this rig remain unmeasured.

ROCKWOOL documents compressible edges for some friction-fit products. Owens Corning recommends checking the sides and back corners of installed fiberglass batts for incomplete expansion. Mechanical tests on mineral wool slabs also found different shear responses in perpendicular material directions. These sources support local compliance and nonuniform seating as mechanisms. They do not identify the team's batt or provide its spring constants. [ROCKWOOL Flexi](https://www.rockwool.com/uk/products/flexi/) · [Owens Corning installation guide, p. 2](https://insulation.owenscorning.com/assets/0/428/429/431/b22faf68-de9e-4031-b753-e5bea92bb9a5.pdf) · [Short-term compression, tension and shear experiments](https://www.sciencedirect.com/science/article/pii/S0950061810001686)

In the existing aligned tap replay the seventh tap left the middle section 64 mm above the backing and both ends about 45 mm high. The underside of each section is a rigid full-width box. An exploratory headless model divided this box into three coupled patches with provisional vertical side springs (50 N/m per patch, ±20 mm travel). Twelve 30 N centre taps gave underside gaps of about 4, 1 and 5 mm across the middle section. In matched side-first runs, six taps on one side left it about 29 mm above the backing and the opposite side about 103 mm high. Swapping sides mirrored this result. Whole-batt tilt contributes to that difference. The earlier `cut-face` profile used full-width boxes. The `flex-edge` and `exact-fit` profiles use three coupled patches in the G1 scene.

In the G1 profile the slab weighs 1.4775 kg. It breaks away at 52° on the 5 cm timber rim, compared with 54° measured. A level slab released with its top 25 mm above the rim finishes with its centre 15.4 mm proud after five seconds. The 30, 40 and 50 cm overhangs sag 2.42, 6.71 and 15.00 cm, respectively. The centre bottle indentation is 2.22 cm. These checks constrain bulk behaviour. A side-view recording of a partially inserted edge immediately after hand release and five seconds later would constrain the new edge springs and settling.
