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
