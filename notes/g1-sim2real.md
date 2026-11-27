# Unitree G1 sim-to-real gaps for insulation placement

For our first hardware comparison, record the same right-hand approach, press and release in simulation and on the robot. In both recordings, track the hand and slab edge relative to the wooden rim. This separates an arm that misses the contact point from a slab that sticks after the hand reaches it. The studies below measured other G1 tasks. Our fixed-pelvis simulator and Inspire RH56DFQ hands need their own measurements.

| Gap | What researchers observed on the G1 | What our team can check |
| --- | --- | --- |
| Arm inertia and command latency | In dynamic whole-body tracking, omitting reflected motor inertia (“armature”) led to overshoot and self-collisions. An extra 2 ms of deployment delay increased velocity error. At 10 ms, two of three trials failed. [BeyondMimic, Fig. 8 and supplement S1](https://arxiv.org/html/2508.08241v4) | Jakob can timestamp sensing and commands and overlay requested and measured shoulder, elbow and wrist angles for an unloaded reach. Juell can replay the observed delay distribution in sim. The paper’s failure thresholds apply to its dynamic motions. |
| Wrist load over time | FALCON’s real wrists heated rapidly under sustained load. Carrying more than 2 kg per arm was difficult in its default posture. The same policy transported over 3 kg per end effector in torque-limited MuJoCo without a thermal model. [FALCON, appendix A.6](https://arxiv.org/html/2505.06776v2) | Compare tracking during the first and subsequent presses at the same posture. Log hold duration and temperature or current telemetry if exposed by the SDK. A payload in kg does not determine force at our palm. |
| Camera pose and hand response | VIRAL observed camera pose variation between units and drift on one unit. The authors calibrated the camera, replayed a physical grasp–release sequence, and fitted joint inertia, stiffness and damping for their **Unitree three-finger hand**. [VIRAL, §2.3 and Figs. 5–6](https://arxiv.org/html/2511.15200v2) | Check the camera-to-tray transform at both ends of the rim. Repeat a grasp–release calibration on our Inspire hands. Their fitted values belong to different hardware. |
| Robot support during contact | A G1 pressing a rigid vertical surface reached 60 N at some positions with hand bracing. The unsupported baseline could sustain at most 13.5 N for one second. A wrist force/torque sensor measured the contact. [Brace Yourself, §§IV-C and V-A](https://arxiv.org/html/2609.25486v1) | Our simulator fixes the pelvis. Record how the physical G1 is supported and whether its torso moves during a press. Treat the paper’s forces as evidence that support matters, not as targets for insulation. |

## A matched trial for our rig

1. Film the slab caught on the short rail from the side, with a ruler visible. Record the overlap and height above the rim after it settles.
2. From the same start, compare a downward press and an inward sweep. Record the hand contact point, whether the slab slides or buckles, and edge height one second after withdrawal.
3. Measure sliding resistance separately from the fit of the box. Lay a weighed slab on a level sample of the same OSB with the sides clear. Pull horizontally with a force gauge or luggage scale, distributing the pull across the edge. Record peak force just before sliding and typical force during steady sliding. Repeat three times. Estimate each coefficient from horizontal force in newtons divided by slab weight in newtons. Repeat on matching timber if available.

The laptop scene currently uses an estimated sliding coefficient of 1.4 for slab contact with the backing and rails. The snug physical fit and fibers catching on the timber can also resist insertion. The measured free-slide force and the filmed edge trial will help distinguish those effects. [Raised-edge experiment](../sim/README.md#raised-edge-recovery)

## Layer slip during a tuck

The physical batt has a layered structure. In the current model, 13 hinged sections bend along the length and three pads per section compress through the thickness. Each pad can move only along its local thickness axis. A hand pushing the top inward cannot make it shear past the underside of the same section while the underside catches on the timber. [Slab model](../sim/flexible_slab.py)

To measure this, film the exposed cut face side-on. Pick two visible fiber features directly above one another near the caught end, one near the top and one near the bottom. Keep a ruler fixed to the rail in the frame. Press inward on top, then lift. Track each feature's horizontal travel relative to the rail, the tilt of the cut face and any offset left after release. This lets us distinguish shear from the whole end sliding or rotating together.

If the layers slip appreciably, try two coupled layers with limited tangential travel and damping. Keep the total mass, unloaded dimensions, cantilever sag and bottle indentation matched to the measurements. Replay the same recorded arm commands on both materials and compare layer offset, rebound and hands-off seating with the filmed trial.
