# Long-side G1 alignment practice

The harness uses the four pose families from `js/rl-policy-experiments` at `217e53e` in a front stance. It runs the articulated G1 with the measured trays and the exact-fit flexible batt. Set `--friction` to change slab-to-timber contact. The two hands follow separate joint targets from inverse kinematics. Their contact targets use a calibrated, simulated overhead RGB-D camera looking at the slab texture. The controller estimates centre, yaw and surface height under each planned contact. Simulator geometry supplies evaluation labels.

Run the matched three-sweep trials from the repository root. Both runs include five seconds of settling after the last sweep.

```sh
python -m sim.front_alignment --seed 0 --sweeps 3 --idle
python -m sim.front_alignment --seed 0 --sweeps 3
```

The alignment band from the RL branch accepts up to 20 mm along error, −40 to +5 mm across error, and 3° yaw error. Check the height-based outcome and strict backing check separately. On seed 0 the toward start met the alignment band. The other three active trials missed it. All eight active and idle trials ended on top. Peak loads are sampled every 10 ms during arm motions. The kinematics permit unvalidated hand loads and omit self-collision. This is a fixed-stance simulation experiment.

[Matched start poses, camera readings, loads and final scores](baseline.jsonl)

Saved skills are registered in `sim/front_skills.py`. Select `--skill repeated-drag` for the baseline or `--skill measured-retry` to reobserve after a stroke and try another contact patch when progress stalls. Both get the same sweep budget. For a human demonstration, record the starting pose, both hands contacting the slab, withdrawal, and the slab at rest. The known tray rim provides a spatial reference. Use the recording to describe a tray-relative movement and evaluate its G1 execution against the same matched starts. Hand loads in the recording require a separate measurement.

## Offset correction and two-hand finishing presses

Run `python -m sim.front_alignment --skill offset-correction --seed 4 --sweeps 10 --finish-presses 4 --press-roll 0` to reproduce the four start families at timber friction 1.4. The correction skill alternates hands for a large initial offset along the tray and uses both hands for the other starts. The finishing skill samples nine visible patches per hand and presses the tallest reachable candidate on each side. The reach region is fixed relative to the tray. A missing patch parks that hand.

On the toward start, the near edge remained caught after alignment. From that state, four presses left the centre 7.5 mm toward the robot after five seconds with hands withdrawn. An equal-duration parked control ended 22.8 mm toward the robot. The four presses delivered 73% of the left hand's normal impulse and 65% of the right hand's through the palm links. Thumb loads peaked at 20 and 26 N respectively, measured every 2 ms. The near edge remained raised. None of the four starts passed the strict seating check.

[Watch the four presses alongside the matched parked control](../../assets/previews/astra-front-press-comparison.mp4)

Finishing presses default to a mirrored −12° wrist roll. On toward seeds 4, 5 and 6, the worst thumb peaks per run fell from 26, 45 and 41 N with neutral wrists to 15, 17 and 17 N. Palm peaks increased. All six trials finished aligned with the slab still caught. These link loads are simulator diagnostics.

## Friction sensitivity

Add `--elliptic` to use the elliptic cone and impedance ratio of 10 from the RL branch. Run `python -m sim.check_rim_friction --material exact-fit --elliptic` to check the 50 mm timber strip. The first sliding angle was 54° against 52° for the original solver. The measured angle was 54°. The centre settled near flush after a 25 mm raised release. The section heights below show that the ends can still be caught. The tilted-strip measurement constrains sliding along wood. Resistance when the slab is compressed between the tray walls still needs calibration.

At seed 4, ten offset-correction sweeps with the elliptic solver missed the alignment band on all four starts. The away case retained 98 mm of across error. These results use the same pose seed and each solver settles its own starting state.

## Short-end approach

The G1 can begin at either short end with both feet fixed. This exercises two additional approach directions from the RL unrestricted-stance setting. Pick the stance before the episode. The robot cannot walk between approaches. The controller uses an empty-tray depth reference, estimates the short face, and commands independent physical arms through an inward sweep.

```sh
python -m sim.front_alignment --stance left-end --case along --skill end-push --camera-background --elliptic --seed 3 --sweeps 8
```

Eight sweeps aligned two of four sideways starts. The left-end trial on seed 3 began 71 mm out along the tray. The right-end trial on seed 4 began 143 mm out. Both finished within 1 mm in plan after five seconds with hands withdrawn. Both retained one raised end. On seeds 2 and 7 the lateral errors exceeded the alignment band. The stance for each trial faced the initially protruding end. Peak forces are simulation diagnostics.

[Short-end replay](../../assets/previews/astra-short-end-alignment.mp4) and [all four trial records](short-end.jsonl)

Add `--gentle` to compare a softer short-end motion. Each waypoint takes 0.66 s with a smooth ramp. The sweep is limited to 55 mm on each axis. Arm position gains are 30% of baseline, and slab joint damping is 2.5 times baseline. The damping factor is an estimate. On the 30, 40 and 50 cm overhang tests the tip dropped 24, 67 and 147 mm after five seconds. The centre bottle indented 16 mm.

On the left-end seed 3 trial, the sampled peak per hand fell from 224 to 92 N. The centre stayed within 1 mm and the end remained caught after withdrawal. On the right-end seed 4 trial, the gentler profile reached 272 N and missed the alignment band. The profile changes the joint targets and impedance. It does not enforce a contact-force limit.

[Gentler left-end replay](../../assets/previews/astra-gentle-short-end.mp4)

## Reach, hand selection and withdrawal

The short-end benchmark accepts a starting pelvis distance from the tray centre, measured along its length. Use `--end-distance .98` for the farther stance. Use `--hand left` or `--hand right` to operate a single arm. The default drives both. The measured rim height is 0.798 m and can be changed with `--rim-height`.

```sh
python -m sim.front_alignment --case along --stance left-end --end-distance .98 --gentle --camera-background --elliptic --skill guarded-end-push --seed 11 --sweeps 8
```

During descent and translation, the guarded skill limits the difference between measured and requested arm angles to 0.14 rad. If the requested trajectory exceeds that error for 50 ms it parks both hands, spends the remainder of the sweep at rest and takes a new camera reading. A tracking error can also arise from arm motion through free space. Contact forces are recorded for evaluation. Hardware load limits require separate validation.

On eight sideways starts (seeds 2, 3, 4, 7, 10, 11, 12 and 13), the guarded and ordinary skills each aligned two. Both successes were on the four fresh seeds 10–13. Every start was evaluated after five seconds of settling. Neither skill fully seated a slab. The guard reduced the peak hand load on some starts and produced a comparable or slightly higher peak on others. In the compiled 0.98 m stance, the right-end seed 4 peak was 128 N with either skill. At 0.84 m on that seed the ordinary gentle skill previously reached 272 N.

[Matched initial and final poses, peak hand loads and withdrawals](guarded-comparison.jsonl)

## Floating-base trials

Run the same randomized slab starts with a standing G1. Each trial resets the robot, lets the slab settle and scores seating after both arms return to park and five seconds pass. A stopped trial counts as a failed attempt.

```sh
python -m sim.motion_trials --seed 51 --seeds 3 --families caught-end --motions park push-or-pat --decisions 2
python -m sim.motion_trials --seed 71 --motions press sweep pivot --decisions 8
```

The pelvis has six unactuated degrees of freedom. The floor supports the model through the organizer's four sole contacts on each foot. Gravity acts on the whole robot. A stationary controller adjusts ankle pitch and roll from the model’s estimated centre of mass relative to the ankles and its horizontal velocity. It assumes known body masses, planted feet and a level floor. It has no stepping recovery. The older fixed-base benchmark remains available via `--fixed-base`.

Every 2 ms the G1 simulation guard checks joint references, measured angles and speeds, estimated requested torques, arm clearance, and hand and thumb contact loads. A rejected tick rolls back the simulation and latches the trial. Standing trials also stop above 12° pelvis tilt, 25 mm horizontal ankle displacement, or 120 ms with either foot carrying less than 5 N. These are project thresholds for simulation. Shoe-floor friction, continuous hand load limits, sensor errors and the hardware balance controller still need validation.

The caught-end fixture starts with the opposite end inside the tray and lets the last edge catch under gravity. The controller uses RGB-D to choose between a forward correction and a short downward stroke, then retraces its approach and measures the edge again. It stops repeating a motion when the measured change falls below 3 mm. The contact audit records left and right loads separately. A hand waypoint can be missed while the palm is in contact.

Across seeds 51–53 the standing G1 withdrew from all three pat sequences. All three edges remained caught. In the seed 51 replay the first pat contacted through both palms, with peak sampled normal loads of 4.0 N per hand and zero thumb impulse during descent. The second descent produced a small right-thumb contact. After equal elapsed time the edge was 87.80 mm above the rim with pats and 87.71 mm without. The four other start families produced two completed pivots and ten protection stops across twelve motions, with zero strict seats.

[Full-body and side-view replay](../../assets/previews/astra-standing-edge-pat.mp4) · [Matched replay measurements](standing-replay.json) · [Randomized trial records](standing-trials.jsonl)

## Long-side palm sweep

The long-side skill estimates two surface patches, approaches an overhang from above, and uses a short lateral stroke with both hands. Each trial reports the RL branch’s in-cavity outcome and whether the controller stopped on a camera estimate that matched the true on-rail alignment after withdrawal. Strict seating is recorded separately. The optional wide starts reproduce the RL branch's wider pose ranges while keeping the physical G1 at the selected stance.

```sh
python -m sim.motion_trials --seed 71 --families toward --motions palm-sweep --decisions 2 --matched-idle
python -m sim.motion_trials --seed 72 --seeds 2 --wide-starts --motions palm-sweep --decisions 3
```

In the first trial, both palms contacted the slab during both sweeps with zero measured thumb impulse. The final transverse displacement was −86.8 mm, compared with −86.7 mm after the same 23,800 ticks at rest. The eight wide starts yielded five guarded returns to park and three protection stops. Zero reached the cavity or the verified on-rail stopping pose. [Trial records](palm-sweep.jsonl)

The experimental `front-edge-push` skill surveys the exposed long face and targets two points below the top surface. Run `python -m sim.motion_trials --seed 71 --families toward --motions front-edge-push --decisions 1 --front-distance .80 --matched-idle` to reproduce the standing-distance trial. At 0.80 m the approach missed its waypoint and the 5 N right-thumb guard stopped withdrawal. This trial provides no successful displacement measurement. [Recorded trial](front-edge-push.jsonl)

## Preshaped hands and incremental wrist rotation

The standing G1 curls its fingers before approaching the long face. Each wrist uses its own RGB-D patch and checks four poses against the arm kinematics. The glide variant limits each approach segment to 45 mm translation and 0.25 rad rotation. A reachable endpoint can still be missed during motion.

```sh
python -m sim.motion_trials --seed 71 --families toward --motions front-edge-push --decisions 2 --front-distance .64 --matched-idle
python -m sim.motion_trials --seed 83 --families toward --motions front-edge-glide --decisions 1 --front-distance .64 --matched-idle
```

On seed 71 the two strokes moved the slab 8.0 mm farther inward than the parked control after withdrawal. Both palms loaded on both strokes, with zero measured thumb impulse during the pushes. Seeds 81–84 exposed a finger tracking stop and three missed approach waypoints with the direct wrist approach. The incremental approach on seed 83 achieved 8.5 mm additional inward motion, all measured palm impulse on the right. The slab remained on top in both comparisons.

[Two strokes alongside the parked control, at 4× speed](../../assets/previews/astra-edge-push-pair.mp4) · [Active, passive and protection-stop measurements](preshaped-edge.jsonl)

## Surface drag and wrist clearance

The experimental surface drag selects two visible patches near the shoulders' reach, compares wrist rolls at hover and contact height, then lowers each hand in small increments before translating the patches toward the aligned pose.

```sh
python -m sim.motion_trials --seed 92 --motions surface-drag --decisions 1 --front-distance .56 --matched-idle
```

On seed 92 the raised approach reached descent in all four configurations. The thumb-load guard stopped three descents and wrist contact stopped the fourth. On seed 91 at 0.64 m, the edge glide added 0.7 mm inward displacement on the toward start and declined an inward stroke on the other three. None entered the tray. [Four-family trial records](four-start-contact.jsonl)

## Planning the first palm contact

Run `python -m sim.motion_trials --seed 92 --motions palm-first --decisions 1 --front-distance .56 --matched-idle`. Each wrist compares 75 orientations using sampled points on its collision meshes and a 15 mm height grid from overhead depth. The arm approaches in segments and requests 1 mm of palm indentation followed by up to 12 mm of lateral travel. The grid describes the surface at survey time. Slab deflection, servo tracking and contact along the approach can change which link touches first.

On the seed 92 lengthwise start, both palms touched first. Their accepted impulses were 23.74 and 18.49 N·s over the trial, with zero measured thumb impulse. After withdrawal the slab was only 0.3 mm closer along the tray than its equal-time parked control. Three of the four starts returned to park, one triggered a wrist-contact stop, and none seated. [Trial records](palm-first.jsonl)

On a fresh seed, all four palm-first start families returned to park and the slab remained on top in each. [Fresh trial records](palm-first-fresh.jsonl)

## Approaching a lengthwise overhang from the short end

Use a left- or right-end initial stance facing the protruding face. The initial stance is supplied by the operator. An overhead depth survey estimates the lengthwise centre from the far lip and the measured slab length when the near lip is partly hidden. The G1 samples arm paths against the observed surface, the calibrated fixture and its own links. If simple approaches are obstructed, it searches both arms' joint space with RRT-Connect before sending joint references. The standing guard still monitors each executed tick.

```sh
python -m sim.motion_trials --seed 92 --families along --stance right-end --end-distance 1.04 --motions end-edge-glide --decisions 1 --matched-idle
python -m sim.motion_trials --seed 94 --families along --stance left-end --end-distance 1.07 --motions end-edge-glide end-edge-steer --decisions 3 --matched-idle
```

In the first replay the slab finished 19.5 mm closer along its length than the parked control and 14.9 mm farther off-centre across its width. On seed 94 three straight strokes reduced lengthwise error by 47.8 mm relative to passive settling but increased transverse error by 42.8 mm. Both hands withdrew. The contact audit on seed 94 attributed the loads to fingers and recorded zero palm impulse. The slab remained on top. Steering on seed 94 reduced the final transverse offset from 48.2 to 32.3 mm, while the absolute lengthwise offset increased from 55.0 to 64.0 mm. On two fresh straight-stroke starts at 1.07 m, seed 98 withdrew and seed 99 tripped the ankle-roll command guard. Neither entered the cavity.

[Short-end replay and equal-time parked comparison](../../assets/previews/astra-short-end-comparison.mp4) · [Standing trials, including rejected paths and protection stops](end-approach.jsonl)

### Caught-end inward stroke

Run `python -m sim.motion_trials --seed 51 --seeds 2 --families caught-end --motions push-and-tuck --decisions 2 --matched-idle`. For the mirrored trial use seed 53, one seed, `--stance right-end --end-distance .92`.

Both palms press near the raised short end. The controller requests inward travel from the camera-estimated offset and measures each palm's displacement from joint kinematics. After retracting, it skips a repeat if either palm covered less than half a request over 5 mm. The evaluation records the higher of the two corner samples at each of three cross sections, in order along the slab. Positive heights are above the rim.

All three trials withdrew with zero simulated thumb impulse. The palms moved 1.2–5.1 mm under requests of 23.5–28.3 mm. Five seconds after withdrawal the raised end was within 0.1 mm of the matched passive control in every trial. All three slabs still had one end up. [Trial records](caught-end-tuck.jsonl)

The current tuck commands small arm-joint changes around the loaded posture. It records the inward travel predicted by the local joint Jacobian and the travel measured after each command. It withdraws when either palm moves less than 1 mm per step. In the first stroke on seeds 51 and 52, the palms traveled 14–15 mm, compared with 4.7–5.1 mm under the earlier controller. In the mirrored seed 53, both palms moved 0.7 mm. All three slabs retained a raised end after release. The raised-end heights differed from the matched passive run by at most 0.1 mm. [Matched differential stroke trials](caught-end-differential.jsonl)

### Pushing a caught short face

For `end-edge-glide`, a raised end in the depth image now raises the approach above the rail. Wrist selection evaluates hand clearance at the planned waypoints and estimates where each rotated palm surface will meet the slab. The G1 still checks the executed motion at each physics step.

In four caught-end trials the G1 finished with both hands clear. Three trials showed identical final raised-end height to their passive controls at 0.1 mm resolution, including a mirrored trial where the stroke was outside reach. On seed 54, starting 0.90 m from the tray center, the slab moved 1.5 mm farther inward and its end was 0.7 mm lower than passive. Both palms carried load, asymmetrically. All four ends stayed caught. [End-face trial records](caught-face.jsonl)

### Standing palm slides

Run `python -m sim.motion_trials --seed 108 --motions palm-slide --decisions 1 --front-distance .56 --matched-idle`. Repeat with seed 109 and two decisions, then seed 110 with one decision and `--wide-starts`.

The controller uses depth to choose contact patches and joint feedback to measure each palm’s travel. Across the diagonal, toward, away and along starts, all 12 trials completed. The slab remained outside the cavity in all 12. On the first diagonal start both palms moved under load with zero thumb impulse during the stroke, yet the final horizontal slab position was within 0.1 mm of the hands-off comparison on each axis. [Standing palm-slide trials and matched comparisons](standing-palm-slide.jsonl)

### Probing an exposed long face

Run `python -m sim.motion_trials --seed 108 --seeds 2 --families toward --motions front-face-glide --decisions 2 --matched-idle --front-distance .635`. For the wide sweep use seed 110, one seed, all four families and `--wide-starts`.

The standing G1 chooses patches along the visible near face and rejects apparent edges created by arm occlusion. After approaching, it observes the face again, corrects from joint encoders and probes with each available palm. Each arm holds independently if a finger, wrist or arm link approaches the depth surface. The trial records signed slab impulse and simulated palm clearance for evaluation.

On seed 108 both hands corrected their approach to within 2 mm of the requested outside pose. The little fingers then approached the slab before the palms could bear load. Across three toward starts the active palms stopped 21–33 mm from the slab. The other three wide starts had no inward stroke to execute. All six runs ended hands clear with the same recorded slab pose and outcome as their matched hands-off controls. [Paired face trials](front-face-probe.jsonl)

#### Wrist and stance experiments

In local variants of the exposed-face probe, the standing G1 tracked the planned wrist rotation as well as palm position during the outside correction and loaded stroke. These runs used the existing 18 mm link clearance check. On toward seed 108 from 0.635 m, curling the fingers to 1.1 rad with thumb yaw 0.65 rad and pitch 0.15 rad brought the left palm within 7.1 mm of the slab. A lower initial stance with knees at 0.65 rad and ankle pitch at −0.29 rad reduced the gap to 2.8 mm, and knees at 0.70 rad reduced it to 1.5 mm. At 0.715 rad the palm came within 1.3 mm before a finger reached the clearance margin. At 0.725 rad the arm missed the outside waypoint. The right arm stayed parked in the three closest trials. The 0.65 rad stance missed the outside waypoint on seed 109 and had no reachable clear palm target on seed 110. All these variants measured zero palm impulse and reproduced the corresponding hands-off outcome.

When the next face-probe command would bring a finger or wrist within the clearance margin, the controller now checks smaller joint increments before holding that arm. The paired standard and wide runs use the same commands above. In the separate curled-finger run at 0.715 rad knee flexion, the shorter increments reduced the final left-palm gap from 1.3 mm to 0.1 mm. The slab still matched the hands-off pose and the palm impulse measured zero. [Shorter-increment trials](front-face-short-steps.jsonl)

A 5 mm higher target reported a −2.0 mm minimum geom distance to a narrow slab edge strip. The simulator registered no contact for that pair and no palm impulse. Contact and manipulation scores use the simulated impulses and released slab pose.

#### Native collision detection

The simulation requirements now pin MuJoCo 3.3.7. On the saved pose from the higher face target, the native solver measured 31.2 mm of clearance between the palm and the thin edge strip. Disabling native collision detection reproduced the legacy −2.0 mm distance signal. Both runs reported zero contact at that pose. [MuJoCo geom-distance documentation](https://mujoco.readthedocs.io/en/3.3.7/computation/index.html#geom-distance)

The measured 54° breakaway on the 50 mm timber strip reproduced on 3.2.7 and 3.3.7. Both release checks in `sim.check_rim_friction --material exact-fit --elliptic` also reproduced the same final heights. The legacy fixed-pelvis recovery benchmark hit the same shoulder speed guard in both versions.

Eight paired standing trials used front-face probes on seed 108 and wide palm slides on seed 110, with one run of each reset family for each motion. Two additional trials repeated the earlier toward edge glide at 0.56 m and the caught-end tuck. All ten withdrew with zero thumb impulse. The diagonal face probe recorded 98.2 N·s of left-palm impulse and finished within 0.7 mm of its hands-off comparison on both horizontal axes. All ten slabs remained unseated. [Native collision trials](native-collision-trials.jsonl)

#### Testing whether an upward stroke unloads the rim

In six MuJoCo 3.3.7 trials, experimental face probes added a short upward and inward stroke before withdrawal. The diagonal start at seed 108 loaded the left palm. A 25 mm rise with 12 mm inward travel delivered a sampled impulse of 40.8 N·s inward and 8.9 N·s downward during the added stroke. A 15 mm rise with 22 mm inward travel delivered 63.6 N·s inward and 20.7 N·s downward. The slab finished only 0.2–0.3 mm farther inward than its matched hands-off runs. Targets 29, 43 and 57 mm below the lip on the diagonal start produced zero palm load, as did the nominal-depth test on the toward start. [Upward-stroke trials](face-rise-experiments.jsonl)

The current short-end controller missed its reach target on seed 94 at 1.07 m with both MuJoCo versions. From 0.99 m on version 3.3.7 it loaded both palms and reduced the lengthwise error by 0.9 mm compared with hands off. Raising the stroke cap from 15 to 45 mm improved that result to 1.1 mm with load on the right palm. On seed 92, moving the initial right-end stance from 1.04 to 0.99 m restored contact and reduced the lengthwise error by 2.2 mm. All seven native-solver runs ended hands clear with the slab on top. [Short-end stance trials](short-end-stance-recheck.jsonl)

#### Rail clearance on away starts

The standing palm-slide planner now screens the forearm and hand against the rails at the hover and contact poses. It also checks a farther contact patch and includes a neighboring depth cell in its descent clearance estimate. In a wide away trial at seed 110, the earlier plan stopped approaching at the near rail. Screening the rail alone exposed wrist contact on two closer stances. With the padded depth check both trials withdrew before wrist contact. The palms still stopped 15–22 mm above the estimated slab surface and delivered zero load. A curled-finger experiment at 0.48 m also hit the stand with the hip, showing that a closer stance can introduce a whole-body constraint.

All six paired trials with the revised planner completed with hands clear. The diagonal, toward and along starts on seed 108 loaded both palms. The slab remained outside the cavity on all six trials. [Rail-clearance trials](rail-clearance-trials.jsonl)

#### Palm slides from a short end

Run `python -m sim.motion_trials --seed 110 --families away --wide-starts --motions palm-slide --stance right-end --end-distance .90 --decisions 1 --matched-idle`. Short-end palm slides choose their visible patches in the stance frame and calculate the correction in the tray frame. The short-end descent uses shorter joint steps and checks nearby depth cells for finger and wrist clearance.

On the wide away start from the right end at 0.90 m, the first decision delivered 6.78 N·s of left-palm load, including 1.33 N·s during the slide. The trial ended with hands clear and the slab 0.1 mm farther from the cavity than in the hands-off comparison. A second decision from the same start hit the left-wrist contact guard during descent. At 0.96 m, the right-end tests completed across all four wide reset families with zero palm impulse. The mirrored left-end away trial also completed with zero palm impulse. None of the seven trials seated the slab. [Short-end palm-slide trials](short-end-palm-slide.jsonl)

On short-end repeat attempts the palm-slide controller filters the parked and hover depth images against a rendered robot and empty fixture. It combines both observations for clearance around occlusions. The mask uses the simulated base pose as the localization estimate, measured joint positions and the calibrated camera. It uses no slab pose from the simulator. Run the short-end command above with `--decisions 2` to reproduce the repeat.

On seed 110 from 0.90 m, the first decision again delivered 6.78 N·s of left-palm impulse. The refreshed second descent withdrew at the clearance check after the original repeat had triggered the wrist guard. The slab ended 0.1 mm farther from the cavity than in the hands-off run. All three paired away trials withdrew with hands clear and the slab outside the cavity. [Depth-refresh trials](short-end-depth-refresh.jsonl)

When a short-end slide finds a clear plan for only one palm, it holds the other arm in its parked pose during planning, descent and withdrawal. On the right end at 0.96 m with seed 110, the wide diagonal start found only a right-palm plan. The controller attempted it and withdrew with zero palm load. A separate wide away experiment on seed 109 used a stance shifted 0.10 m across the tray and also found only a right-palm plan. Every commanded joint reference on the parked arm remained constant. All five paired trials completed hands clear. None recorded palm load or improved the released slab position. [Single-palm fallback trials](short-end-single-palm.jsonl)

#### Finishing a caught near edge

Use `python -m sim.motion_trials --seed 51 --families caught-near --motions palm-tuck --front-distance .56 --decisions 3 --matched-idle`. The fixture starts with the far edge inside the cavity and the near edge raised. Seeds 52 and 53 repeat the test from 0.58 m and 0.60 m. Strict seating after withdrawal is the completion check because the RL branch's broader in-cavity score already includes this initial state.

The standing finishing motion detects the two edge heights from depth. It approaches the raised near edge using the palm-slide clearance planner, then requests a short downward-and-inward stroke from the encoder-measured grip. Both palms carried load in all three trials, with zero thumb impulse. The maximum per-section height difference from hands off was 0.2 mm in the direction of seating. No slab seated. The earlier fixed-base replay used substantially higher normal loads. Its direct press also triggered the standing shoulder-speed guard when tried without the incremental joint approach. [Standing finishing trials](caught-near-tuck.jsonl)

A follow-up sweep tried force application farther inside the opening, using visible patch insets of 100–230 mm from the near lip. It also tested a 65 mm hover, closer planted stances, initial waist lean, and alternative arm configurations for inverse kinematics. All 18 variants withdrew with zero palm impulse and matched hands-off settlement. In the instrumented 160 mm inset run, 636 of 810 candidates missed the hover target and 170 failed hover clearance. Three more failed at contact. The only eligible wrist pose belonged to the original reference patch 200 mm toward the near edge from tray centre. No inner target passed. [Inner-patch trials](caught-near-inner-patches.jsonl)

#### Transferring the archived short-end tuck

The archived fixed-base tuck used a short-end stance and a different caught-edge fixture from the standing near-edge test above. We replayed its arm targets on the original short-end fixture with the current joint and contact guards, on both fixed and floating bases. Quintic interpolation limited joint speed. The firm and cut-face archives both hit the 2 mm thumb-to-thumb clearance limit before slab contact.

Adding a 0.08 rad shoulder spread let both palms carry load on the floating base. With fingers preshaped to 0.20 rad and wrist pitch trimmed by −0.12 rad, peak sampled palm loads reached 9.64 and 9.66 N. That run reached waypoint 19 before 25 mm of foot drift triggered the balance guard. With the same trim and a fixed base, the hand-contact guard stopped the run at waypoint 15 as right-hand load crossed 30 N. Adjusting the trim or slowing the replay did not remove the balance limit. The 20 replay attempts stopped at a guard and none seated the slab. [Guarded archive-transfer trials](guarded-archive-transfer.jsonl)

The last half-second of the original floating-base stop showed both ankles rising and moving back. The loaded heel contact locations shifted about 1–2 mm while ankle displacement approached 25 mm. Bounding the requested centre of pressure reduced ankle drift in the archived cut-face replay, but the pelvis then reached its tilt limit. Adding late hip feedback and encoder-based finger yielding kept drift below 4 mm in one replay through waypoint 19, where the pelvis still crossed the tilt limit. All variants retained the existing contact and balance guards. None seated. [Standing balance experiments](guarded-balance-experiments.jsonl)

#### Slab-force diagnostic and target-tray scoring

In an offline mechanics sweep we applied short force pulses directly to slab pads. These runs diagnose the contact model and do not exercise robot actuators. None of 1,074 pulses checked across six reset families passed strict seating. On the toward start, an inward and downward pulse moved the transverse offset from −94.0 mm hands off to −12.9 mm after release. On the away start, an inward and upward pulse moved it from +70.8 mm to −0.6 mm. Both final poses remained on top.

The previous height-only score labeled 17 low poses seated, including cases that reached the neighboring tray. The coarse score now requires support from the intended backing for seated and caught-edge outcomes, and reports exclusive support from the second backing as `wrong tray`. The strict footprint and backing checks still govern final seating. Both intended raised-edge fixtures continued to initialize and score after the change. [Selected mechanics results with their original height-only scores](slab-force-diagnostic.jsonl)

### Centered slab with both ends caught

Run `python -m sim.check_rim_friction --material exact-fit --elliptic --panel panel_1` to measure the two ends and centre in the receiving tray frame. It also reports the worst underside error and the load carried by the backing and each rail. The 25 mm release left the centre 0.25 mm below the rim and both ends 12.08 mm above it after five seconds. The two short rails still carried 5.88 N of the slab's weight. A flat slab initialized against the backing passed the strict check under gravity.

Add `--tap-peak-n 30` for ten 200 ms downward pulses at 15 N per outer pad. The first pulse targets the middle and later pulses target the highest section. After five seconds with the forces removed, the worst underside error was 0.03 mm and the backing carried 14.50 N. The same timeline at `--tap-peak-n 0` left 10.41 mm of underside error. In the exploratory sweep, 100 ms pulses at the same peak load left 3.13 mm of error. These loads act directly on the slab. They give the robot harness a tap duration and placement to test with RGB-D, measured hand loads, and the existing balance guards.

Run `python -m sim.motion_trials --seed 0 --families caught-both-ends --motions end-palm-tap --decisions 3 --matched-idle` to test the same centered release with a standing G1. Use `mjpython` on macOS. At reset both ends are 11.7 mm proud and the middle is 0.3 mm below the rim. The trial records strict seating after the arms return to park and the slab settles for five seconds. With the matched control, `seat_gained_vs_idle` requires the active trial to pass this check and the parked trial to fail it.

From the left short end at 0.98 m, the controller estimated a 10.6 mm rise but found no clear two-palm contact pose. The active and parked runs both finished with the ends 9.2 mm proud and zero palm impulse. Preliminary trials at 0.93 m and 0.98 m eventually sat flush under gravity alone during longer approach and withdrawal sequences. Both matched parked runs seated at the same elapsed times. Four hand postures at 0.98 m and 1.04 m yielded no feasible palm poses under the current clearance checks. The short-end approach on this shallow catch delivered no taps.

For a corner approach along the long side, add `--stance front --front-offset -.40 --front-distance .56`. The offset is the initial planted position along the tray. Both hands are planned, and an arm stays parked when its patch has no clear plan. The controller can lift and move inward when a rail blocks the descent. On the 25 mm release, both the near long rail and the adjacent short rail obstructed the left hand base. After two retries the short rail still obstructed the little finger. The active and idle runs eventually seated with zero hand contact.

Add `--centered-release-height .050` for a higher catch that stays raised longer. The slab starts with both ends 46.3 mm proud after the five-second reset. With the corner approach, three decisions yielded 2.16 N·s of left palm impulse, zero thumb impulse, and a peak sampled normal load of 1.42 N. After withdrawal the active ends were 9.4 and 9.5 mm proud against 9.5 and 9.5 mm hands off. A larger 200 ms joint increment gave no improvement and was dropped. From the short end, the original guarded pat reached both palms with zero thumb impulse, but its peak sampled load was only 0.58 N per hand. Neither approach achieved strict seating.

### Incremental short-end press

Run `python -m sim.motion_trials --seed 0 --families caught-both-ends --motions push-and-press --centered-release-height .050 --end-distance .93 --decisions 8 --matched-idle`. This uses the short-end pat approach, then requests up to 25 mm downward and 6 mm inward through bounded joint increments. It uses RGB-D and encoders for the motion. Simulation contact loads are logged separately and the existing guard checks every physics tick. While the depth image still shows an aligned raised end, the controller keeps the press posture. This prevents the premature horizontal shove that tripped the thumb-to-thumb guard in longer trials.

From the left end, both hands loaded the slab with zero measured thumb impulse. The largest sampled normal loads were 3.55 and 3.54 N during the first press. The pressed end finished 23.0 mm proud after withdrawal against 26.7 mm hands off. The opposite end remained 26.6 mm proud. The third stroke carried no palm impulse and the depth estimate declared the end level even though the outer section remained raised. Strict seating still failed.

The mirrored right-end run with `--stance right-end` also withdrew cleanly with zero thumb impulse. It peaked at 3.36 N and left the pressed end 23.3 mm proud against 26.7 mm hands off. In both runs the untouched end differed from its baseline by about 0.1 mm.

The press now estimates the raised tip from a narrow outer depth stripe and keeps the inner band for hand approach height. In the left-end trial the third withdrawal showed a 22.5 mm crest while the approach-band median was 10.2 mm. The revised controller continued to observe and press that end. Both mirrored 50 mm release trials ultimately passed strict seating. The matched parked trials also seated by 161.7 simulated seconds, so this terminal outcome does not establish a seating gain.

Paired release checkpoints compare the active and parked geometries after every retreat. From the left, the first release at 25.3 simulated seconds showed 37.5 mm at the pressed end against 41.9 mm hands off. At the final release checkpoint, 156.7 seconds, the active end was still 3.0 mm proud and the parked run had already passed strict seating. Both passed by the end of the final wait. Shorter approach and return timings and lower planted stances were tested on the left. None produced a strict seat while the equal-time parked slab was still raised.

The higher 75 mm release also passed at the end of both active and parked runs. The first stroke carried measurable palm impulse and the later strokes carried none, despite continued depth progress.

### Clearance at the shallow finish

The short-end press logs the estimated gap from each palm and the nearest non-palm link to the depth surface, before and after the stroke. These readings use the pre-approach depth image and encoder-derived link positions. On the shallow 25 mm release, the first stroke at 0.93 m left the palm gaps at 26.1 and 27.0 mm, with zero applied palm impulse. Tests with a 45 mm downward request and shorter stance distances of 0.86 m and 0.89 m still stopped near the short rail. At 0.80 m and 0.83 m the closer planted approaches triggered hip-to-stand contact stops.

A deeper 117 mm release started 49.9 mm proud at both ends after the five-second reset. Four presses reduced the near end to 20.4 mm, compared with 23.4 mm hands off. The fourth press delivered zero palm impulse. The far end differed from idle by 0.1 mm and both trials failed strict seating.

On the 50 mm release, the first unloaded third stroke ended 9.6 and 10.2 mm above the sampled surface. Later unloaded strokes ended progressively farther from it. The last two attempted strokes were obstructed by the wrist pitch link at the short rail. Trial subdivisions down to one eighth of the joint increment could not clear the rail. Longer strokes, inboard targets, and the closer stance variants did not restore late palm contact, so the production stroke and clearance limits remain as tested for the earlier loaded press.

### Demo clips and oblique standing trials

- [Complete two-hand insertion](../../assets/previews/astra-cut-face-tuck.mp4) used a fixed-base G1 in MuJoCo.
- [Standing G1 against hands off](../../assets/previews/astra-standing-caught-near-comparison.mp4) shows guarded palm contact and withdrawal. The edge stays caught.

Use `--end-lateral-offset -.40 --heading-offset-deg 48 --end-distance .85` with `--stance left-end` to reproduce the oblique planted stance. The four wide-start families finished without strict seating. On the wide toward case, halving and then taking one eighth of a descent increment brought the right palm's depth-based gap from 1.7 mm to −1.2 mm while keeping the existing clearance checks. Measured palm impulse was zero and the slab matched the hands-off result.
