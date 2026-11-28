"""G1 alignment trials from a fixed long-side or short-end stance."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .front_skills import SKILLS, press_high_patches
from .g1_scene import G1Scene, RIM, add_robot
from .panel_scene import scene_xml, set_rim_test_solver, vec
from .reach_demo import model_directory

KINDS = ("diagonal", "toward", "away", "along")


def sample_pose(rng, kind, *, wide=False):
    scale = 1.6 if wide else 1.0
    signs = rng.choice([-1, 1], size=2)
    along, across = rng.uniform(-.05, .05), rng.uniform(-.06, .04)
    yaw = signs[0] * rng.uniform(0, 6)
    if kind == "diagonal":
        yaw = signs[0] * rng.uniform(10, 30*scale)
    elif kind == "toward":
        across = -rng.uniform(.06, .22)
    elif kind == "away":
        across = rng.uniform(.05, .15*scale)
    elif kind == "along":
        along = signs[1] * rng.uniform(.06, .20*scale)
    else:
        raise ValueError(kind)
    return along, across, np.radians(yaw)


class FrontGym(G1Scene):
    def __init__(self, friction, *, camera_background=False, stance="front", gentle=False,
                 hand="both", end_distance=.84, rim_height=RIM, standing=False,
                 front_distance=.60625, front_offset=0., damp_slab=True,
                 end_lateral_offset=0., heading_offset_deg=0.):
        self.rim = rim_height
        self.enabled_hands = {"both": (0, 1), "left": (0,), "right": (1,)}[hand]
        self.gentle = gentle
        self.waypoint_ticks = 330 if gentle else 180
        self.stance = stance
        self.front_offset = front_offset
        self.heading_offset_deg = heading_offset_deg
        self.camera_background = camera_background
        self.background_depth = None
        xml = scene_xml(self.rim, material="exact-fit")
        add_robot(xml, model_directory(None))
        pelvis = xml.find(".//body[@name='pelvis']")
        if standing:
            pelvis.insert(0, ET.Element("freejoint", name="g1_root"))
        xyz = np.fromstring(pelvis.get("pos"), sep=" ")
        station = np.fromstring(xml.find(".//body[@name='panel_1']").get("pos"), sep=" ")
        positions = {
            "front": (station[0]+front_offset, station[1]-front_distance),
            "left-end": (-end_distance, station[1]+end_lateral_offset),
            "right-end": (end_distance, station[1]+end_lateral_offset),
        }
        quaternions = {"front": [2**-.5, 0, 0, 2**-.5], "left-end": [1, 0, 0, 0],
                       "right-end": [np.cos(np.pi/2), 0, 0, np.sin(np.pi/2)]}
        xyz[:2] = positions[stance]
        pelvis.set("pos", vec(xyz))
        rotation = quaternions[stance]
        if heading_offset_deg:
            half_angle = np.radians(heading_offset_deg)/2
            cosine, sine = np.cos(half_angle), np.sin(half_angle)
            w, _, _, z = rotation
            rotation = [cosine*w-sine*z, 0., 0., sine*w+cosine*z]
        pelvis.set("quat", vec(rotation))
        for pair in xml.findall("./contact/pair"):
            if "_rail_" in pair.get("geom1"):
                pair.set("friction", f"{friction} {friction} .01 .001 .001")
        ET.SubElement(xml.find("worldbody"), "camera", name="survey", pos="0 -.33 2.5",
                      xyaxes="1 0 0 0 1 0", fovy="51")
        super().__init__(mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")))
        if gentle:
            arms = np.concatenate(self.arm)
            self.model.actuator_gainprm[arms, 0] *= .3
            self.model.actuator_biasprm[arms, 1] *= .3
            self.model.actuator_biasprm[arms, 2] *= np.sqrt(.3)
        if gentle and damp_slab:
            for joint, body in enumerate(self.model.jnt_bodyid):
                if self.model.body(body).name.startswith(("section_", "pad_")):
                    self.model.dof_damping[self.model.jnt_dofadr[joint]] *= 2.5
        self.robot_geoms = set(np.flatnonzero(self.model.geom_bodyid >= self.model.body("pelvis").id))
        self.tray_geoms = {g for g in range(self.model.ngeom) if self.model.geom(g).name.startswith("panel_")}
        self.target = self.model.body("panel_1").pos[:2].copy()

    def advance(self, ticks):
        for _ in range(ticks):
            if self.joint_guard.standing is None:
                self.data.qfrc_applied[self.robot_dofs] = self.data.qfrc_bias[self.robot_dofs]
            else:
                self.joint_guard.standing.stabilize(self.data)
            self.joint_guard.step(self.data)
        mujoco.mj_forward(self.model, self.data)
        if self.data.warning.number.any():
            raise RuntimeError("MuJoCo warning")

    def reset_case(self, rng, kind, *, wide=False, centered_release=.025):
        for _ in range(1 if kind == "caught-both-ends" else 40):
            self.joint_guard.reset()
            mujoco.mj_resetData(self.model, self.data)
            q = self.model.joint("slab_free").qposadr[0]
            if kind == "caught-end":
                sign = -1 if self.stance == "left-end" else 1
                tilt = -sign*rng.uniform(.15, .23)
                along, across = sign*rng.uniform(.008, .035), rng.uniform(-.001, .001)
                # Place the far bottom corner at the backing, then let contact settle.
                z = self.rim-.116 + .605*abs(np.sin(tilt)) + .058*np.cos(tilt)
                self.data.qpos[q:q+7] = [*(self.target+[along, across]), z,
                                         np.cos(tilt/2), 0, np.sin(tilt/2), 0]
            elif kind == "caught-both-ends":
                # Reproduce the centered release from the rim mechanics bench.
                half_depth = self.model.geom("panel_1_long_rail_1").size[2]
                self.data.qpos[q:q+7] = [*self.target, self.rim + centered_release - half_depth, 1., 0., 0., 0.]
            elif kind == "caught-near":
                tilt = rng.uniform(.26, .34)
                offset = [rng.uniform(-.005, .005), rng.uniform(-.025, -.004)]
                # Far bottom edge rests near the backing while the near edge
                # overhangs the rail. Gravity settles the flexible slab.
                z = self.rim-.116 + .25875*np.sin(tilt) + .058*np.cos(tilt)
                self.data.qpos[q:q+7] = [*(self.target+offset), z,
                                         np.cos(tilt/2), -np.sin(tilt/2), 0., 0.]
            else:
                along, across, yaw = sample_pose(rng, kind, wide=wide)
                self.data.qpos[q:q+7] = [*(self.target + [along, across]), self.rim+.068,
                                         np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            self.data.ctrl[self.pitch] = 0. if self.joint_guard.standing else .20
            for side, sign in enumerate((1, -1)):
                self.data.ctrl[self.arm[side]] = [-1.55, sign*.35, 0, 1.05, 0, 0, 0]
            self.data.qpos[self.qpos_addresses] = self.data.ctrl
            if self.joint_guard.standing:
                self.joint_guard.standing.initialize(self.data)
            mujoco.mj_forward(self.model, self.data)
            self.advance(2500 if kind == "caught-both-ends" else 500)
            expected = {"caught-end": "in, one end up", "caught-near": "near edge up"}.get(kind, "on top")
            score = self.score()
            if kind == "caught-both-ends":
                left, middle, right = score["section_peak_above_rim_mm"]
                backing = self.model.geom("panel_1_backing").id
                supported = any(backing in contact.geom and self.slab_geoms.intersection(contact.geom)
                                for contact in self.data.contact)
                valid = supported and score["aligned"] and min(left, right) > 5. and abs(middle) < 2.
            else:
                valid = score["outcome"] == expected
            if valid and not any(self.touching()):
                self.ik.qpos[:] = self.data.qpos
                self.park = self.data.ctrl.copy()
                self.orientation = np.tile(np.array([[0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]]), (2,1,1))
                if self.stance != "front":
                    sign = 1 if self.stance == "left-end" else -1
                    self.orientation[:] = [[0., -sign, 0.], [0., 0., -sign], [1., 0., 0.]]
                return
        raise RuntimeError(f"No valid {kind} start")

    def survey(self, renderer, *, mask_robot=False):
        """Estimate the slab rectangle from calibrated camera colour and metric depth."""
        opts = mujoco.MjvOption()
        opts.sitegroup[:] = 0
        if self.camera_background and self.background_depth is None:
            # A one-time calibration photograph of the empty fixture with parked arms.
            empty = mujoco.MjData(self.model)
            empty.qpos[self.qpos_addresses] = self.park
            empty.qpos[self.model.joint("slab_free").qposadr[0]] += 4.
            mujoco.mj_forward(self.model, empty)
            renderer.enable_depth_rendering()
            renderer.update_scene(empty, camera="survey", scene_option=opts)
            self.background_depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera="survey", scene_option=opts)
        rgb = renderer.render().astype(float)
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        if mask_robot:
            # Project the encoder-conditioned robot into the calibrated camera.
            # Move the slab out of the reference depth image.
            reference = mujoco.MjData(self.model)
            reference.qpos[self.qpos_addresses] = self.data.qpos[self.qpos_addresses]
            if self.joint_guard.standing:
                root = self.model.joint("g1_root").qposadr[0]
                reference.qpos[root:root+7] = self.data.qpos[root:root+7]
            reference.qpos[self.model.joint("slab_free").qposadr[0]] += 4.
            mujoco.mj_forward(self.model, reference)
            renderer.update_scene(reference, camera="survey", scene_option=opts)
            # Compare to the projected robot and empty fixture. A closer
            # sample can still be insulation occluding the modeled robot.
            reference_depth = renderer.render()
            # Reserve one pixel around the modeled silhouette for small
            # projection differences at a depth discontinuity.
            padded = np.pad(reference_depth, 1, mode="edge")
            robot_and_fixture_depth = np.lib.stride_tricks.sliding_window_view(
                padded, (3, 3)).min(axis=(-1, -2))
        camera = self.model.camera("survey")
        rows, cols = np.indices(depth.shape)
        h, w = depth.shape
        focal = h / (2 * np.tan(np.radians(camera.fovy[0]) / 2))
        x = camera.pos[0] + (cols + .5 - w/2)*depth/focal
        y = camera.pos[1] - (rows + .5 - h/2)*depth/focal
        z = camera.pos[2] - depth
        red, green, blue = rgb.transpose(2, 0, 1)
        mask = (red > blue*1.12) & (green > blue*1.04) & (z < self.rim+.24)
        if mask_robot:
            mask &= depth < robot_and_fixture_depth-.008
        bounds = [1, 99]
        if self.camera_background:
            mask &= ((self.background_depth-depth > .006) & (z > self.rim-.118)
                     & (abs(x-self.target[0]) < .92) & (abs(y-self.target[1]) < .58))
            bounds = [.5, 99.5]
        else:
            mask &= z > self.rim-.012
        if mask.sum() < 600:
            raise ValueError("Insufficient visible insulation")
        points = np.column_stack((x[mask], y[mask]))
        axes = np.linalg.eigh(np.cov(points.T))[1][:, ::-1]
        projection = points @ axes
        lo, hi = np.percentile(projection, bounds, axis=0)
        center = axes @ ((lo+hi)/2)
        yaw = (np.arctan2(axes[1,0], axes[0,0]) + np.pi/2) % np.pi - np.pi/2
        return center, yaw, points, z[mask]

    def move(self, goals, ticks=None, *, orientation=None, error_limit=None, increment=None):
        if ticks is None:
            ticks = self.waypoint_ticks
        self.ik.qpos[:] = self.data.qpos
        command = self.park.copy()
        for side in self.enabled_hands:
            goal = goals[side]
            if goal is not None:
                rotations = self.orientation if orientation is None else orientation
                self.solve_palm(side, goal, rotations[side])
                arm = self.arm[side]
                command[arm] = self.ik.qpos[self.qpos_addresses[arm]]
        return self.move_joints(command, ticks, increment=increment, error_limit=error_limit)

    def move_joints(self, command, ticks, *, increment=None, error_limit=None, slab_impulse=None):
        start = self.data.ctrl.copy()
        if increment is not None:
            command = start + np.clip(command-start, -increment, increment)
        arms = np.concatenate([self.arm[side] for side in self.enabled_hands])
        tracking_ticks = 0
        for t in range(ticks):
            if increment is not None:
                u = (t+1)/ticks
                blend = u**3*(10-15*u+6*u*u)
            elif self.gentle:
                u = min(1., (t+1)/(.9*ticks))
                blend = u*u*(3-2*u)
            else:
                blend = min(1., (t+1)/(ticks*.8))
            self.data.ctrl[:] = start + blend*(command-start)
            if error_limit is not None:
                measured = self.data.qpos[self.qpos_addresses[arms]]
                error = self.data.ctrl[arms] - measured
                tracking_ticks = tracking_ticks + 1 if np.max(abs(error)) > error_limit else 0
                self.data.ctrl[arms] = measured + np.clip(error, -error_limit, error_limit)
            self.advance(1)
            if t % 5 == 0:
                load = np.zeros(2)
                tray = 0.
                wrench = np.empty(6)
                for i, contact in enumerate(self.data.contact):
                    a, b = contact.geom
                    if a in self.slab_geoms or b in self.slab_geoms:
                        hand = b if a in self.slab_geoms else a
                        for side in range(2):
                            if hand in self.hand_geoms[side]:
                                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                                load[side] += wrench[0]
                                if slab_impulse is not None:
                                    # MuJoCo reports the force on geom two. Keep the
                                    # signed world impulse received by the insulation.
                                    force = contact.frame.reshape(3,3).T @ wrench[:3]
                                    weight = min(5, ticks-t) * self.model.opt.timestep
                                    slab_impulse[side] += weight * (force if b in self.slab_geoms else -force)
                    elif ((a in self.robot_geoms and b in self.tray_geoms) or
                          (b in self.robot_geoms and a in self.tray_geoms)):
                        mujoco.mj_contactForce(self.model,self.data,i,wrench)
                        tray += wrench[0]
                self.peak_hand = np.maximum(self.peak_hand, load)
                self.peak_tray = max(self.peak_tray, tray)

            if tracking_ticks >= 25:
                return t+1
        return ticks

    def drag(self, renderer, *, observation=None, contact=(.17, -.215), lift=0., indentation=.028, travel_gain=1., active_side=None):
        self.peak_hand = np.zeros(2)
        self.peak_tray = 0.
        center, yaw, pixels, heights = self.survey(renderer) if observation is None else observation
        dest = self.target + [0, -.012]
        # Two contacts near the accessible long edge. Rotate the hand pair
        # about the observed centre while translating toward the cavity.
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c,-s],[s,c]])
        half_span, near_edge = contact
        local = np.array([[-half_span, near_edge],[half_span, near_edge]])
        start = local @ rotation.T + center
        shift = np.clip(travel_gain * (dest + local - start), -.14, .14)
        top = np.percentile(heights, 90)
        local_z = []
        for point in start:
            nearby = np.linalg.norm(pixels-point, axis=1) < .04
            local_z.append(np.median(heights[nearby]) if nearby.sum() >= 5 else top)
        contact_z = np.maximum(self.rim-.015, np.array(local_z)-indentation)
        hover = [top+.13]*2
        for xy, zs in ((start,hover),(start,contact_z),(start+shift,contact_z+lift),(start+shift,hover)):
            targets = [np.r_[point,z] for point,z in zip(xy,zs)]
            if active_side is not None:
                targets[1-active_side] = None
            self.move(targets)
        self.move([None,None])
        return dict(active_side=active_side, camera_offset_mm=((center-self.target)*1000).round(1).tolist(),
                    camera_yaw_deg=round(np.degrees(yaw),1), peak_hand_N=self.peak_hand.round(1).tolist(),
                    peak_tray_N=round(self.peak_tray,1))

    def score(self):
        slab = self.data.body("slab")
        along, across = slab.xpos[:2] - self.target
        rotation = slab.xmat.reshape(3, 3)
        yaw = (np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])) + 90) % 180 - 90
        rows = []
        for section in (0, 6, 12):
            points = []
            for col, sign in ((0,-1), (2,1)):
                g = self.data.geom(f"pad_surface_{section}_{col}")
                size = self.model.geom(g.id).size
                points.append(g.xpos + g.xmat.reshape(3,3) @ [0,sign*size[1],size[2]])
            rows.append([p[2]-self.rim for p in sorted(points,key=lambda p:p[1])])
        h = np.asarray(rows)
        support = {
            b if a in self.slab_geoms else a
            for a, b in (contact.geom for contact in self.data.contact)
            if a in self.slab_geoms or b in self.slab_geoms
        }
        target_backing = self.model.geom("panel_1_backing").id in support
        other_backing = self.model.geom("panel_2_backing").id in support
        if h[1].mean() < -.15 or abs(along) > .9 or abs(across) > .7:
            outcome = "off"
        elif other_backing and not target_backing:
            outcome = "wrong tray"
        elif h.max() < .02 and target_backing:
            outcome = "seated"
        elif target_backing and h[1].max() < .02 and min(h[0].max(),h[2].max()) < .02:
            outcome = "in, one end up"
        elif target_backing and h[:,1].max() < .03 and h[:,0].min() > .05:
            outcome = "near edge up"
        elif target_backing and h[:,0].max() < .03 and h[:,1].min() > .05:
            outcome = "far edge up"
        else:
            outcome = "on top"
        ready = abs(along)<=.02 and -.04<=across<=.005 and abs(yaw)<=3
        return dict(along_mm=round(along*1000,1), across_mm=round(across*1000,1),
                    yaw_deg=round(yaw,1), aligned=bool(ready), outcome=outcome,
                    section_peak_above_rim_mm=(1000*h.max(axis=1)).round(1).tolist(),
                    strict_seat=bool(self.check_seating("panel_1")[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--friction", type=float, default=1.4)
    parser.add_argument("--sweeps", type=int, default=0)
    parser.add_argument("--idle", action="store_true", help="Park for the same sweep duration")
    parser.add_argument("--skill", choices=SKILLS, default="repeated-drag")
    parser.add_argument("--finish-presses", type=int, default=0,
                        help="Follow alignment with RGB-D guided downward presses")
    parser.add_argument("--press-roll", type=float, choices=(0., -12.), default=-12.,
                        help="Mirrored wrist roll in degrees during the finishing presses")
    parser.add_argument("--standing", action="store_true", help="Use unactuated floating pelvis and closed-loop ankle balance")
    parser.add_argument("--elliptic", action="store_true", help="Use the RL branch contact solver")
    parser.add_argument("--camera-background", action="store_true", help="Segment against a calibrated empty-tray depth image")
    parser.add_argument("--stance", choices=("front", "left-end", "right-end"), default="front")
    parser.add_argument("--case", choices=KINDS, help="Run just one of the four start families")
    parser.add_argument("--gentle", action="store_true", help="Use softer arm drives, shorter sweeps and more slab damping from a short end")
    parser.add_argument("--hand", choices=("left", "right", "both"), default="both",
                        help="Park the unselected arm throughout the trial")
    parser.add_argument("--end-distance", type=float, metavar="METRES",
                        help="Initial pelvis distance along the tray from its centre (default 0.84 m)")
    parser.add_argument("--rim-height", type=float, default=RIM, help="Calibrated floor-to-rim height in metres")
    args = parser.parse_args()
    if not np.isfinite(args.rim_height) or args.rim_height <= .18:
        parser.error("The tray and support must fit above the floor")
    if args.end_distance is not None and (args.stance == "front" or not np.isfinite(args.end_distance) or args.end_distance <= 0):
        parser.error("Use a positive finite end distance and a short-end stance")
    end_distance = .84 if args.end_distance is None else args.end_distance
    if args.skill == "guarded-end-push" and not args.gentle:
        parser.error("Use --gentle with the guarded short-end skill")
    if args.gentle and args.stance == "front":
        parser.error("The gentle profile is calibrated for the end-push skill")
    if not args.idle and (args.stance != "front") != (args.skill in ("end-push", "guarded-end-push")):
        parser.error("Use end-push from the left-end or right-end stance")
    if args.finish_presses and args.stance != "front":
        parser.error("Finishing presses require the front stance")
    if min(args.sweeps, args.finish_presses) < 0 or not np.isfinite(args.friction) or args.friction <= 0:
        parser.error("Require nonnegative sweeps and finite positive friction")
    sim = FrontGym(args.friction, camera_background=args.camera_background, stance=args.stance, gentle=args.gentle, hand=args.hand, end_distance=end_distance, rim_height=args.rim_height, standing=args.standing)
    if args.elliptic:
        set_rim_test_solver(sim.model)
    for kind in (KINDS if args.case is None else (args.case,)):
        sim.reset_case(np.random.default_rng(args.seed), kind)
        start = sim.score()
        reads = []
        presses = []
        if args.idle:
            sim.advance((args.sweeps + args.finish_presses) * 5 * sim.waypoint_ticks)
        elif args.sweeps or args.finish_presses:
            with mujoco.Renderer(sim.model, height=360, width=540) as renderer:
                reads = SKILLS[args.skill](sim, renderer, args.sweeps)
                presses = press_high_patches(sim, renderer, args.finish_presses, roll=args.press_roll)
        sim.advance(2500)
        print(json.dumps(dict(kind=kind, standing=args.standing, rim_height_m=args.rim_height, end_distance_m=end_distance if args.stance != "front" else None, hand=args.hand, gentle=args.gentle, stance=args.stance, skill=args.skill, seed=args.seed, friction=args.friction, elliptic=args.elliptic, camera_background=args.camera_background, idle=args.idle, start=start, camera=reads, presses=presses, final=sim.score())),flush=True)


if __name__=="__main__":
    main()
