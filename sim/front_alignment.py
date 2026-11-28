"""Front-stance G1 alignment trials matching the RL branch's four start families."""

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


def sample_pose(rng, kind):
    signs = rng.choice([-1, 1], size=2)
    along, across = rng.uniform(-.05, .05), rng.uniform(-.06, .04)
    yaw = signs[0] * rng.uniform(0, 6)
    if kind == "diagonal":
        yaw = signs[0] * rng.uniform(10, 30)
    elif kind == "toward":
        across = -rng.uniform(.06, .22)
    elif kind == "away":
        across = rng.uniform(.05, .15)
    elif kind == "along":
        along = signs[1] * rng.uniform(.06, .20)
    else:
        raise ValueError(kind)
    return along, across, np.radians(yaw)


class FrontGym(G1Scene):
    def __init__(self, friction):
        xml = scene_xml(RIM, material="exact-fit")
        add_robot(xml, model_directory(None))
        pelvis = xml.find(".//body[@name='pelvis']")
        xyz = np.fromstring(pelvis.get("pos"), sep=" ")
        xyz[:2] = [0, -.94]
        pelvis.set("pos", vec(xyz))
        pelvis.set("quat", vec([2**-.5, 0, 0, 2**-.5]))
        for pair in xml.findall("./contact/pair"):
            if "_rail_" in pair.get("geom1"):
                pair.set("friction", f"{friction} {friction} .01 .001 .001")
        ET.SubElement(xml.find("worldbody"), "camera", name="survey", pos="0 -.33 2.5",
                      xyaxes="1 0 0 0 1 0", fovy="51")
        super().__init__(mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")))
        self.robot_geoms = set(np.flatnonzero(self.model.geom_bodyid >= self.model.body("pelvis").id))
        self.tray_geoms = {g for g in range(self.model.ngeom) if self.model.geom(g).name.startswith("panel_")}
        self.target = self.model.body("panel_1").pos[:2].copy()

    def advance(self, ticks):
        for _ in range(ticks):
            self.data.qfrc_applied[self.robot_dofs] = self.data.qfrc_bias[self.robot_dofs]
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        if self.data.warning.number.any():
            raise RuntimeError("MuJoCo warning")

    def reset_case(self, rng, kind):
        for _ in range(40):
            mujoco.mj_resetData(self.model, self.data)
            along, across, yaw = sample_pose(rng, kind)
            q = self.model.joint("slab_free").qposadr[0]
            self.data.qpos[q:q+7] = [*(self.target + [along, across]), RIM+.068,
                                     np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
            self.data.ctrl[self.pitch] = .20
            for side, sign in enumerate((1, -1)):
                self.data.ctrl[self.arm[side]] = [-1.55, sign*.35, 0, 1.05, 0, 0, 0]
            self.data.qpos[self.qpos_addresses] = self.data.ctrl
            mujoco.mj_forward(self.model, self.data)
            self.advance(500)
            if self.score()["outcome"] == "on top" and not any(self.touching()):
                self.ik.qpos[:] = self.data.qpos
                self.park = self.data.ctrl.copy()
                self.orientation = np.tile(np.array([[0.,0.,1.],[0.,-1.,0.],[1.,0.,0.]]), (2,1,1))
                return
        raise RuntimeError(f"No valid {kind} start")

    def survey(self, renderer):
        """Estimate the slab rectangle from calibrated camera colour and metric depth."""
        opts = mujoco.MjvOption()
        opts.sitegroup[:] = 0
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera="survey", scene_option=opts)
        rgb = renderer.render().astype(float)
        renderer.enable_depth_rendering()
        depth = renderer.render()
        camera = self.model.camera("survey")
        rows, cols = np.indices(depth.shape)
        h, w = depth.shape
        focal = h / (2 * np.tan(np.radians(camera.fovy[0]) / 2))
        x = camera.pos[0] + (cols + .5 - w/2)*depth/focal
        y = camera.pos[1] - (rows + .5 - h/2)*depth/focal
        z = camera.pos[2] - depth
        red, green, blue = rgb.transpose(2, 0, 1)
        mask = (red > blue*1.12) & (green > blue*1.04) & (z > RIM-.012) & (z < RIM+.24)
        if mask.sum() < 600:
            raise ValueError("Insufficient visible insulation")
        points = np.column_stack((x[mask], y[mask]))
        axes = np.linalg.eigh(np.cov(points.T))[1][:, ::-1]
        projection = points @ axes
        lo, hi = np.percentile(projection, [1,99], axis=0)
        center = axes @ ((lo+hi)/2)
        yaw = (np.arctan2(axes[1,0], axes[0,0]) + np.pi/2) % np.pi - np.pi/2
        return center, yaw, points, z[mask]

    def move(self, goals, ticks=180, *, orientation=None):
        self.ik.qpos[:] = self.data.qpos
        command = self.park.copy()
        for side, goal in enumerate(goals):
            if goal is not None:
                rotations = self.orientation if orientation is None else orientation
                self.solve_palm(side, goal, rotations[side])
                arm = self.arm[side]
                command[arm] = self.ik.qpos[self.qpos_addresses[arm]]
        start = self.data.ctrl.copy()
        for t in range(ticks):
            self.data.ctrl[:] = start + min(1., (t+1)/(ticks*.8))*(command-start)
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
                    elif ((a in self.robot_geoms and b in self.tray_geoms) or
                          (b in self.robot_geoms and a in self.tray_geoms)):
                        mujoco.mj_contactForce(self.model,self.data,i,wrench)
                        tray += wrench[0]
                self.peak_hand = np.maximum(self.peak_hand, load)
                self.peak_tray = max(self.peak_tray, tray)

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
        contact_z = np.maximum(RIM-.015, np.array(local_z)-indentation)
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
            rows.append([p[2]-RIM for p in sorted(points,key=lambda p:p[1])])
        h = np.asarray(rows)
        if h[1].mean() < -.15 or abs(along) > .9 or abs(across) > .7:
            outcome = "off"
        elif h.max() < .02:
            outcome = "seated"
        elif h[1].max() < .02 and min(h[0].max(),h[2].max()) < .02:
            outcome = "in, one end up"
        elif h[:,1].max() < .03 and h[:,0].min() > .05:
            outcome = "near edge up"
        elif h[:,0].max() < .03 and h[:,1].min() > .05:
            outcome = "far edge up"
        else:
            outcome = "on top"
        ready = abs(along)<=.02 and -.04<=across<=.005 and abs(yaw)<=3
        return dict(along_mm=round(along*1000,1), across_mm=round(across*1000,1),
                    yaw_deg=round(yaw,1), aligned=bool(ready), outcome=outcome,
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
    parser.add_argument("--elliptic", action="store_true", help="Use the RL branch contact solver")
    args = parser.parse_args()
    if min(args.sweeps, args.finish_presses) < 0 or not np.isfinite(args.friction) or args.friction <= 0:
        parser.error("Require nonnegative sweeps and finite positive friction")
    sim = FrontGym(args.friction)
    if args.elliptic:
        set_rim_test_solver(sim.model)
    for kind in KINDS:
        sim.reset_case(np.random.default_rng(args.seed), kind)
        start = sim.score()
        reads = []
        presses = []
        if args.idle:
            sim.advance((args.sweeps + args.finish_presses) * 5 * 180)
        elif args.sweeps or args.finish_presses:
            with mujoco.Renderer(sim.model, height=360, width=540) as renderer:
                reads = SKILLS[args.skill](sim, renderer, args.sweeps)
                presses = press_high_patches(sim, renderer, args.finish_presses, roll=args.press_roll)
        sim.advance(2500)
        print(json.dumps(dict(kind=kind, skill=args.skill, seed=args.seed, friction=args.friction, elliptic=args.elliptic, idle=args.idle, start=start, camera=reads, presses=presses, final=sim.score())),flush=True)


if __name__=="__main__":
    main()
