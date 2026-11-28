"""Diagnostics for a stationary, floating-base G1 on its modeled soles."""
import numpy as np
import mujoco



class StandingMonitor:
    knee = .35
    ankle = -.14

    def __init__(self, model):
        self.model = model
        self.pelvis = model.body("pelvis").id
        self.floor = model.geom("floor").id
        self.feet = tuple(model.body(f"{side}_ankle_roll_link").id for side in ("left", "right"))
        self.ankles = np.array([model.actuator(f"{side}_ankle_{axis}").id
                                for side in ("left", "right") for axis in ("pitch", "roll")])
        self.reset()

    def reset(self):
        self.last_com = None
        self.velocity = np.zeros(2)
        self.correction = np.zeros(4)
        self.rate = np.zeros(4)
        self.origin = None
        self.unloaded_time = 0.
        self.max_tilt = self.max_drift = 0.
        self.loads = np.zeros(2)

    def initialize(self, d):
        m = self.model
        for side in ("left", "right"):
            for joint, angle in (("hip_pitch", -self.knee-self.ankle), ("knee", self.knee), ("ankle_pitch", self.ankle)):
                motor = m.actuator(f"{side}_{joint}").id
                d.ctrl[motor] = angle
                d.qpos[m.jnt_qposadr[m.actuator_trnid[motor, 0]]] = angle
        mujoco.mj_kinematics(m, d)
        sole = np.flatnonzero(np.isin(m.geom_bodyid, self.feet) & (m.geom_contype != 0))
        bottom = np.min(d.geom_xpos[sole, 2] - m.geom_size[sole, 0])
        d.qpos[m.joint("g1_root").qposadr[0]+2] -= bottom

    def stabilize(self, d):
        # Inverted-pendulum feedback. Estimate horizontal COM from joint
        # kinematics with the planted soles as the world reference.
        m = self.model
        dt = m.opt.timestep
        foot = d.xpos[list(self.feet)].mean(axis=0)
        # Resolve horizontal errors along and across the robot's heading.
        yaw = np.arctan2(d.xmat[self.pelvis,3], d.xmat[self.pelvis,0])
        c, s = np.cos(yaw), np.sin(yaw)
        com = np.array([[c,s],[-s,c]]) @ (d.subtree_com[self.pelvis,:2]-foot[:2])
        if self.last_com is not None:
            self.velocity += .15*((com-self.last_com)/dt-self.velocity)
        self.last_com = com
        cop = com + 1.5*(com-[.032,0.]) + .65*self.velocity
        torque = .5*m.body_subtreemass[self.pelvis]*9.81*np.array([cop[0],-cop[1]])
        joints = m.actuator_trnid[self.ankles,0]
        measured = d.qpos[m.jnt_qposadr[joints]]
        nominal = np.array([self.ankle, 0., self.ankle, 0.])
        target = measured-nominal + np.tile(np.clip(torque/m.actuator_gainprm[self.ankles[:2],0], -.12, .12), 2)
        accel = np.clip(140*(target-self.correction)-24*self.rate, -12., 12.)
        self.rate = np.clip(self.rate+dt*accel, -.9, .9)
        self.correction += dt*self.rate
        d.ctrl[self.ankles] = self.correction + [self.ankle, 0., self.ankle, 0.]

    def check(self, d):
        from .joint_guard import JointStop

        m = self.model
        feet = d.xpos[list(self.feet), :2]
        if self.origin is None:
            self.origin = feet.copy()
        drift = float(np.linalg.norm(feet-self.origin, axis=1).max())
        tilt = float(np.degrees(np.arccos(np.clip(d.xmat[self.pelvis, 8], -1, 1))))
        self.max_tilt = max(self.max_tilt, tilt)
        self.max_drift = max(self.max_drift, drift)
        self.loads[:] = 0
        wrench = np.empty(6)
        for i, c in enumerate(d.contact):
            a,b = c.geom
            if self.floor not in (a,b):
                continue
            body = m.geom_bodyid[b if a == self.floor else a]
            if body in self.feet:
                mujoco.mj_contactForce(m,d,i,wrench)
                world = c.frame.reshape(3,3).T @ wrench[:3]
                self.loads[self.feet.index(body)] += world[2] if a == self.floor else -world[2]
        self.unloaded_time = self.unloaded_time+m.opt.timestep if min(self.loads)<5 else 0.
        if tilt > 12 or drift > .025 or self.unloaded_time > .12:
            raise JointStop(f"standing balance: tilt {tilt:.2f} deg, foot drift {1000*drift:.1f} mm, "
                            f"underloaded foot for {self.unloaded_time:.3f} s")

    def report(self):
        return dict(max_pelvis_tilt_deg=round(self.max_tilt, 2),
                    max_foot_drift_mm=round(1000*self.max_drift, 2),
                    last_foot_vertical_N=self.loads.round(1).tolist())
