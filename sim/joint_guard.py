"""Mandatory simulation checks for the organizers' position-controlled G1 model."""

import mujoco
import numpy as np


class JointStop(RuntimeError):
    """The current episode is latched until the simulator is reset."""


class JointGuard:
    # Project commissioning limits for simulations, not manufacturer load ratings.
    speed = 1.5  # rad/s
    reference_acceleration = 20.  # rad/s²
    tracking_error = .15  # rad
    hand_load = 30.  # N per hand
    thumb_load = 5.  # N per thumb

    def __init__(self, model):
        self.model = m = model
        pelvis = m.body("pelvis").id
        robot = np.zeros(m.nbody, dtype=bool)
        robot[pelvis] = True
        for body in range(pelvis+1, m.nbody):
            robot[body] = robot[m.body_parentid[body]]
        self.robot = robot[m.geom_bodyid]
        joints = np.flatnonzero(robot[m.jnt_bodyid])
        self.standing = None
        floating = joints[m.jnt_type[joints] == mujoco.mjtJoint.mjJNT_FREE]
        if len(floating):
            if len(floating) != 1 or m.jnt_bodyid[floating[0]] != pelvis:
                raise ValueError("Expected one unactuated floating pelvis")
            from .standing import StandingMonitor
            self.standing = StandingMonitor(m)
            joints = joints[joints != floating[0]]
        motors = m.actuator_trnid[:, 0]
        if (not len(motors) or len(set(motors)) != len(motors)
                or not np.isin(motors, joints).all() or not m.jnt_limited[joints].all()
                or not m.jnt_actfrclimited[motors].all() or not m.actuator_ctrllimited.all()
                or not np.all(m.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
                or not np.all(m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                or not np.all(m.actuator_gear[:, 0] == 1)
                or not np.all(m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED)
                or not np.all(m.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)):
            raise ValueError("Unsupported G1 joint or actuator limits")
        self.q, self.v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.mq, self.mv = m.jnt_qposadr[motors], m.jnt_dofadr[motors]
        self.jnames = [m.joint(i).name for i in joints]
        self.names = [m.actuator(i).name for i in range(m.nu)]
        self.angle = m.jnt_range[joints].copy()
        self.command = np.column_stack((np.maximum(m.jnt_range[motors,0], m.actuator_ctrlrange[:,0]),
                                        np.minimum(m.jnt_range[motors,1], m.actuator_ctrlrange[:,1])))
        self.effort = m.jnt_actfrcrange[motors].copy()
        self.hand = np.full(m.ngeom, -1)
        self.thumb = np.zeros(m.ngeom, dtype=bool)
        for geom, body in enumerate(m.geom_bodyid):
            name = m.body(body).name
            if name.startswith(("L_", "R_")):
                self.hand[geom] = int(name.startswith("R_"))
                self.thumb[geom] = "_thumb_" in name
        self.palm = np.array([m.body(b).name in ("L_hand_base_link", "R_hand_base_link")
                              for b in m.geom_bodyid])
        self.slab = np.array([m.body(b).name.startswith(("pad_", "section_")) or
                              m.body(b).name == "slab" for b in m.geom_bodyid])
        # The organizer model suppresses self-contact. Independently query clearance
        # between the two arms and between the distal arms and the rest of the body.
        group = []
        shoulder = []
        for body in m.geom_bodyid:
            name = m.body(body).name
            if name.startswith(("L_", "left_elbow", "left_wrist", "left_shoulder")):
                group.append(1)
            elif name.startswith(("R_", "right_elbow", "right_wrist", "right_shoulder")):
                group.append(2)
            else:
                group.append(0)
            shoulder.append("shoulder" in name)
        solids = np.flatnonzero(self.robot & (m.geom_contype != 0))
        pairs = [(a,b) for i,a in enumerate(solids) for b in solids[i+1:]
                 if group[a] != group[b]
                 and not (0 in (group[a], group[b]) and (shoulder[a] or shoulder[b]))]
        self.a, self.b = np.asarray(pairs, dtype=int).reshape(-1,2).T
        self.radii2 = (m.geom_rbound[self.a] + m.geom_rbound[self.b] + .002)**2
        for limits in (self.angle, self.command, self.effort):
            if not np.isfinite(limits).all() or np.any(limits[:,0] >= limits[:,1]):
                raise ValueError("Missing or invalid G1 limit interval")
        self.spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.snapshot = np.empty(mujoco.mj_stateSize(m, self.spec))
        self.reset()

    def reset(self):
        if self.standing:
            self.standing.reset()
        self.first_hand_contact = [None, None]
        self.contact_impulse = np.zeros((3, 2))  # hand total, palm link, thumb links
        self.fault = None
        self.previous = None
        self.previous_rate = np.zeros(self.model.nu)

    @staticmethod
    def bounds(label, values, low, high, names):
        bad = np.flatnonzero(~np.isfinite(values) | (values < low) | (values > high))
        if len(bad):
            i = bad[0]
            raise JointStop(f"{label} {names[i]} = {values[i]:.5g}, outside "
                            f"[{np.broadcast_to(low, values.shape)[i]:.5g}, "
                            f"{np.broadcast_to(high, values.shape)[i]:.5g}]")

    def state(self, d):
        # Allow 2 mrad of solver compliance at modeled joint stops.
        self.bounds("measured angle (rad)", d.qpos[self.q], self.angle[:,0]-.002,
                    self.angle[:,1]+.002, self.jnames)
        self.bounds("measured speed (rad/s)", d.qvel[self.v], -self.speed, self.speed, self.jnames)
        if d.warning.number.any() or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise JointStop("invalid physics state")

    def clearance(self, d):
        delta = d.geom_xpos[self.a]-d.geom_xpos[self.b]
        for i in np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= self.radii2):
            a, b = self.a[i], self.b[i]
            distance = mujoco.mj_geomDistance(self.model, d, a, b, .002, None)
            if not np.isfinite(distance) or distance < .002:
                links = [self.model.body(self.model.geom_bodyid[g]).name for g in (a,b)]
                raise JointStop(f"self clearance {links} = {distance:.4g} m")

    def contacts(self, d):
        hand = np.zeros(2)
        thumb = np.zeros(2)
        palm = np.zeros(2)
        wrench = np.empty(6)
        for i, contact in enumerate(d.contact):
            a, b = contact.geom
            if not (self.robot[a] or self.robot[b]):
                continue
            g, other = (a,b) if self.robot[a] else (b,a)
            mujoco.mj_contactForce(self.model, d, i, wrench)
            load = np.linalg.norm(wrench[:3])
            if not np.isfinite(load):
                raise JointStop("nonfinite contact force")
            if load <= .01:
                continue
            if (self.standing and other == self.standing.floor
                    and self.model.geom_bodyid[g] in self.standing.feet):
                continue
            side = self.hand[g]
            if side < 0 or not self.slab[other]:
                raise JointStop(f"unexpected contact {self.model.body(self.model.geom_bodyid[g]).name} / "
                                f"{self.model.geom(other).name} ({load:.2f} N)")
            if self.first_hand_contact[side] is None:
                self.first_hand_contact[side] = dict(time_s=round(d.time, 4),
                    link=self.model.body(self.model.geom_bodyid[g]).name, load_N=round(load, 3))
            hand[side] += load
            if self.palm[g]:
                palm[side] += load
            if self.thumb[g]:
                thumb[side] += load
        self.bounds("hand contact (N)", hand, 0, self.hand_load, ("left", "right"))
        self.bounds("thumb contact (N)", thumb, 0, self.thumb_load, ("left", "right"))

        return np.array([hand, palm, thumb])

    def step(self, d):
        if self.fault:
            raise JointStop(self.fault)
        m = self.model
        dt = m.opt.timestep
        previous = d.qpos[self.mq].copy() if self.previous is None else self.previous
        mujoco.mj_getState(m, d, self.snapshot, self.spec)
        try:
            self.state(d)
            self.bounds("command angle (rad)", d.ctrl, *self.command.T, self.names)
            rate = (d.ctrl-previous)/dt
            self.bounds("command speed (rad/s)", rate, -self.speed, self.speed, self.names)
            acc = (rate-self.previous_rate)/dt
            self.bounds("command acceleration (rad/s²)", acc, -self.reference_acceleration,
                        self.reference_acceleration, self.names)
            self.bounds("tracking error (rad)", d.ctrl-d.qpos[self.mq], -self.tracking_error,
                        self.tracking_error, self.names)
            torque = (m.actuator_gainprm[:,0]*d.ctrl + m.actuator_biasprm[:,0]
                      + m.actuator_biasprm[:,1]*d.qpos[self.mq]
                      + m.actuator_biasprm[:,2]*d.qvel[self.mv] + d.qfrc_applied[self.mv])
            self.bounds("requested torque (Nm)", torque, *self.effort.T, self.names)
            mujoco.mj_step(m, d)
            self.state(d)
            loads = self.contacts(d)
            mujoco.mj_kinematics(m, d)
            self.clearance(d)
            if self.standing:
                self.standing.check(d)
        except JointStop as exc:
            self.fault = f"G1 safety stop at {d.time:.4f} s: {exc}"
            mujoco.mj_setState(m, d, self.snapshot, self.spec)
            d.ctrl[:] = previous
            mujoco.mj_forward(m, d)
            raise JointStop(self.fault) from exc
        self.contact_impulse += loads * dt
        self.previous = d.ctrl.copy()
        self.previous_rate = rate
