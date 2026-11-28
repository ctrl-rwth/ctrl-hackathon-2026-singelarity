"""Backends: where Obs comes from and where Action goes. Same interface for sim and real."""
import math
import threading
import time

import numpy as np

from .joints import ARM_SDK_JOINTS, ARM_SDK_WEIGHT_SLOT, G1_NUM_MOTOR
from .types import Obs, empty_obs


class Backend:
    def read(self) -> Obs | None: ...
    def send_arm(self, q, kp, kd, tau_ff, weight: float): ...
    def send_hand(self, q12): ...
    def send_vel(self, vx, vy, vyaw): ...
    def stop_walk(self): ...
    def close(self): ...


# --------------------------------------------------------------------------- sim (no robot)
class SimBackend(Backend):
    """First-order lag toward commanded targets. Enough to see the obs/act plumbing in rerun."""

    def __init__(self, hz: float = 50.0, tau_s: float = 0.15):
        self.t0 = time.time()
        self.dt = 1.0 / hz
        self.alpha = self.dt / tau_s
        self.obs = empty_obs()
        self.obs.hand_q[:] = 1.0
        self._arm_target = None
        self._hand_target = None
        self._weight = 0.0
        self._vel = np.zeros(3)
        self._odom = np.zeros(3)   # x, y, yaw
        self._t_prev = None

    def send_vel(self, vx, vy, vyaw):
        self._vel = np.array([vx, vy, vyaw], dtype=float)

    def stop_walk(self):
        self._vel[:] = 0

    def odom_at(self, wall_t: float):
        return tuple(float(v) for v in self._odom)

    def read(self) -> Obs:
        o = self.obs
        o.t = time.time() - self.t0
        dt = 0.0 if self._t_prev is None else o.t - self._t_prev
        self._t_prev = o.t
        x, y, yaw = self._odom
        vx, vy, vyaw = self._vel
        self._odom = np.array([x + dt * (vx * math.cos(yaw) - vy * math.sin(yaw)),
                               y + dt * (vx * math.sin(yaw) + vy * math.cos(yaw)), yaw + dt * vyaw])
        o.odom_xyyaw = tuple(float(v) for v in self._odom)
        o.odom_vel = self._vel.copy()
        if self._arm_target is not None:
            cur = o.q[ARM_SDK_JOINTS]
            o.q[ARM_SDK_JOINTS] = cur + self.alpha * self._weight * (self._arm_target - cur)
            o.dq[ARM_SDK_JOINTS] = (o.q[ARM_SDK_JOINTS] - cur) / self.dt
            o.tau[ARM_SDK_JOINTS] = 2.0 * (self._arm_target - o.q[ARM_SDK_JOINTS])
        if self._hand_target is not None:
            o.hand_q += self.alpha * (self._hand_target - o.hand_q)
        o.rpy[:] = [0.01 * math.sin(o.t), 0.01 * math.cos(o.t), 0.0]
        o.motor_temp[:] = 35.0
        o.tick += 1
        return o

    def send_arm(self, q, kp, kd, tau_ff, weight):
        self._arm_target = np.asarray(q, dtype=np.float32).copy()
        self._weight = weight

    def send_hand(self, q12):
        self._hand_target = np.clip(np.asarray(q12, dtype=np.float32), 0, 1)

    def close(self):
        pass


# --------------------------------------------------------------------------- real robot (DDS)
# loco/status codes logged by the velocity sender: what actually happened each 10 Hz cycle
VEL_IDLE, VEL_SENT, VEL_DEADMAN, VEL_HELD, VEL_REJECTED = 0, 1, 2, 3, 4   # no cmd / sent / zero (stale cmd) / not in 801-802 / robot said no
WALK_FSM_IDS = (801, 802)     # G1 loco modes that balance and accept Move (802 = what R2+A gives from the locked stand)


class DdsBackend(Backend):
    """rt/lowstate + rt/inspire/state in, rt/arm_sdk + rt/inspire/cmd out.

    arm_sdk keeps the built-in locomotion controller alive (it balances the legs), we only inject
    arm + waist targets. Never touches rt/lowcmd.
    """

    def __init__(self, iface: str | None, send: bool, lidar: bool = False, walk: bool = False):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_, unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(0, iface)
        self.send = send
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.obs = empty_obs()
        self.n_low = 0
        self.n_hand = 0
        self.crc = CRC()

        self.low_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.low_sub.Init(self._on_low, 10)
        self.hand_sub = ChannelSubscriber("rt/inspire/state", MotorStates_)
        self.hand_sub.Init(self._on_hand, 10)

        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        self.odom_sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self.odom_sub.Init(self._on_odom, 5)
        self.n_odom = 0
        self._odom = None
        self._odom_vel = None

        self._odom_hist = []           # (wall_time, (x, y, yaw)) ring, ~2 s
        self.loco = None
        self._vel_cmd = None           # latest (vx, vy, vyaw, wall time) wanted by the loop
        self._vel_stop = threading.Event()
        if walk and send:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            self.loco = LocoClient(); self.loco.SetTimeout(0.5); self.loco.Init()
            self._vel_thread = threading.Thread(target=self._vel_loop, daemon=True)
            self._vel_thread.start()

        self.lidar_seq = 0
        self._lidar_taken = 0
        self._lidar = None
        if lidar:
            from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
            self.lidar_sub = ChannelSubscriber("rt/utlidar/cloud_livox_mid360", PointCloud2_)
            self.lidar_sub.Init(self._on_lidar, 2)

        self.arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.arm_pub.Init()
        self.hand_pub = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
        self.hand_pub.Init()

        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.hand_cmd = MotorCmds_()
        self.hand_cmd.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(12)]
        for c in self.hand_cmd.cmds:
            c.q = 1.0

    def _on_low(self, msg):
        ms = msg.motor_state
        with self.lock:
            o = self.obs
            o.t = time.time() - self.t0
            for i in range(G1_NUM_MOTOR):
                o.q[i] = ms[i].q
                o.dq[i] = ms[i].dq
                o.tau[i] = ms[i].tau_est
                o.motor_temp[i] = ms[i].temperature[0]
            imu = msg.imu_state
            w, x, y, z = imu.quaternion          # unitree order is wxyz
            o.quat_xyzw[:] = [x, y, z, w]
            o.gyro[:] = imu.gyroscope
            o.accel[:] = imu.accelerometer
            o.rpy[:] = imu.rpy
            o.tick = msg.tick
            self.n_low += 1

    def _on_hand(self, msg):
        qs = [m.q for m in msg.states]
        if len(qs) < 12:
            return
        with self.lock:
            self.obs.hand_q[:] = qs[:12]
            self.n_hand += 1

    def _on_odom(self, msg):
        p = msg.position
        yaw = msg.imu_state.rpy[2]
        now = time.time()
        with self.lock:
            self._odom = (float(p[0]), float(p[1]), float(yaw))
            self._odom_vel = np.array([msg.velocity[0], msg.velocity[1], msg.yaw_speed], dtype=np.float32)
            self._odom_hist.append((now, self._odom))
            if len(self._odom_hist) > 400:
                del self._odom_hist[:200]
            self.n_odom += 1

    def odom_at(self, wall_t: float):
        """Odometry pose closest to wall time `wall_t` (for pairing a camera frame with where the robot was)."""
        with self.lock:
            if not self._odom_hist:
                return self._odom
            return min(self._odom_hist, key=lambda e: abs(e[0] - wall_t))[1]

    def send_vel(self, vx, vy, vyaw):
        """Hand the latest wanted velocity (stamped) to the RPC thread; never blocks the control loop."""
        self._vel_cmd = (float(vx), float(vy), float(vyaw), time.time())

    def _vel_loop(self, period: float = 0.1, max_cmd_age: float = 0.3, fsm_period: float = 0.5):
        """10 Hz velocity sender (RPC can block up to its timeout, so it lives in its own thread).
        Safety:
          * deadman: a command older than max_cmd_age (control loop stalled / crashed) is replaced by zero velocity,
            so the robot brakes instead of walking on with the last command (re-sending would defeat Move's 1 s expiry);
          * mode gate: GetFsmId every fsm_period; velocity is only sent in balance mode (FSM 801/802), nothing otherwise;
          * the command is read AFTER the mode RPC, so a stop that happened meanwhile is not overwritten;
          * SetVelocity (not Move, which returns None) so rejected commands are reported."""
        fails = 0
        fsm_ok, t_fsm, fsm_last = False, -1e9, None
        while not self._vel_stop.is_set():
            t0 = time.time()
            if t0 - t_fsm > fsm_period:
                # remote: L2+B (1 damping), L2+Up (4 locked stand, does NOT balance), R2+A (802 balance / walk)
                t_fsm = t0
                try:
                    r = self.loco.GetFsmId()
                    fsm = r[1] if isinstance(r, (tuple, list)) else r
                except Exception as e:
                    fsm = f"error {e}"
                fsm_ok = fsm in WALK_FSM_IDS
                if fsm != fsm_last:
                    print(f"[loco] FSM {fsm}: {'walking allowed' if fsm_ok else 'NOT in balance mode, velocity commands held back'}")
                    fsm_last = fsm
                self.fsm = fsm
            if self._vel_stop.is_set():
                break
            c = self._vel_cmd                                   # read after the RPC
            cmd, status = None, VEL_IDLE
            if c is not None:
                if not fsm_ok:
                    status = VEL_HELD
                elif time.time() - c[3] <= max_cmd_age:
                    cmd, status = c[:3], VEL_SENT
                else:
                    cmd, status = (0.0, 0.0, 0.0), VEL_DEADMAN
            if cmd is not None:
                try:
                    code = self.loco.SetVelocity(*cmd, 1.0)    # 1 s duration on the robot side
                    if code != 0:
                        fails += 1; status = VEL_REJECTED
                        if fails in (1, 10, 100):
                            print(f"[loco] SetVelocity returned code {code} ({fails} failures)")
                    else:
                        fails = 0
                except Exception as e:
                    fails += 1; status = VEL_REJECTED
                    if fails in (1, 10, 100):
                        print(f"[loco] SetVelocity failed: {e}")
            self._log_vel(cmd, status)
            self._vel_stop.wait(max(0.0, period - (time.time() - t0)))

    def _log_vel(self, cmd, status):
        """What the sender thread really did this cycle -> rerun (loco/sent, loco/status, loco/fsm); never raises."""
        try:
            import rerun as rr
            now = time.time()
            rr.set_time("wall", timestamp=now)
            if hasattr(self, "t0"):
                rr.set_time("t", duration=now - self.t0)          # same time base as Obs.t, so it lines up with act/vel
            if not getattr(self, "_rr_styled", False):
                # points, not lines: cycles where nothing is sent (held / idle) must not look like a held velocity
                rr.log("loco/sent", rr.SeriesPoints(names=["vx", "vy", "vyaw"], marker_sizes=[2, 2, 2]), static=True)
                self._rr_styled = True
            if cmd is not None:
                rr.log("loco/sent", rr.Scalars(list(cmd)))
            rr.log("loco/status", rr.Scalars([status]))
            f = getattr(self, "fsm", None)
            if isinstance(f, (int, float)):
                rr.log("loco/fsm", rr.Scalars([f]))
        except Exception:
            pass

    def stop_walk(self):
        """Stop sending, wait for the sender thread to finish its iteration, THEN StopMove (so no Move follows it)."""
        self._vel_cmd = None
        self._vel_stop.set()
        th = getattr(self, "_vel_thread", None)
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)                                # longer than one RPC timeout (0.5 s)
        if self.loco is not None:
            # StopMove() is SetVelocity(0,0,0) with the return code thrown away (RPC timeouts come back as codes,
            # not exceptions): call SetVelocity directly and retry until the robot acknowledges.
            for i in range(5):
                try:
                    code = self.loco.SetVelocity(0.0, 0.0, 0.0, 1.0)
                except Exception as e:
                    code = f"exception {e}"
                if code == 0:
                    break
                print(f"[loco] stop (zero velocity) attempt {i + 1} failed: {code}")
            else:
                print("[loco] STOP NOT ACKNOWLEDGED - robot-side command expires within 1 s; use the remote if it keeps walking")

    def _on_lidar(self, msg):
        # Livox Mid-360 via unitree: point_step 22 = x,y,z,intensity float32 + ring u16 + time float32
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        n = msg.width * msg.height
        if msg.point_step != 22 or raw.size < n * 22:
            return
        pts = raw[: n * 22].reshape(n, 22)
        xyzi = pts[:, :16].copy().view(np.float32).reshape(n, 4)
        with self.lock:
            self._lidar = xyzi
            self.lidar_seq += 1

    def take_lidar(self):
        """Latest scan if new since last call, else None."""
        with self.lock:
            if self.lidar_seq == self._lidar_taken:
                return None
            self._lidar_taken = self.lidar_seq
            return self._lidar

    def read(self) -> Obs | None:
        with self.lock:
            if self.n_low == 0:
                return None
            o = self.obs
            return Obs(t=o.t, q=o.q.copy(), dq=o.dq.copy(), tau=o.tau.copy(), quat_xyzw=o.quat_xyzw.copy(),
                       gyro=o.gyro.copy(), accel=o.accel.copy(), rpy=o.rpy.copy(), hand_q=o.hand_q.copy(),
                       motor_temp=o.motor_temp.copy(), tick=o.tick, odom_xyyaw=self._odom,
                       odom_vel=None if self._odom_vel is None else self._odom_vel.copy())

    def send_arm(self, q, kp, kd, tau_ff, weight):
        if not self.send:
            return
        kp = np.broadcast_to(np.asarray(kp, dtype=np.float32), (len(ARM_SDK_JOINTS),))
        kd = np.broadcast_to(np.asarray(kd, dtype=np.float32), (len(ARM_SDK_JOINTS),))
        tau_ff = np.zeros(len(ARM_SDK_JOINTS)) if tau_ff is None else tau_ff
        self.low_cmd.motor_cmd[ARM_SDK_WEIGHT_SLOT].q = float(np.clip(weight, 0, 1))
        for k, j in enumerate(ARM_SDK_JOINTS):
            mc = self.low_cmd.motor_cmd[j]
            mc.q = float(q[k]); mc.dq = 0.0; mc.kp = float(kp[k]); mc.kd = float(kd[k]); mc.tau = float(tau_ff[k])
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.arm_pub.Write(self.low_cmd)

    def send_hand(self, q12):
        if not self.send:
            return
        q12 = np.clip(np.asarray(q12, dtype=np.float32), 0, 1)
        for i in range(12):
            self.hand_cmd.cmds[i].q = float(q12[i])
        self.hand_pub.Write(self.hand_cmd)

    def close(self):
        self.stop_walk()
        # hand arm_sdk back to the built-in controller: weight -> 0 while holding current pose
        if self.send and self.n_low > 0:
            o = self.read()
            for w in np.linspace(self.low_cmd.motor_cmd[ARM_SDK_WEIGHT_SLOT].q, 0.0, 50):
                self.send_arm(o.arm_q, 60.0, 1.5, None, float(w))
                time.sleep(0.02)
