#!/usr/bin/env python3
"""Stream Unitree G1 state (joints, IMU, hands) into rerun.

Usage:
    # real robot, NIC connected to G1 (192.168.123.x), spawn viewer + save .rrd
    uv run scripts/log_rerun.py --iface enp2s0 --spawn --save logs/run.rrd

    # no robot: fake data, verify the pipeline
    uv run scripts/log_rerun.py --sim --spawn

    # headless on robot PC2, then copy logs/*.rrd back and open with `rerun file.rrd`
    uv run scripts/log_rerun.py --iface eth0 --save logs/run.rrd
"""
import argparse
import math
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)  # rerun nags about py3.10; cyclonedds 0.10.2 forces it

import sys
import threading
import time
from pathlib import Path

import numpy as np
import rerun as rr

sys.path.insert(0, str(Path(__file__).parent))
from g1_joints import G1_NUM_MOTOR, GROUPS, INSPIRE_FINGER_NAMES, JOINT_NAMES  # noqa: E402

LOWSTATE_TOPIC = "rt/lowstate"
INSPIRE_STATE_TOPIC = "rt/inspire/state"      # unitree_go MotorStates_, 12 motors: RIGHT 0-5, LEFT 6-11 (per dfx_inspire_service README)
DEX3_TOPICS = {"left": "rt/dex3/left/state", "right": "rt/dex3/right/state"}  # unitree_hg HandState_


# --------------------------------------------------------------------------- rerun
def setup_rerun(app_id: str, spawn: bool, save: str | None, connect: str | None):
    rr.init(app_id, spawn=spawn)
    if connect:
        rr.connect_grpc(connect)
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        rr.save(save)

    # static series styling: one line per joint, grouped by limb
    for group, idxs in GROUPS.items():
        for field in ("q", "dq", "tau_est"):
            rr.log(
                f"g1/joints/{field}/{group}",
                rr.SeriesLines(names=[JOINT_NAMES[i] for i in idxs]),
                static=True,
            )
    for axis_set, names in (("rpy", ["roll", "pitch", "yaw"]),
                            ("gyro", ["x", "y", "z"]),
                            ("accel", ["x", "y", "z"])):
        rr.log(f"g1/imu/{axis_set}", rr.SeriesLines(names=names), static=True)
    for side in ("left", "right"):
        rr.log(f"g1/hand/{side}/q", rr.SeriesLines(names=INSPIRE_FINGER_NAMES), static=True)


def log_lowstate(t: float, q, dq, tau, quat, gyro, accel, rpy, temps, tick):
    rr.set_time("t", duration=t)
    for group, idxs in GROUPS.items():
        idxs = list(idxs)
        rr.log(f"g1/joints/q/{group}", rr.Scalars(q[idxs]))
        rr.log(f"g1/joints/dq/{group}", rr.Scalars(dq[idxs]))
        rr.log(f"g1/joints/tau_est/{group}", rr.Scalars(tau[idxs]))
    rr.log("g1/imu/rpy", rr.Scalars(rpy))
    rr.log("g1/imu/gyro", rr.Scalars(gyro))
    rr.log("g1/imu/accel", rr.Scalars(accel))
    # orientation as a 3D frame (xyzw quaternion)
    rr.log("g1/imu/pose", rr.Transform3D(rotation=rr.Quaternion(xyzw=quat)))
    rr.log("g1/imu/pose", rr.TransformAxes3D(0.3), static=True)
    rr.log("g1/motor_temp_max", rr.Scalars([float(np.max(temps))]))
    rr.log("g1/tick", rr.Scalars([float(tick)]))


def log_hand(t: float, side: str, q):
    rr.set_time("t", duration=t)
    rr.log(f"g1/hand/{side}/q", rr.Scalars(q))


# --------------------------------------------------------------------------- real robot
class RobotLogger:
    def __init__(self):
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_, LowState_

        from unitree_sdk2py.core.channel import ChannelSubscriber

        self.t0 = time.time()
        self.n_low = 0
        self.n_hand = 0
        self.lock = threading.Lock()

        self.low_sub = ChannelSubscriber(LOWSTATE_TOPIC, LowState_)
        self.low_sub.Init(self._on_lowstate, 10)

        self.inspire_sub = ChannelSubscriber(INSPIRE_STATE_TOPIC, MotorStates_)
        self.inspire_sub.Init(self._on_inspire, 10)

        self.dex3_subs = {}
        for side, topic in DEX3_TOPICS.items():
            sub = ChannelSubscriber(topic, HandState_)
            sub.Init(lambda msg, s=side: self._on_dex3(s, msg), 10)
            self.dex3_subs[side] = sub

    def _now(self):
        return time.time() - self.t0

    def _on_lowstate(self, msg):
        ms = msg.motor_state
        q = np.array([ms[i].q for i in range(G1_NUM_MOTOR)], dtype=np.float32)
        dq = np.array([ms[i].dq for i in range(G1_NUM_MOTOR)], dtype=np.float32)
        tau = np.array([ms[i].tau_est for i in range(G1_NUM_MOTOR)], dtype=np.float32)
        temps = np.array([ms[i].temperature[0] for i in range(G1_NUM_MOTOR)], dtype=np.float32)
        imu = msg.imu_state
        # unitree quaternion is (w, x, y, z)
        w, x, y, z = imu.quaternion
        with self.lock:
            log_lowstate(self._now(), q, dq, tau, [x, y, z, w],
                         list(imu.gyroscope), list(imu.accelerometer), list(imu.rpy), temps, msg.tick)
            self.n_low += 1

    def _on_inspire(self, msg):
        qs = [m.q for m in msg.states]
        if len(qs) < 12:
            return
        with self.lock:
            t = self._now()
            log_hand(t, "right", qs[0:6])
            log_hand(t, "left", qs[6:12])
            self.n_hand += 1

    def _on_dex3(self, side, msg):
        qs = [m.q for m in msg.motor_state]
        with self.lock:
            log_hand(self._now(), side, qs)
            self.n_hand += 1


def run_robot(iface: str | None, duration: float):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(0, iface)
    logger = RobotLogger()
    print(f"subscribed: {LOWSTATE_TOPIC}, {INSPIRE_STATE_TOPIC}, {list(DEX3_TOPICS.values())}")
    print("waiting for data (Ctrl-C to stop)...")
    t_end = time.time() + duration if duration > 0 else float("inf")
    last = 0
    try:
        while time.time() < t_end:
            time.sleep(1.0)
            with logger.lock:
                n = logger.n_low
            print(f"lowstate msgs: {n} ({n - last} Hz)  hand msgs: {logger.n_hand}")
            last = n
    except KeyboardInterrupt:
        pass
    if logger.n_low == 0:
        print("WARNING: no lowstate received. Check: NIC name, IP 192.168.123.x, robot powered, "
              "same subnet, and that nothing else blocks DDS multicast.", file=sys.stderr)


# --------------------------------------------------------------------------- sim
def run_sim(duration: float, hz: float = 50.0):
    print(f"sim mode: fake G1 data for {duration}s at {hz} Hz")
    dt = 1.0 / hz
    t = 0.0
    n = int(duration * hz)
    phase = np.linspace(0, 2 * np.pi, G1_NUM_MOTOR, endpoint=False)
    for k in range(n):
        q = 0.5 * np.sin(2 * np.pi * 0.3 * t + phase).astype(np.float32)
        dq = (0.5 * 2 * np.pi * 0.3 * np.cos(2 * np.pi * 0.3 * t + phase)).astype(np.float32)
        tau = (2.0 * q + 0.1 * np.random.randn(G1_NUM_MOTOR)).astype(np.float32)
        temps = 30 + 5 * np.abs(q)
        roll, pitch, yaw = 0.05 * math.sin(t), 0.05 * math.cos(t), 0.2 * t
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        quat_xyzw = [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]
        log_lowstate(t, q, dq, tau, quat_xyzw,
                     [0.05 * math.cos(t), -0.05 * math.sin(t), 0.2],
                     [0.0, 0.0, 9.81], [roll, pitch, yaw], temps, k)
        hand = (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t + np.arange(6) * 0.3)).astype(np.float32)
        log_hand(t, "left", hand)
        log_hand(t, "right", hand[::-1])
        t += dt
        time.sleep(dt * 0.2)  # faster than realtime
    print(f"logged {n} frames")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iface", help="network interface connected to the G1 (e.g. enp2s0, eth0)")
    ap.add_argument("--sim", action="store_true", help="fake data, no robot needed")
    ap.add_argument("--spawn", action="store_true", help="spawn local rerun viewer")
    ap.add_argument("--connect", metavar="HOST:PORT", help="stream to remote rerun viewer (rerun --serve on laptop)")
    ap.add_argument("--save", metavar="FILE.rrd", help="write recording to file")
    ap.add_argument("--duration", type=float, default=0, help="seconds to run (0 = until Ctrl-C; sim default 10)")
    ap.add_argument("--app-id", default="g1_insulate")
    args = ap.parse_args()

    if not args.sim and not args.iface:
        ap.error("need --iface <nic> for real robot, or --sim")
    if not (args.spawn or args.save or args.connect):
        args.save = f"logs/{'sim' if args.sim else 'g1'}_{time.strftime('%Y%m%d_%H%M%S')}.rrd"
        print(f"no sink given, saving to {args.save}")

    setup_rerun(args.app_id, args.spawn, args.save, args.connect)
    if args.sim:
        run_sim(args.duration or 10.0)
    else:
        run_robot(args.iface, args.duration)
    if args.save:
        print(f"saved {args.save}  ->  open with: uv run rerun {args.save}")


if __name__ == "__main__":
    main()
