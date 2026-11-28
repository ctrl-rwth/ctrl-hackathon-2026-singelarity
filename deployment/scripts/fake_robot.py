#!/usr/bin/env python3
"""Fake G1 on DDS. Publishes rt/lowstate + rt/inspire/state, echoes what arrives on rt/arm_sdk + rt/inspire/cmd.

    uv run scripts/fake_robot.py                 # terminal 1 (uses default/loopback interface)
    uv run run_policy.py --policy wave --iface lo --send   # terminal 2

Exercises the exact same code path as the real robot: IDL structs, callbacks, CRC, publishers.
"""
import math
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorState_, unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))
from g1.joints import ARM_SDK_JOINTS, ARM_SDK_WEIGHT_SLOT, G1_NUM_MOTOR  # noqa: E402

crc = CRC()
n_arm = n_hand = 0
crc_bad = 0
arm_target = None
hand_target = None


def on_arm(msg: LowCmd_):
    global n_arm, arm_target, crc_bad
    n_arm += 1
    expect = crc.Crc(msg)
    if expect != msg.crc:
        crc_bad += 1
    arm_target = (float(msg.motor_cmd[ARM_SDK_WEIGHT_SLOT].q), [msg.motor_cmd[j].q for j in ARM_SDK_JOINTS],
                  msg.motor_cmd[ARM_SDK_JOINTS[0]].kp, msg.motor_cmd[ARM_SDK_JOINTS[0]].kd)


def on_hand(msg: MotorCmds_):
    global n_hand, hand_target
    n_hand += 1
    hand_target = [c.q for c in msg.cmds]


def main():
    iface = sys.argv[1] if len(sys.argv) > 1 else None
    ChannelFactoryInitialize(0, iface)
    low_pub = ChannelPublisher("rt/lowstate", LowState_); low_pub.Init()
    hand_pub = ChannelPublisher("rt/inspire/state", MotorStates_); hand_pub.Init()
    arm_sub = ChannelSubscriber("rt/arm_sdk", LowCmd_); arm_sub.Init(on_arm, 10)
    hand_sub = ChannelSubscriber("rt/inspire/cmd", MotorCmds_); hand_sub.Init(on_hand, 10)

    low = unitree_hg_msg_dds__LowState_()
    hand = MotorStates_(states=[unitree_go_msg_dds__MotorState_() for _ in range(12)])
    for s in hand.states:
        s.q = 1.0
    q = np.zeros(G1_NUM_MOTOR)
    t0 = time.time(); tick = 0; last_report = t0
    print("fake robot up: publishing rt/lowstate @500Hz, rt/inspire/state @100Hz. Ctrl-C to stop.")
    while True:
        t = time.time() - t0
        # arms track whatever arm_sdk asked for, blended by weight; legs wobble a bit
        if arm_target is not None:
            w, tq, _, _ = arm_target
            for k, j in enumerate(ARM_SDK_JOINTS):
                q[j] += 0.1 * w * (tq[k] - q[j])
        q[:12] = 0.05 * np.sin(t + np.arange(12))
        for i in range(G1_NUM_MOTOR):
            m = low.motor_state[i]
            m.q = float(q[i]); m.dq = 0.0; m.tau_est = 0.1 * float(q[i]); m.temperature[0] = 35
        low.imu_state.quaternion[:] = [1.0, 0.0, 0.0, 0.0]          # wxyz
        low.imu_state.rpy[:] = [0.0, 0.0, 0.1 * math.sin(t)]
        low.imu_state.accelerometer[:] = [0.0, 0.0, 9.81]
        low.tick = tick; tick += 1
        low.crc = crc.Crc(low)
        low_pub.Write(low)
        if tick % 5 == 0:
            if hand_target is not None:
                for s, tq in zip(hand.states, hand_target):
                    s.q += 0.2 * (tq - s.q)
            hand_pub.Write(hand)
        if time.time() - last_report > 2.0:
            at = arm_target
            print(f"t={t:5.1f}  arm_sdk msgs={n_arm} (crc bad {crc_bad})  hand cmds={n_hand}  "
                  f"weight={at[0] if at else None}  kp/kd={(at[2], at[3]) if at else None}  "
                  f"hand[0]={hand_target[0] if hand_target else None}")
            last_report = time.time()
        time.sleep(0.002)


if __name__ == "__main__":
    main()
