"""Joint index map for Unitree G1 29-DoF (unitree_hg LowState_.motor_state order)."""

G1_NUM_MOTOR = 29

JOINT_NAMES = [
    # legs
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    # waist
    "waist_yaw", "waist_roll", "waist_pitch",
    # left arm
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    # right arm
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
assert len(JOINT_NAMES) == G1_NUM_MOTOR

GROUPS = {
    "left_leg": range(0, 6),
    "right_leg": range(6, 12),
    "waist": range(12, 15),
    "left_arm": range(15, 22),
    "right_arm": range(22, 29),
}

# Inspire RH56 hands: 6 motors per hand, order per Unitree docs
INSPIRE_FINGER_NAMES = ["pinky", "ring", "middle", "index", "thumb_bend", "thumb_rotation"]

# Joints writable through rt/arm_sdk (arms + waist). Order used by Action.arm_q.
ARM_SDK_JOINTS = list(range(15, 29)) + [12, 13, 14]   # L arm 7, R arm 7, waist yaw/roll/pitch
ARM_SDK_NAMES = [JOINT_NAMES[i] for i in ARM_SDK_JOINTS]
ARM_SDK_WEIGHT_SLOT = 29   # motor_cmd[29].q = arm_sdk blend weight (0 off .. 1 full)

# Inspire hands on rt/inspire/{cmd,state}: 12 motors, ids 0-5 RIGHT, 6-11 LEFT. q in [0,1], 0 closed, 1 open.
HAND_NAMES = [f"right_{n}" for n in INSPIRE_FINGER_NAMES] + [f"left_{n}" for n in INSPIRE_FINGER_NAMES]
