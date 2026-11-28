"""Full-G1 seating map and end-to-end (alignment -> finishing press -> seated) evaluator.

Connects RL slab alignment policies to press.py's finishing press in a single full-G1 MuJoCo
scene (Unitree G1 + Inspire hands + deformable batt, either `mix` from slab_model.add_mixed_slab
or `biaxial-firm` from sim.flexible_slab), using elliptic friction cones (impratio=10).

Subcommands:
    seating-map   Start the slab on the rails over cavity 1 across an (along, across, yaw) grid
                  plus "near edge up" states, run the G1 finishing press, and measure seating.
    press-ablate  Compare finishing press patterns / forces / inward depths on representative poses.
    e2e           Full pipeline: random capped starts (toward / diagonal / along, nearest corner
                  overhang <= 10 cm past near rail) -> policy alignment -> finishing press -> seated?

Example:
    uv run --python 3.12 --with mujoco==3.2.7 --with "numpy>=1.26,<3" --with pillow -- \\
        python -m sim.press_in seating-map --slab-model mix --friction 1.3 --workers 8
"""

import argparse
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import pickle
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sim.flexible_slab import SEGMENTS, add_flexible_slab
from sim.panel_scene import ASSETS, vec
import slab_model as sm
import slab_policy as sp

DIMS = json.loads((ASSETS / "dimensions.json").read_text())
SEATED_TOL_CM = 2.0
OVERHANG_CAP_M = 0.10


# ---- Policy adapter (supports .npz ELU & SB3 .zip Tanh; 5/6/12 inputs; 4/5/8 outputs)

class Sb3MlpPolicy:
    """Pure-numpy loader for Stable-Baselines3 PPO MlpPolicy .zip checkpoints (zero torch dep)."""

    def __init__(self, path):
        with zipfile.ZipFile(path) as outer:
            meta = json.loads(outer.read("data").decode())
            pth = outer.read("policy.pth")
        with zipfile.ZipFile(io.BytesIO(pth)) as inner:
            prefix = inner.namelist()[0].split("/")[0]
            storages = {}

            class _Unpickler(pickle.Unpickler):
                def persistent_load(self, pid):
                    _, _, key, _, _ = pid
                    if key not in storages:
                        raw = inner.read(f"{prefix}/data/{key}")
                        storages[key] = np.frombuffer(raw, dtype=np.float32).copy()
                    return storages[key]

                def find_class(self, module, name):
                    if module == "torch._utils" and name == "_rebuild_tensor_v2":
                        def rebuild(storage, offset, size, stride, *args):
                            return storage[offset:offset + int(np.prod(size))].reshape(size)
                        return rebuild
                    if module == "torch" and name.endswith("Storage"):
                        return np.float32
                    if module == "collections" and name == "OrderedDict":
                        return OrderedDict
                    return super().find_class(module, name)

            sd = _Unpickler(io.BytesIO(inner.read(f"{prefix}/data.pkl"))).load()

        layer_ids = sorted(
            int(k.split(".")[2])
            for k in sd
            if k.startswith("mlp_extractor.policy_net.") and k.endswith(".weight")
        )
        self.layers = [
            (sd[f"mlp_extractor.policy_net.{i}.weight"].astype(np.float32),
             sd[f"mlp_extractor.policy_net.{i}.bias"].astype(np.float32))
            for i in layer_ids
        ]
        self.layers.append((sd["action_net.weight"].astype(np.float32),
                            sd["action_net.bias"].astype(np.float32)))
        self.inputs = int(self.layers[0][0].shape[1])
        self.outputs = int(self.layers[-1][0].shape[0])
        self.activation = "tanh"
        pk = meta.get("policy_kwargs") or {}
        act_str = str(pk.get("activation_fn", "")).lower()
        if "relu" in act_str:
            self.activation = "relu"
        elif "elu" in act_str:
            self.activation = "elu"
        self.std = np.exp(sd["log_std"].astype(np.float32)) if "log_std" in sd else np.full(self.outputs, 0.2)
        self.rng = np.random.default_rng()

    def predict(self, obs, deterministic=True):
        h = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                if self.activation == "relu":
                    h = np.maximum(h, 0.0)
                elif self.activation == "elu":
                    h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
                else:
                    h = np.tanh(h)
        if not deterministic:
            h = h + self.rng.normal(0.0, self.std, h.shape)
        return np.clip(h, -1.0, 1.0), None


def load_any_policy(path):
    path = Path(path)
    if path.suffix == ".npz":
        pol = sp.ArrayPolicy(path)
        pol.inputs = int(pol.layers[0][0].shape[1])
        pol.outputs = int(pol.layers[-1][0].shape[0])
        return pol
    if path.suffix == ".zip":
        return Sb3MlpPolicy(path)
    raise ValueError(f"Unsupported policy file: {path}")


def build_obs(in_dim, offset, yaw, sweeps_left, confidence=1.0, history=None):
    base = [offset[0] / sp.POSE_SCALE, offset[1] / sp.POSE_SCALE,
            float(np.sin(2 * yaw)), float(np.cos(2 * yaw)), float(sweeps_left)]
    if in_dim == 5:
        return np.array(base, dtype=np.float32)
    if in_dim == 6:
        return np.array(base + [float(confidence)], dtype=np.float32)
    if in_dim == 12:
        if history is None:
            last_act, moved, turned = np.zeros(4), np.zeros(2), 0.0
        else:
            last_act, moved, turned = history
        extra = [
            *np.asarray(last_act, float).reshape(4),
            float(moved[0]) / sp.POSE_SCALE,
            float(moved[1]) / sp.POSE_SCALE,
            float(sp.wrap(float(turned))) / 0.5,
        ]
        return np.array(base + extra, dtype=np.float32)
    raise ValueError(f"Unsupported policy input dim {in_dim}")


def decide_any(policy, along, across, yaw, sweeps_left=1.0, confidence=1.0, history=None,
               ready_along=0.02, ready_yaw_deg=3.0, ready_across=(-0.04, 0.005)):
    """Universal policy decision supporting 5/6/12 inputs and 4/5/8 outputs."""
    offset = np.array([along, across], float)
    yaw = float(sp.wrap(yaw))
    ready = bool(
        abs(offset[0]) <= ready_along
        and abs(yaw) <= np.radians(ready_yaw_deg)
        and ready_across[0] <= offset[1] <= ready_across[1]
    )
    obs = build_obs(policy.inputs, offset, yaw, sweeps_left, confidence=confidence, history=history)
    action = np.asarray(policy.predict(obs, deterministic=True)[0], float)

    if policy.outputs == 8:
        sweeps = []
        for side, part in ((-1, action[:4]), (1, action[4:8])):
            out = (np.clip(part[0], -1, 1) + 1.0) / 2.0
            first = out if side > 0 else -max(out, 1e-12)
            sweeps.append(sp.sweep_from_action([first, part[1], part[2], part[3]], offset, yaw, "front"))
        return {"mode": "dual", "sweeps": sweeps, "press": ready, "action": action.tolist()}

    bimanual = bool(policy.outputs >= 5 and action[4] > 0.0)
    x, y, height, heading, length, on_top = sp.sweep_from_action(action[:4], offset, yaw, "front")
    if bimanual:
        dy = length * np.sin(heading)
        heading = float(np.arctan2(dy, 0.0))
        length = float(abs(dy))
    return {
        "mode": "bimanual" if bimanual else "single",
        "sweep": (x, y, height, heading, length, on_top),
        "press": ready,
        "action": action.tolist(),
    }


# ---- Scene & Robot wrapper with contact force tracking and elliptic friction

def add_press_in_scene(cfg, slab_kind="mix", friction=1.3, soft_tray=True):
    """Add both measured trays and the requested deformable slab (`mix` or `biaxial-firm`)."""
    def scene(root):
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        if asset.find("material[@name='insulation']") is None:
            ET.SubElement(asset, "texture", name="insulation", type="2d", file=str(ASSETS / "insulation.png"))
            ET.SubElement(asset, "material", name="insulation", texture="insulation", texuniform="false", specular=".08")

        world = root.find("worldbody")
        yaw = np.radians(cfg.yaw_deg)
        frame = ET.SubElement(world, "body", name="trays", pos=f"{cfg.standoff} {cfg.shift} 0",
                              quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
        width, length, rim = DIMS["outer_width"], DIMS["outer_length"], DIMS["rim_width"]
        depth, back = DIMS["cavity_depth"], DIMS["backing_thickness"]
        tray_contact = (
            {"solref": "0.02 1.0", "solimp": "0.3 0.95 0.02 0.5 2"}
            if soft_tray else {"solref": ".01 1"}
        )

        def box(name, centre, size, rgba):
            ET.SubElement(frame, "geom", name=name, type="box", pos=" ".join(f"{v:.4f}" for v in centre),
                          size=" ".join(f"{v / 2:.4f}" for v in size), rgba=rgba,
                          contype="1", conaffinity="3", priority="1",
                          friction=f"{friction} .01 .001", **tray_contact)

        for index, offset in enumerate((0.0, width + cfg.tray_gap), start=1):
            timber, osb, rail_z = "0.86 0.74 0.52 1", "0.80 0.70 0.45 1", cfg.rim_height - depth / 2
            # Give the backing 10 cm solid support underneath (same top surface at rim_height - depth)
            # so soft solimp (2 cm width) cannot tunnel through a 1.2 cm thin plate under 40 N press loads.
            back_thick = max(back, 0.10) if soft_tray else back
            box(f"tray{index}_backing", (offset + width / 2, 0, cfg.rim_height - depth - back_thick / 2), (width, length, back_thick), osb)
            box(f"tray{index}_near_rail", (offset + rim / 2, 0, rail_z), (rim, length, depth), timber)
            box(f"tray{index}_far_rail", (offset + width - rim / 2, 0, rail_z), (rim, length, depth), timber)
            for sign, end in ((-1, "right"), (1, "left")):
                box(f"tray{index}_end_rail_{end}", (offset + width / 2, sign * (length - rim) / 2, rail_z),
                    (DIMS["inner_width"], rim, depth), timber)

        slab_z = cfg.rim_height + depth / 2 + 0.015
        slab = ET.SubElement(world, "body", name="slab", pos=vec((cfg.standoff + width / 2, cfg.shift, slab_z)),
                             quat=vec((np.sqrt(0.5), 0, 0, np.sqrt(0.5))))
        ET.SubElement(slab, "freejoint", name="slab_free")
        tendons = root.find("tendon") or ET.SubElement(root, "tendon")
        if slab_kind == "mix":
            sm.add_mixed_slab(slab, DIMS, deformable=None, tendons=tendons)
        elif slab_kind in ("biaxial-firm", "biaxial", "coupled-strips"):
            add_flexible_slab(slab, DIMS, deformable=None, tendons=tendons, slab_model=slab_kind)
        else:
            raise ValueError(f"Unknown slab_kind: {slab_kind}")
        for geom in slab.findall(".//geom[@type='box']"):
            geom.set("rgba", "0.62 0.50 0.36 1")
            geom.set("group", "0")

    return scene


def _make_robot(directory, cfg, slab_kind="mix", friction=1.3, elliptic=True):
    import g1_arms as g

    class TrackedSimRobot(g.SimRobot):
        def __init__(self):
            super().__init__(directory, add_press_in_scene(cfg, slab_kind=slab_kind, friction=friction),
                             viewer=False, fingers=cfg.sim_fingers, face=cfg.face)
            if elliptic:
                self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
                self.model.opt.impratio = 10.0
            self.slab_body_ids = {
                b for b in range(self.model.nbody)
                if self.model.body(b).name.startswith(("slab", "section_", "pad_"))
            }
            self.tray_body_id = self.model.body("trays").id
            self.finger_act_ids = [
                self.model.actuator(f"{prefix}_{motor}").id
                for prefix in "LR" for motor in g.FINGER_MOTORS[2:]
            ]
            self.fingers_val = cfg.sim_fingers
            self.peak_hand_force_n = 0.0
            self.track_forces = False

        def reset_force_tracker(self, enabled=True):
            self.peak_hand_force_n = 0.0
            self.track_forces = enabled

        def reset_arm_pose(self, q_pose):
            mujoco.mj_resetData(self.model, self.data)
            for aid in self.finger_act_ids:
                self.data.ctrl[aid] = self.fingers_val
            self.data.qpos[self.qadr] = q_pose
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.command(q_pose, np.zeros(17), g.KP, g.KD, np.zeros(17), 1.0)

        def tick(self):
            super().tick()
            if not self.track_forces:
                return
            total = 0.0
            wrench = np.zeros(6)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                b1 = self.model.geom_bodyid[c.geom1]
                b2 = self.model.geom_bodyid[c.geom2]
                in1, in2 = b1 in self.slab_body_ids, b2 in self.slab_body_ids
                if in1 == in2:
                    continue
                other = b2 if in1 else b1
                if other in (0, self.tray_body_id):
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                total += float(np.linalg.norm(wrench[:3]))
            if total > self.peak_hand_force_n:
                self.peak_hand_force_n = total

    return TrackedSimRobot()


# ---- Geometry & Slab State Measurements

def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], float)


def place_slab(robot, cfg, along_cm, across_cm, yaw_deg, mode="on_rails", settle_steps=350, arm_pose=None):
    """Reset the robot to `arm_pose` (or PARK) and settle the slab on_rails or near_edge_up."""
    import g1_arms as g

    pose_arm = g.PARK if arm_pose is None else np.asarray(arm_pose, float)
    robot.reset_arm_pose(pose_arm)

    tray1_center = np.array([cfg.standoff + DIMS["outer_width"] / 2, cfg.shift])
    slab_q = robot.model.joint("slab_free").qposadr[0]
    depth = DIMS["cavity_depth"]
    inner_w = DIMS["inner_width"]

    yaw_world = np.pi / 2 + np.radians(yaw_deg)
    q_yaw = np.array([np.cos(yaw_world / 2), 0.0, 0.0, np.sin(yaw_world / 2)])
    slab_xy = tray1_center + np.array([across_cm / 100.0, -along_cm / 100.0])

    if mode == "on_rails":
        z = cfg.rim_height + depth / 2 + 0.012
        quat = q_yaw
    elif mode == "near_edge_up":
        tilt = float(np.arcsin(min(0.95, (depth + 0.008) / inner_w)))
        q_roll = np.array([np.cos(tilt / 2), np.sin(tilt / 2), 0.0, 0.0])
        quat = quat_mul(q_yaw, q_roll)
        z = cfg.rim_height - depth / 2 + (depth / 2) * np.cos(tilt) + (depth / 2) + 0.008
    else:
        raise ValueError(f"Unknown start mode: {mode}")

    robot.data.qpos[slab_q:slab_q + 7] = (*slab_xy, z, *quat)
    mujoco.mj_forward(robot.model, robot.data)
    # Hold the arm statically at pose_arm while the slab settles under gravity.
    for _ in range(settle_steps):
        q, dq = robot.state()
        robot.data.qfrc_applied[robot.dadr] = np.clip(g.KP * (pose_arm - q) - g.KD * dq, -robot.limit, robot.limit)
        mujoco.mj_step(robot.model, robot.data)


def measure_slab(robot, cfg):
    """Measure slab pose and all 13 sections x 2 outer long-edge bottom heights above seated."""
    tray1_center = np.array([cfg.standoff + DIMS["outer_width"] / 2, cfg.shift])
    seated_bottom_z = cfg.rim_height - DIMS["cavity_depth"]
    seated_center_z = cfg.rim_height - DIMS["cavity_depth"] / 2

    slab_id = robot.model.body("slab").id
    pos = robot.data.xpos[slab_id][:2] - tray1_center
    rot = robot.data.xmat[slab_id].reshape(3, 3)
    world_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    along_m, across_m = float(-pos[1]), float(pos[0])
    yaw_rad = float(sp.wrap(world_yaw - np.pi / 2))

    lane_z = {0: [], 2: []}
    lane_x = {0: [], 2: []}
    for i in range(SEGMENTS):
        for lane in (0, 2):
            gid = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, f"base_{i}_{lane}")
            if gid < 0:
                continue
            half = robot.model.geom_size[gid]
            gpos = robot.data.geom_xpos[gid]
            gmat = robot.data.geom_xmat[gid].reshape(3, 3)
            sy = -1.0 if lane == 0 else 1.0
            for sx in (-1.0, 1.0):
                pt = gpos + gmat @ np.array([sx * half[0], sy * half[1], -half[2]])
                lane_z[lane].append((pt[2] - seated_bottom_z) * 100.0)
                lane_x[lane].append(pt[0])

    if np.mean(lane_x[2]) <= np.mean(lane_x[0]):
        near_h, far_h = np.asarray(lane_z[2]), np.asarray(lane_z[0])
    else:
        near_h, far_h = np.asarray(lane_z[0]), np.asarray(lane_z[2])

    all_h = np.concatenate([near_h, far_h])
    max_edge_cm = float(all_h.max())
    min_edge_cm = float(all_h.min())
    near_max_cm, near_min_cm = float(near_h.max()), float(near_h.min())
    far_max_cm, far_min_cm = float(far_h.max()), float(far_h.min())
    center_z_cm = (float(robot.data.xpos[slab_id][2]) - seated_center_z) * 100.0

    end0_max = float(max(near_h[:2].max(), far_h[:2].max()))
    end12_max = float(max(near_h[-2:].max(), far_h[-2:].max()))
    # Pressed middle zone: sections 3..9 (indices 6..20, covering roughly +-32 cm)
    mid_near_max = float(near_h[6:20].max())
    mid_far_max = float(far_h[6:20].max())
    mid_max = float(max(mid_near_max, mid_far_max))

    off = (min_edge_cm < -8.0) or (abs(along_m) > 0.65) or (abs(across_m) > 0.55)
    in_cavity = (not off) and (abs(along_m) < 0.12) and (abs(across_m) < 0.12) and (min_edge_cm > -3.0)
    seated = bool(in_cavity and max_edge_cm <= SEATED_TOL_CM)

    if off:
        outcome = "off"
    elif seated:
        outcome = "seated"
    elif in_cavity and far_max_cm <= 3.0 and near_min_cm >= 4.0:
        outcome = "near edge up"
    elif in_cavity and near_max_cm <= 3.0 and far_min_cm >= 4.0:
        outcome = "far edge up"
    elif in_cavity and mid_max <= 2.5 and (end0_max > 2.5 or end12_max > 2.5):
        outcome = "in, one end up"
    else:
        outcome = "on top"

    return {
        "seated": seated,
        "outcome": outcome,
        "along_cm": round(along_m * 100.0, 2),
        "across_cm": round(across_m * 100.0, 2),
        "yaw_deg": round(float(np.degrees(yaw_rad)), 2),
        "max_edge_cm": round(max_edge_cm, 2),
        "near_max_cm": round(near_max_cm, 2),
        "near_min_cm": round(near_min_cm, 2),
        "far_max_cm": round(far_max_cm, 2),
        "far_min_cm": round(far_min_cm, 2),
        "mid_near_max_cm": round(mid_near_max, 2),
        "mid_far_max_cm": round(mid_far_max, 2),
        "mid_max_cm": round(mid_max, 2),
        "end_max_cm": round(max(end0_max, end12_max), 2),
        "center_z_cm": round(center_z_cm, 2),
    }


def corner_overhang_outer_m(along_m, across_m, yaw_rad):
    """How far the nearest slab corner overhangs past the tray 1 near OUTER rail edge (m)."""
    half_l = DIMS["inner_length"] / 2
    half_w = DIMS["inner_width"] / 2
    y_min = across_m - half_l * abs(np.sin(yaw_rad)) - half_w * np.cos(yaw_rad)
    return float((-DIMS["outer_width"] / 2) - y_min)


# ---- Plan & Run helpers (pre-planned ONCE in main process, shared to workers)

def plan_dual_independent_sweep(body, checker, cfg, layout, sweeps, rng):
    """Plan two independent hand sweeps (8-output policy): left sweep first, right sweep second."""
    import g1_arms as g
    import press

    left_s, right_s = sweeps
    left_acts = left_s[4] >= 0.02
    right_acts = right_s[4] >= 0.02
    if not left_acts and not right_acts:
        return None
    if left_acts and not right_acts:
        return press.plan_sweep(body, checker, cfg, layout, left_s[:5], rng, on_top=left_s[5])
    if right_acts and not left_acts:
        return press.plan_sweep(body, checker, cfg, layout, right_s[:5], rng, on_top=right_s[5])

    saved_twist = cfg.sweep_twist_deg
    cfg.sweep_twist_deg = 0.0
    try:
        left = press.plan_sweep(body, checker, cfg, layout, left_s[:5], rng, on_top=left_s[5])
        right = press.plan_sweep(body, checker, cfg, layout, right_s[:5], rng, on_top=right_s[5])
    finally:
        cfg.sweep_twist_deg = saved_twist

    def combine(ql_list, qr_list):
        n = max(len(ql_list), len(qr_list))
        out = []
        for i in range(n):
            ql = ql_list[min(i, len(ql_list) - 1)]
            qr = qr_list[min(i, len(qr_list) - 1)]
            q = layout["ready"].copy()
            q[g.SIDES["left"]] = ql[g.SIDES["left"]]
            q[g.SIDES["right"]] = qr[g.SIDES["right"]]
            if not checker.clear(q):
                raise g.Abort("dual sweep caused arm-to-arm or tray collision")
            out.append(q)
        return out

    d = left["direction"] + right["direction"]
    return {
        "side": "both",
        "enter": combine(left["enter"], right["enter"]),
        "along": combine(left["along"], right["along"]) if (left["along"] or right["along"]) else [],
        "leave": combine(left["leave"], right["leave"]),
        "covered": min(left["covered"], right["covered"]),
        "direction": d / max(1e-6, np.linalg.norm(d)),
    }


def preplan_press_specs(model_dir, press_specs, use_hand=False):
    """Plan all unique press layouts ONCE in the main process so workers skip IK."""
    import g1_arms as g
    import press

    first_segs, first_in, first_ov = press_specs[0]
    cfg = press.parse(["sweep", "--model-dir", model_dir,
                       "--overpress", str(first_ov), "--inward", str(first_in)])
    directory = g.model_directory(cfg.model_dir)
    presser = g.Body(directory, cfg.face, along=cfg.sweep_contact if use_hand else None)
    unique = {}
    for segs, inward, overpress in press_specs:
        key = (tuple(segs), float(inward), float(overpress))
        if key in unique:
            continue
        pcfg = argparse.Namespace(**vars(cfg))
        pcfg.segments = list(segs)
        pcfg.inward = float(inward)
        pcfg.overpress = float(overpress)
        checker = press.Checker(press.TrayScene(directory, pcfg), pcfg)
        playout = press.plan(presser, checker, pcfg)
        unique[key] = (vars(pcfg), playout)

    base_layout = unique[(tuple(first_segs), float(first_in), float(first_ov))][1]
    if base_layout is None:
        raise RuntimeError("No clear base press layout")
    planned_list = [unique[(tuple(s), float(i), float(o))] for s, i, o in press_specs]
    return vars(cfg), base_layout, planned_list


def _run_preplanned_passes(player, wrist, cfg, planned_list, press_force, hold, stop_when_seated=True):
    """Run pre-planned press passes starting from ready pose."""
    import g1_arms as g
    import press

    aborts = 0
    peak_est = 0.0
    player.robot.reset_force_tracker(True)
    for pcfg_dict, playout in planned_list:
        if stop_when_seated and measure_slab(player.robot, cfg)["seated"]:
            break
        if playout is None:
            aborts += 1
            continue
        pcfg = argparse.Namespace(**pcfg_dict)
        press_layout = {**playout, "transit": [playout["ready"]]}
        try:
            res = press.run_pass(player, wrist, pcfg, press_layout, pause=lambda _: None,
                                 limit=press_force, hold=hold)
            for r in res:
                if "peak_force_n" in r:
                    peak_est = max(peak_est, float(r["peak_force_n"]))
        except g.Abort:
            aborts += 1
            try:
                player.target = player.robot.state()[0].copy()
                player.move([playout["ready"]], label="press recover")
            except g.Abort:
                break
    peak_con = float(player.robot.peak_hand_force_n)
    player.robot.reset_force_tracker(False)
    for _ in range(150):
        mujoco.mj_step(player.robot.model, player.robot.data)
    return aborts, round(peak_est, 1), round(peak_con, 1)


def _run_tuck_sweeps(player, hand, checker, cfg, layout, tuck_list, rng):
    """Run short inward tuck sweeps along the near rail before vertical pressing."""
    import g1_arms as g
    import press

    aborts = 0
    for sweep in tuck_list:
        try:
            planned = press.plan_sweep(hand, checker, cfg, layout, sweep, rng, on_top=False)
            press.run_sweep(player, hand, cfg, planned)
        except g.Abort:
            aborts += 1
            try:
                player.target = player.robot.state()[0].copy()
                player.move([layout["ready"]], label="tuck recover")
            except g.Abort:
                break
    return aborts


# ---- Worker cache (reuses Body, Checker, and TrackedSimRobot across jobs)

_W_CTX = {}


def _worker_resources(model_dir, cfg_dict, slab_kind, friction, elliptic, need_sweep=False):
    import g1_arms as g
    import press

    cfg = argparse.Namespace(**cfg_dict)
    bkey = (model_dir, cfg.face, cfg.sweep_contact, need_sweep)
    if bkey not in _W_CTX:
        directory = g.model_directory(model_dir)
        wrist = g.Body(directory, cfg.face)
        hand = g.Body(directory, cfg.face, along=cfg.sweep_contact) if need_sweep else None
        checker = press.Checker(press.TrayScene(directory, cfg), cfg) if need_sweep else None
        _W_CTX[bkey] = (directory, wrist, hand, checker)
    directory, wrist, hand, checker = _W_CTX[bkey]

    rkey = ("robot", model_dir, slab_kind, friction, elliptic)
    if rkey not in _W_CTX:
        _W_CTX[rkey] = _make_robot(directory, cfg, slab_kind=slab_kind, friction=friction, elliptic=elliptic)
    return cfg, wrist, hand, checker, _W_CTX[rkey]


def _seating_worker(job):
    import g1_arms as g

    (model_dir, cfg_dict, base_layout, planned_list, tuck_list, use_hand, slab_kind, friction,
     mode, along_cm, across_cm, yaw_deg, press_force, hold, elliptic) = job
    need_sweep = bool(tuck_list) or bool(use_hand)
    cfg, wrist, hand, checker, robot = _worker_resources(
        model_dir, cfg_dict, slab_kind, friction, elliptic, need_sweep=need_sweep
    )
    presser = hand if use_hand else wrist
    ready = np.asarray(base_layout["ready"], float)
    place_slab(robot, cfg, along_cm, across_cm, yaw_deg, mode=mode, arm_pose=ready)
    before = measure_slab(robot, cfg)

    aborts = 0
    peak_est, peak_con = 0.0, 0.0
    if not before["seated"]:
        player = g.Player(robot, presser, speed=cfg.speed)
        player.home = ready.copy()
        player.target = ready.copy()
        player.trail = [ready.copy()]
        player.weight = 1.0
        if tuck_list:
            aborts += _run_tuck_sweeps(player, hand, checker, cfg, base_layout, tuck_list, np.random.default_rng(0))
        p_aborts, peak_est, peak_con = _run_preplanned_passes(
            player, presser, cfg, planned_list, press_force, hold, stop_when_seated=True
        )
        aborts += p_aborts
    after = measure_slab(robot, cfg)

    return {
        "slab_model": slab_kind,
        "friction": friction,
        "mode": mode,
        "start": {"along_cm": along_cm, "across_cm": across_cm, "yaw_deg": yaw_deg},
        "pre_seated": before["seated"],
        "before": before,
        "after": after,
        "seated": after["seated"],
        "max_edge_cm": after["max_edge_cm"],
        "press_aborts": aborts,
        "peak_est_force_n": peak_est,
        "peak_contact_force_n": peak_con,
    }


def _e2e_worker(job):
    import g1_arms as g
    import press

    (model_dir, cfg_dict, base_layout, planned_list, tuck_list, use_hand, policy_path, slab_kind, friction,
     kind, seed, along_cm, across_cm, yaw_deg, sweeps, press_force, hold, ready_tol,
     press_even_if_unaligned, elliptic) = job
    cfg, wrist, hand, checker, robot = _worker_resources(
        model_dir, cfg_dict, slab_kind, friction, elliptic, need_sweep=True
    )
    presser = hand if use_hand else wrist
    policy = load_any_policy(policy_path)
    ready = np.asarray(base_layout["ready"], float)
    place_slab(robot, cfg, along_cm, across_cm, yaw_deg, mode="on_rails", arm_pose=ready)
    before = measure_slab(robot, cfg)

    tray1_center = np.array([cfg.standoff + DIMS["outer_width"] / 2, cfg.shift])
    slab_id = robot.model.body("slab").id

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        world_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(sp.wrap(world_yaw - np.pi / 2))

    player = g.Player(robot, wrist, speed=cfg.speed)
    player.home = ready.copy()
    player.target = ready.copy()
    player.trail = [ready.copy()]
    player.weight = 1.0

    rng = np.random.default_rng(seed)
    align_aborts = 0
    press_aborts = 0
    sweeps_done = 0
    aligned = False
    peak_est, peak_con = 0.0, 0.0
    r_along, r_yaw, r_across = ready_tol

    prev_pose, last_act = None, np.zeros(4, dtype=np.float32)
    horizon_denom = 14.0 if policy.inputs == 12 else float(sweeps)
    for k in range(1, sweeps + 1):
        pose = read_pose()
        state_now = measure_slab(robot, cfg)
        if state_now["outcome"] == "off":
            break
        if state_now["seated"]:
            aligned = True
            break
        hist = (np.zeros(4), np.zeros(2), 0.0) if prev_pose is None else (
            last_act, np.array(pose[:2]) - np.array(prev_pose[:2]), pose[2] - prev_pose[2]
        )
        choice = decide_any(policy, *pose, sweeps_left=max(0.0, 1.0 - (k - 1) / horizon_denom),
                            confidence=1.0, history=hist,
                            ready_along=r_along, ready_yaw_deg=r_yaw, ready_across=r_across)
        if choice["press"]:
            aligned = True
            break
        sweeps_done += 1
        try:
            if choice["mode"] == "dual":
                planned = plan_dual_independent_sweep(hand, checker, cfg, base_layout, choice["sweeps"], rng)
            elif choice["mode"] == "bimanual":
                planned = press.plan_bimanual_sweep(hand, checker, cfg, base_layout, choice["sweep"][:5], rng)
            else:
                planned = press.plan_sweep(hand, checker, cfg, base_layout, choice["sweep"][:5], rng,
                                           on_top=choice["sweep"][5])
            if planned is not None:
                press.run_sweep(player, hand, cfg, planned)
        except g.Abort:
            align_aborts += 1
            try:
                player.target = player.robot.state()[0].copy()
                player.move([ready], label="recover")
            except g.Abort:
                break
        prev_pose, last_act = pose, np.asarray(choice["action"][:4], dtype=np.float32)

    after_align = measure_slab(robot, cfg)
    if not aligned and after_align["outcome"] != "off":
        pose = read_pose()
        aligned = bool(
            after_align["seated"]
            or (abs(pose[0]) <= r_along and abs(pose[2]) <= np.radians(r_yaw)
                and r_across[0] <= pose[1] <= r_across[1])
        )

    if (aligned or press_even_if_unaligned) and after_align["outcome"] != "off" and not after_align["seated"]:
        if tuck_list:
            press_aborts += _run_tuck_sweeps(player, hand, checker, cfg, base_layout, tuck_list, rng)
        p_ab, peak_est, peak_con = _run_preplanned_passes(
            player, presser, cfg, planned_list, press_force, hold, stop_when_seated=True
        )
        press_aborts += p_ab

    after = measure_slab(robot, cfg)
    return {
        "policy": Path(policy_path).name,
        "slab_model": slab_kind,
        "friction": friction,
        "kind": kind,
        "seed": seed,
        "start": {"along_cm": round(along_cm, 2), "across_cm": round(across_cm, 2), "yaw_deg": round(yaw_deg, 2)},
        "before": before,
        "after_align": after_align,
        "after": after,
        "aligned": aligned,
        "seated": after["seated"],
        "sweeps": sweeps_done,
        "align_aborts": align_aborts,
        "press_aborts": press_aborts,
        "peak_est_force_n": peak_est,
        "peak_contact_force_n": peak_con,
    }


# ---- Start sampling for E2E (capped so nearest corner overhangs near outer rail <= 10 cm)

def sample_capped_starts(kind, count, seed=100):
    """Sample (along_cm, across_cm, yaw_deg) matching slab_env distributions with <= 10 cm near overhang."""
    rng = np.random.default_rng(seed)
    starts = []
    attempts = 0
    while len(starts) < count and attempts < 10000:
        attempts += 1
        sign = rng.choice([-1, 1], size=2)
        along = rng.uniform(-0.05, 0.05)
        across = rng.uniform(-0.06, 0.04)
        yaw = float(sign[0] * np.radians(rng.uniform(0, 6)))
        if kind == "toward":
            across = float(-rng.uniform(0.06, 0.14))
        elif kind == "diagonal":
            yaw = float(sign[0] * np.radians(rng.uniform(8, 22)))
            across = float(rng.uniform(-0.04, 0.04))
        elif kind == "along":
            along = float(sign[1] * rng.uniform(0.06, 0.20))
            across = float(rng.uniform(-0.05, 0.03))
        else:
            raise ValueError(f"Unknown start kind: {kind}")

        if corner_overhang_outer_m(along, across, yaw) > OVERHANG_CAP_M:
            continue
        if sp.ready_to_press(np.array([along, across]), yaw):
            continue
        starts.append((along * 100.0, across * 100.0, float(np.degrees(yaw))))
    return starts


# ---- Press patterns: (list of (segments, inward, overpress), optional pre-press inward tuck sweeps)
# Tuck sweep format: (x, y, height_above_rim, heading_rad, length) in slab_policy tray-block frame.
# Outer near rail is at y = -0.6425; inner near face is at y = -0.5925; heading +pi/2 is inward (+y).

PRESS_PATTERNS = {
    "default_1pass": (
        [([0.12, 0.30, -0.12, -0.30], 0.06, 0.02)],
        [],
        False,
    ),
    "default_2pass": (
        [([0.12, 0.30, -0.12, -0.30], 0.06, 0.02),
         ([0.12, 0.30, -0.12, -0.30], 0.06, 0.02)],
        [],
        False,
    ),
    "ends_wide": (
        [([0.12, 0.25, 0.36, -0.12, -0.25, -0.36], 0.06, 0.02)],
        [],
        True,
    ),
    "inward_12": (
        [([0.12, 0.30, -0.12, -0.30], 0.12, 0.02)],
        [],
        False,
    ),
    "tuck_then_press": (
        [([0.12, 0.30, -0.12, -0.30], 0.06, 0.03)],
        [
            (-0.24, -0.68, 0.03, float(np.pi / 2), 0.10),
            (+0.24, -0.68, 0.03, float(np.pi / 2), 0.10),
        ],
        False,
    ),
}


# ---- CLI Commands

def cmd_seating_map(args):
    press_specs, tuck_list, use_hand = PRESS_PATTERNS[args.pattern]
    t0 = time.perf_counter()
    cfg_dict, base_layout, planned_list = preplan_press_specs(args.model_dir, press_specs, use_hand=use_hand)
    print(f"Pre-planned IK in {time.perf_counter() - t0:.1f}s (use_hand={use_hand})", flush=True)

    if args.mode == "grid":
        jobs = []
        seen = set()

        def add(mode, a, c, y):
            key = (mode, a, c, y)
            if key not in seen:
                seen.add(key)
                jobs.append(key)

        if args.full_grid:
            for along in (0.0, 1.0, 2.0, 4.0):
                for across in (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0):
                    for yaw in (0.0, 1.0, 2.0, 4.0):
                        add("on_rails", along, across, yaw)
        else:
            # 1) across x yaw at along=0 (includes -0.5 and +0.5 around the critical transition!)
            for across in (-4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0):
                for yaw in (0.0, 1.0, 2.0, 4.0):
                    add("on_rails", 0.0, across, yaw)
            # 2) along x across at yaw=0
            for along in (1.0, 2.0, 4.0):
                for across in (-4.0, -2.0, -1.0, -0.5, 0.0, 1.0):
                    add("on_rails", along, across, 0.0)
            # 3) along x yaw at across=-0.5 and across=-1.5
            for along in (1.0, 2.0, 4.0):
                for yaw in (1.0, 2.0, 4.0):
                    add("on_rails", along, -0.5, yaw)
            for along, yaw in ((1.0, 1.0), (2.0, 2.0), (4.0, 4.0)):
                add("on_rails", along, -1.5, yaw)
            # 4) Near edge up states (far edge already inside cavity)
            for along, yaw in ((0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (0.0, 4.0),
                               (1.0, 0.0), (2.0, 0.0), (4.0, 0.0), (2.0, 2.0)):
                add("near_edge_up", along, -2.5, yaw)
    elif args.mode == "spot":
        jobs = [
            ("on_rails", 0.0, -4.0, 0.0),
            ("on_rails", 0.0, -2.0, 0.0),
            ("on_rails", 0.0, -1.0, 0.0),
            ("on_rails", 0.0, -0.5, 0.0),
            ("on_rails", 0.0, 0.0, 0.0),
            ("on_rails", 0.0, 0.5, 0.0),
            ("on_rails", 0.0, 1.0, 0.0),
            ("on_rails", 1.0, -0.5, 1.0),
            ("on_rails", 2.0, -0.5, 2.0),
            ("on_rails", 4.0, -0.5, 4.0),
            ("on_rails", 0.0, -1.0, 2.0),
            ("on_rails", 0.0, -1.0, 4.0),
            ("near_edge_up", 0.0, -2.5, 0.0),
            ("near_edge_up", 2.0, -2.5, 2.0),
        ]
    else:
        jobs = [
            ("on_rails", 0.0, -0.5, 0.0),
            ("on_rails", 0.0, -1.5, 0.0),
            ("on_rails", 1.0, -0.5, 1.0),
            ("near_edge_up", 0.0, -2.5, 0.0),
        ]

    work = [
        (args.model_dir, cfg_dict, base_layout, planned_list, tuck_list, use_hand, args.slab_model, args.friction,
         m, a, c, y, args.press_force, args.hold, not args.pyramidal)
        for m, a, c, y in jobs
    ]
    t1 = time.perf_counter()
    workers = min(args.workers, 8, len(work))
    print(f"Seating map: {len(work)} cases, slab={args.slab_model}, mu={args.friction}, "
          f"pattern={args.pattern}, force={args.press_force}N, workers={workers}", flush=True)
    if workers <= 1:
        results = [_seating_worker(w) for w in work]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_seating_worker, work))
    dt = time.perf_counter() - t1

    seated_n = sum(1 for r in results if r["seated"])
    pre_n = sum(1 for r in results if r["pre_seated"])
    print(f"\nDone in {dt:.1f}s — Seated: {seated_n}/{len(results)} ({100*seated_n/len(results):.1f}%, {pre_n} pre-seated)")
    print(f"{'mode':12s} {'along':>5s} {'across':>6s} {'yaw':>4s} | {'pre_out':14s} {'pre_max':>7s} | "
          f"{'seated':6s} {'max_h':>6s} {'near':>5s} {'far':>5s} {'abrt':>4s} {'F_est':>5s} {'F_con':>5s}")
    for r in results:
        s, b, a = r["start"], r["before"], r["after"]
        print(f"{r['mode']:12s} {s['along_cm']:+5.1f} {s['across_cm']:+6.1f} {s['yaw_deg']:+4.0f} | "
              f"{b['outcome']:14s} {b['max_edge_cm']:+7.1f} | "
              f"{'YES' if r['seated'] else 'no':6s} {r['max_edge_cm']:+6.1f} {a['near_max_cm']:+5.1f} "
              f"{a['far_max_cm']:+5.1f} {r['press_aborts']:4d} {r['peak_est_force_n']:5.1f} {r['peak_contact_force_n']:5.1f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "command": "seating-map",
            "slab_model": args.slab_model,
            "friction": args.friction,
            "pattern": args.pattern,
            "press_force": args.press_force,
            "hold": args.hold,
            "elliptic": not args.pyramidal,
            "elapsed_s": round(dt, 1),
            "results": results,
        }, indent=2))
        print(f"Saved -> {args.out}")


def cmd_press_ablate(args):
    cases = [
        ("on_rails", 0.0, -2.5, 0.0),
        ("on_rails", 0.0, -1.5, 0.0),
        ("on_rails", 0.0, -0.5, 0.0),
        ("on_rails", 0.0, +0.5, 0.0),
        ("on_rails", 1.0, -0.5, 1.0),
        ("on_rails", 2.0, -1.5, 2.0),
        ("near_edge_up", 0.0, -2.5, 0.0),
        ("near_edge_up", 2.0, -2.5, 2.0),
    ]
    configs = [
        ("default_1pass", 35.0),
        ("default_2pass", 20.0),
        ("default_2pass", 35.0),
        ("default_2pass", 50.0),
        ("ends_wide", 35.0),
        ("inward_12", 35.0),
        ("tuck_then_press", 35.0),
    ]
    plan_cache = {}
    all_out = []
    for pat, force in configs:
        press_specs, tuck_list, use_hand = PRESS_PATTERNS[pat]
        if pat not in plan_cache:
            plan_cache[pat] = preplan_press_specs(args.model_dir, press_specs, use_hand=use_hand)
        cfg_dict, base_layout, planned_list = plan_cache[pat]
        work = [
            (args.model_dir, cfg_dict, base_layout, planned_list, tuck_list, use_hand, args.slab_model, args.friction,
             m, a, c, y, force, args.hold, not args.pyramidal)
            for m, a, c, y in cases
        ]
        t0 = time.perf_counter()
        workers = min(args.workers, 8, len(work))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_seating_worker, work))
        dt = time.perf_counter() - t0
        seated_n = sum(1 for r in res if r["seated"])
        aborts = sum(r["press_aborts"] for r in res)
        med_max = float(np.median([r["max_edge_cm"] for r in res]))
        max_con = max(r["peak_contact_force_n"] for r in res)
        print(f"{pat:16s} F={force:4.0f}N ({dt:4.1f}s) -> seated {seated_n}/{len(res)}, "
              f"median_max_edge={med_max:+5.1f}cm, aborts={aborts}, max_F_con={max_con:5.1f}N", flush=True)
        for r in res:
            s = r["start"]
            print(f"    {r['mode']:12s} ({s['along_cm']:+4.1f},{s['across_cm']:+4.1f},{s['yaw_deg']:+2.0f}) "
                  f"-> {'SEATED' if r['seated'] else r['after']['outcome']:14s} max={r['max_edge_cm']:+5.1f} "
                  f"(near={r['after']['near_max_cm']:+5.1f}, far={r['after']['far_max_cm']:+5.1f}) F_con={r['peak_contact_force_n']:5.1f}", flush=True)
        all_out.append({"pattern": pat, "force": force, "seated": seated_n, "total": len(res), "results": res})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_out, indent=2))
        print(f"Saved -> {args.out}")


def cmd_e2e(args):
    press_specs, tuck_list, use_hand = PRESS_PATTERNS[args.pattern]
    t0 = time.perf_counter()
    cfg_dict, base_layout, planned_list = preplan_press_specs(args.model_dir, press_specs, use_hand=use_hand)
    print(f"Pre-planned IK in {time.perf_counter() - t0:.1f}s (use_hand={use_hand})", flush=True)

    ready_tol = (args.ready_along / 100.0, args.ready_yaw, (args.ready_across[0] / 100.0, args.ready_across[1] / 100.0))
    kinds = ("toward", "diagonal", "along")
    start_bank = {k: sample_capped_starts(k, args.per_kind, seed=args.seed + i * 100) for i, k in enumerate(kinds)}

    all_results = {}
    for ppath in args.policies:
        work = []
        for k in kinds:
            for idx, (a, c, y) in enumerate(start_bank[k]):
                work.append((
                    args.model_dir, cfg_dict, base_layout, planned_list, tuck_list, use_hand,
                    str(ppath), args.slab_model, args.friction, k,
                    args.seed + idx, a, c, y, args.sweeps,
                    args.press_force, args.hold, ready_tol, args.always_press, not args.pyramidal
                ))
        t1 = time.perf_counter()
        workers = min(args.workers, 8, len(work))
        print(f"\n=== E2E: {ppath.name} ({len(work)} starts, slab={args.slab_model}, mu={args.friction}, "
              f"pattern={args.pattern}, F={args.press_force}N, ready=({args.ready_along}cm,{args.ready_yaw}deg,{args.ready_across}cm)) ===", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(_e2e_worker, work))
        dt = time.perf_counter() - t1
        all_results[ppath.name] = res

        tot_al = sum(1 for r in res if r["aligned"])
        tot_st = sum(1 for r in res if r["seated"])
        print(f"Finished in {dt:.1f}s: aligned {tot_al}/{len(res)} ({100*tot_al/len(res):.0f}%), "
              f"seated {tot_st}/{len(res)} ({100*tot_st/len(res):.0f}%)")
        for k in kinds:
            sub = [r for r in res if r["kind"] == k]
            al = sum(1 for r in sub if r["aligned"])
            st = sum(1 for r in sub if r["seated"])
            ab_al = sum(r["align_aborts"] for r in sub)
            ab_pr = sum(r["press_aborts"] for r in sub)
            med_h = float(np.median([r["after"]["max_edge_cm"] for r in sub]))
            outs = Counter(r["after"]["outcome"] for r in sub)
            print(f"  {k:9s}: aligned {al:2d}/{len(sub)}, seated {st:2d}/{len(sub)}, "
                  f"med_max_h={med_h:+5.1f}cm, aborts(al/pr)={ab_al}/{ab_pr}, outcomes={dict(outs)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "command": "e2e",
            "slab_model": args.slab_model,
            "friction": args.friction,
            "pattern": args.pattern,
            "press_force": args.press_force,
            "ready_tol": {"along_cm": args.ready_along, "yaw_deg": args.ready_yaw, "across_cm": args.ready_across},
            "per_kind": args.per_kind,
            "results": all_results,
        }, indent=2))
        print(f"\nSaved -> {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--model-dir", default="../ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq")
        p.add_argument("--slab-model", default="mix", choices=("mix", "biaxial-firm", "biaxial", "coupled-strips"))
        p.add_argument("--friction", type=float, default=1.3)
        p.add_argument("--pattern", default="default_2pass", choices=tuple(PRESS_PATTERNS))
        p.add_argument("--press-force", type=float, default=35.0)
        p.add_argument("--hold", type=float, default=0.5)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--pyramidal", action="store_true", help="Disable elliptic cone / impratio=10")
        p.add_argument("--out", type=Path)

    p_map = sub.add_parser("seating-map")
    add_common(p_map)
    p_map.add_argument("--mode", default="grid", choices=("smoke", "spot", "grid"))
    p_map.add_argument("--full-grid", action="store_true", help="Run full 4x6x4=96 on_rails grid")

    p_abl = sub.add_parser("press-ablate")
    add_common(p_abl)

    p_e2e = sub.add_parser("e2e")
    add_common(p_e2e)
    p_e2e.add_argument("--policies", type=Path, nargs="+", required=True)
    p_e2e.add_argument("--per-kind", type=int, default=6, help="Starts per kind (toward/diagonal/along)")
    p_e2e.add_argument("--sweeps", type=int, default=10)
    p_e2e.add_argument("--seed", type=int, default=200)
    p_e2e.add_argument("--ready-along", type=float, default=1.5, help="Stop-rule |along| tolerance (cm)")
    p_e2e.add_argument("--ready-yaw", type=float, default=2.0, help="Stop-rule |yaw| tolerance (deg)")
    p_e2e.add_argument("--ready-across", type=float, nargs=2, default=[-4.0, 0.5], help="Stop-rule across band (cm)")
    p_e2e.add_argument("--always-press", action="store_true", help="Run finishing press even if stop-rule wasn't hit")

    args = parser.parse_args()
    if args.cmd == "seating-map":
        cmd_seating_map(args)
    elif args.cmd == "press-ablate":
        cmd_press_ablate(args)
    elif args.cmd == "e2e":
        cmd_e2e(args)


if __name__ == "__main__":
    main()
