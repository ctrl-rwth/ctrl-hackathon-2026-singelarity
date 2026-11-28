"""50 Hz Real-Robot Unitree G1 Joint-Space RL Policy Adapter (`slab_joint`).

Runs pure-NumPy 19D joint-space RL checkpoints trained on Thijmen's MuJoCo 4.0.1 3D Sandwich Slab
(17 upper-body joints + 2x normalized Inspire hand open/close [0=closed, 1=open]) directly through
`deployment/run_policy.py` and `DdsBackend`.

Safety built-in at every 50 Hz tick:
  1. Smooth ramp from current robot pose to `Q_READY` before RL activates (zero startup jump).
  2. Hard per-tick slew-rate limiter (`max_dq_rad_s = 0.75 rad/s` = `0.015 rad / 20 ms` tick).
  3. Joint-limit 0.02 rad safety margin + exact `g1_arms` PD gains (`dq_des = 0`) + gravity FF.
  4. Exact Inspire DDS `hand_q` (12,) Right-first layout (`0.0 = closed`, `1.0 = open`).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from g1.joints import ARM_SDK_JOINTS
from g1.types import Action, Obs

REPO = Path(__file__).resolve().parents[2]

# Exact joint-order conversions between Action.arm_q (L 0..6, R 7..13, W 14..16)
# and g1_arms.JOINTS (W 0..2, L 3..9, R 10..16).
_TO_OURS = np.array([14, 15, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], dtype=np.int32)
_TO_THEIRS = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 1, 2], dtype=np.int32)

# Same canonical Q_READY and ACTION_SCALE used in sim/slab_lab/pull_env.py
Q_READY = np.array([
    0.0, 0.0, 0.2443,
    -0.7706, 0.6715, -0.1890, 0.3073, 0.6781, 0.1649, -0.0102,
    -0.7706, -0.6715, 0.1890, 0.3073, -0.6781, 0.1648, 0.0102,
], dtype=np.float64)

ACTION_SCALE = np.array([
    0.25, 0.08, 0.22,
    0.65, 0.55, 0.55, 0.65, 0.70, 0.65, 0.55,
    0.65, 0.55, 0.55, 0.65, 0.70, 0.65, 0.55,
], dtype=np.float64)


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def slab_features_from_hmap(est) -> dict:
    """Convert Jakob's `g1.slab.SlabEstimate` (1 cm heightmap, 0.0 m = flush with rim) into the exact
    3D sensory dict expected by our 96D joint-space RL policy."""
    from g1.slab import to_policy_3d

    p3d = to_policy_3d(est)
    hmap = np.asarray(est.hmap, dtype=np.float64)  # shape (ny, nx): y near->far, x left->right
    ny, nx = hmap.shape
    ys = np.linspace(0, ny, 4, dtype=int)
    xs = np.linspace(0, nx, 4, dtype=int)
    grid9 = np.zeros(9, dtype=np.float64)
    idx = 0
    for iy in range(3):
        for ix in range(3):
            patch = hmap[ys[iy]:ys[iy + 1], xs[ix]:xs[ix + 1]]
            valid = patch[np.isfinite(patch) & (patch > -0.11)]
            grid9[idx] = float(np.percentile(valid, 90)) if valid.size else -0.05
            idx += 1

    corners = np.asarray(p3d["corner_heights_m"], dtype=np.float64)
    com_z_rel = float(np.mean(grid9)) - 0.029  # approximate half-height COM relative to rim
    return {
        "along": float(p3d["along_m"]),
        "across": float(p3d["across_m"]),
        "yaw": float(p3d["yaw_rad"]),
        "corners_z": corners,
        "hmap_z": grid9,
        "com_z_rel": com_z_rel,
    }


def _default_slab_features(pose_file: Path | None) -> dict:
    """Fallback when running without live SlabEstimate: read JSON pose file or Level-0 perched default."""
    along, across, yaw = 0.0, 0.0, 0.0
    corners = np.full(4, 0.058, dtype=np.float64)
    hmap9 = np.full(9, 0.058, dtype=np.float64)
    if pose_file is not None and pose_file.is_file():
        try:
            d = json.loads(pose_file.read_text())
            along = float(d.get("along_cm", 0.0)) / 100.0
            across = float(d.get("across_cm", 0.0)) / 100.0
            yaw = float(np.radians(d.get("yaw_deg", 0.0)))
            if d.get("corner_heights_m") is not None:
                corners = np.asarray(d["corner_heights_m"], dtype=np.float64).reshape(4)
                hmap9[:] = float(np.mean(corners))
        except Exception:
            pass
    return {
        "along": along,
        "across": across,
        "yaw": yaw,
        "corners_z": corners,
        "hmap_z": hmap9,
        "com_z_rel": float(np.mean(hmap9)) - 0.029,
    }


class SlabJointPolicy:
    """50 Hz closed-loop 17-joint + 2x Inspire 0..1 RL policy for Unitree G1."""

    name = "slab_joint"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        max_dq_rad_s: float = 0.75,
        standoff: float = 0.20,
        rim_height: float = 0.798,
        pose_file: str | Path | None = None,
    ):
        self.checkpoint_path = Path(checkpoint) if checkpoint else (REPO / "runs/half_fleet/half_press_s2_best.npz")
        self.max_dq_rad_s = float(max_dq_rad_s)
        self.standoff = float(standoff)
        self.rim_height = float(rim_height)
        self.pose_file = Path(pose_file) if pose_file else (REPO / "deployment/logs/slab_pose.json")
        self.latest_estimate = None  # Can be updated live by caller with Jakob's `SlabEstimate`

    def _load_npz(self, path: Path):
        d = np.load(path, allow_pickle=False)
        self.w0, self.b0 = d["w0"], d["b0"]
        self.w1, self.b1 = d["w1"], d["b1"]
        self.w2, self.b2 = d["w2"], d["b2"]
        self.obs_mean = d["obs_mean"]
        self.obs_std = np.sqrt(d["obs_var"] + 1e-8)
        self.meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}

    def _infer(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        x = np.tanh(x @ self.w0.T + self.b0)
        x = np.tanh(x @ self.w1.T + self.b1)
        return np.clip(x @ self.w2.T + self.b2, -1.0, 1.0)

    def reset(self, obs: Obs):
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        import g1_arms as g

        self.g = g
        self._load_npz(self.checkpoint_path)
        directory = g.model_directory()
        self.body = g.Body(directory, face="palm", along=0.06)
        joints = [self.body.model.joint(f"{name}_joint") for name in g.JOINTS]
        self.q_low = np.array([j.range[0] for j in joints], dtype=np.float64) + 0.02
        self.q_high = np.array([j.range[1] for j in joints], dtype=np.float64) - 0.02
        self.kp_theirs = g.KP[_TO_THEIRS].astype(np.float32)
        self.kd_theirs = g.KD[_TO_THEIRS].astype(np.float32)
        self.dt = 0.02
        self.tray1_center = np.array([self.standoff + 0.6175 / 2.0, 0.0], dtype=np.float64)

        # Start smoothly from current robot arm pose -> ramp to Q_READY first!
        q_cur_ours = np.asarray(obs.arm_q, dtype=np.float64)[_TO_OURS]
        self.q_des = q_cur_ours.copy()
        self.hand_open = np.array([0.85, 0.85], dtype=np.float64)
        self.prev_action = np.zeros(19, dtype=np.float64)
        self.prev_pose = np.zeros(3, dtype=np.float64)
        self.ready_reached = False
        self.step_idx = 0

    def _build_obs(self, obs: Obs, q_ours: np.ndarray, dq_ours: np.ndarray) -> np.ndarray:
        slab = (
            slab_features_from_hmap(self.latest_estimate)
            if self.latest_estimate is not None
            else _default_slab_features(self.pose_file)
        )
        pose = np.array([slab["along"], slab["across"], slab["yaw"]], dtype=np.float64)
        vel = (pose - self.prev_pose) / self.dt
        vel[2] = _wrap_angle(pose[2] - self.prev_pose[2]) / self.dt
        self.prev_pose = pose

        l_pos_w, _, l_palm, _, _ = self.body.contact("left", q_ours)
        r_pos_w, _, r_palm, _, _ = self.body.contact("right", q_ours)
        ref = np.array([self.tray1_center[0], self.tray1_center[1], self.rim_height], dtype=np.float64)
        l_pos = l_pos_w - ref
        r_pos = r_pos_w - ref

        # Approximate contact force signal from wrist/arm torque residual (clipped safely)
        tau_ours = np.asarray(obs.tau[ARM_SDK_JOINTS], dtype=np.float64)[_TO_OURS]
        tau_g = self.body.gravity(q_ours)
        tau_ext = tau_ours - tau_g
        lf_mag = float(np.linalg.norm(tau_ext[3:10])) * 2.0
        rf_mag = float(np.linalg.norm(tau_ext[10:17])) * 2.0
        lf_vec = np.clip(np.array([0.0, 0.0, -lf_mag, lf_mag]) / 30.0, -2.0, 2.0)
        rf_vec = np.clip(np.array([0.0, 0.0, -rf_mag, rf_mag]) / 30.0, -2.0, 2.0)

        return np.concatenate([
            np.array([slab["along"], slab["across"], np.sin(2.0 * slab["yaw"]), np.cos(2.0 * slab["yaw"])]),
            slab["corners_z"] * 5.0,
            slab["hmap_z"] * 5.0,
            np.array([slab["com_z_rel"] * 5.0, vel[0], vel[1], vel[2] * 0.5]),
            q_ours - Q_READY,
            np.clip(dq_ours * 0.25, -3.0, 3.0),
            l_pos, r_pos,
            l_palm, r_palm,
            self.hand_open,
            lf_vec, rf_vec,
            self.prev_action,
        ]).astype(np.float32)

    def act(self, obs: Obs) -> Action:
        q_ours = np.asarray(obs.arm_q, dtype=np.float64)[_TO_OURS]
        dq_ours = np.asarray(obs.dq[ARM_SDK_JOINTS], dtype=np.float64)[_TO_OURS]
        max_step = self.max_dq_rad_s * self.dt  # Hard per-tick safety clamp (0.015 rad at 0.75 rad/s)

        if not self.ready_reached:
            diff = Q_READY - self.q_des
            if float(np.max(np.abs(diff))) < 0.03:
                self.ready_reached = True
            self.q_des = np.clip(self.q_des + np.clip(diff, -max_step, max_step), self.q_low, self.q_high)
            phase = "approach_ready"
        else:
            vec = self._build_obs(obs, q_ours, dq_ours)
            action = self._infer(vec)
            q_raw = np.clip(Q_READY + action[:17] * ACTION_SCALE, self.q_low, self.q_high)
            q_ema = 0.75 * self.q_des + 0.25 * q_raw
            self.q_des = np.clip(
                self.q_des + np.clip(q_ema - self.q_des, -max_step, max_step),
                self.q_low, self.q_high,
            )
            hand_raw = 0.5 * (action[17:19] + 1.0)
            self.hand_open = 0.75 * self.hand_open + 0.25 * hand_raw
            self.prev_action = action.astype(np.float64)
            phase = "rl_active"

        # Expand 2x normalized open/close -> exact Inspire DDS (12,) Right-first layout (0=closed, 1=open)
        hand_q = np.empty(12, dtype=np.float32)
        hand_q[0:6] = float(np.clip(self.hand_open[1], 0.0, 1.0))   # Right hand
        hand_q[6:12] = float(np.clip(self.hand_open[0], 0.0, 1.0))  # Left hand
        tau_ff_theirs = self.body.gravity(self.q_des)[_TO_THEIRS].astype(np.float32)
        self.step_idx += 1

        return Action(
            arm_q=self.q_des[_TO_THEIRS].astype(np.float32),
            arm_kp=self.kp_theirs,
            arm_kd=self.kd_theirs,
            arm_tau_ff=tau_ff_theirs,
            hand_q=hand_q,
            weight=1.0,
            info={"policy": self.name, "phase": phase, "step": self.step_idx},
        )
