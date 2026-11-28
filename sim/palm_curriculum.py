"""Batched G1 tasks with palm contact, torque-limited servos and hands-off evaluation."""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from .aligned_press import AlignedPress, aligned_model
from .corner_env import CornerEnv, DT, SUBSTEPS
from .corner_ppo import PPO, train
from .raised_edge import PANEL, model_directory
from .seam_pull import SeamPull, build as build_seam_pull

SEATING = ("seat", "seat-firm")
PRESS_FIXTURES = (*SEATING, "touch")
TASKS = (*PRESS_FIXTURES, "sideways", "pull", "push", "seam-pull")


# Per side: palm on slab, thumb on any external surface, other digits.
# Last column: body/forearm on the slab, or robot on the tray/stand.
@wp.kernel
def log_contacts(
    tick: int,
    cone: int,
    njmax: int,
    nacon: wp.array[int],
    geoms: wp.array[wp.vec2i],
    world: wp.array[int],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dim: wp.array[int],
    address: wp.array2d[int],
    efc: wp.array2d[float],
    kind: wp.array[int],
    out: wp.array3d[float],
):
    i = wp.tid()
    if i >= nacon[0] or address[i, 0] < 0:
        return
    first = kind[geoms[i][0]]
    second = kind[geoms[i][1]]
    a = wp.max(first, second)
    b = wp.min(first, second)
    # Non-robot classes: -3 unrelated world, -2 wood, -1 slab.
    if a < 0 or b >= 0 or b < -2:
        return
    w = world[i]
    f = contact_force_fn(
        cone, frame, friction, dim, address, efc, njmax, nacon, w, i, False
    )
    magnitude = wp.length(wp.vec3(f[0], f[1], f[2]))
    if b == -2:
        wp.atomic_add(out, tick, w, 7, magnitude)
    if a == 6 or b == -1 or a % 3 != 0:
        wp.atomic_add(out, tick, w, a, magnitude)


@wp.kernel
def log_torque(
    tick: int, dofs: wp.array[int], actuator: wp.array2d[float], out: wp.array3d[float]
):
    w, j = wp.tid()
    out[tick, w, j] = wp.abs(actuator[w, dofs[j]])


class Fixture(AlignedPress):
    def __init__(self, model, task):
        self.touch = task == "touch"
        self.firm = task in ("seat-firm", "touch")
        super().__init__(model, 20, True)

    def arm_path(self, aim_shift):
        poses = super().arm_path(aim_shift)
        quat, matrix = np.empty(4), np.empty(9)
        mujoco.mju_euler2Quat(
            quat, np.array([0.90, 0.0, 0.0] if self.firm else [0.65, -0.2, 0.0]), "xyz"
        )
        mujoco.mju_quat2Mat(matrix, quat)
        rotation = matrix.reshape(3, 3) @ np.array(
            [[0.0, -1, 0], [0, 0, -1], [1, 0, 0]]
        )
        low = 0.866 if self.touch else (0.852 if self.firm else 0.801)
        for i, z in enumerate(
            (0.99, 0.875 if self.firm else 0.86, low, low, low, 0.99)
        ):
            self.solve_right_and_mirror(-0.45 if self.firm else -0.55, z, rotation, 5)
            poses[i] = self.ik.qpos[self.qpos_addresses].copy()
        return poses


def fixture_for(directory, task):
    if task == "seam-pull":
        return SeamPull(build_seam_pull(directory), "pull")
    m = aligned_model(directory)
    # Warp CCD cannot compile positive box-pair margins. Extend just the
    # outward face of each near-end base box by the fixture's fibre allowance.
    allowance = float(m.pair_margin.max())
    m.pair_margin[:] = 0
    for section in range(2 if task in ("seat-firm", "touch") else 1):
        for lane, sign in ((0, -1), (2, 1)):
            g = m.geom(f"base_{section}_{lane}").id
            m.geom_size[g, 1] += allowance / 2
            m.geom_pos[g, 1] += sign * allowance / 2
            m.geom_aabb[g, 4] += allowance / 2
            m.geom_rbound[g] = np.linalg.norm(m.geom_size[g])
    m.body_pos[m.body("pelvis").id, 0] += 0.15
    if task not in PRESS_FIXTURES:
        # Isolate horizontal alignment over an OSB staging surface. The opening
        # center remains the target; insertion and rim crossing are later tasks.
        for i in range(m.ngeom):
            if (
                m.geom_bodyid[i] == m.body(PANEL).id
                and m.geom_dataid[i] == m.mesh("tray_timber").id
            ):
                m.geom_rgba[i, 3] = 0
            if m.geom(i).name.startswith(PANEL) and "rail" in m.geom(i).name:
                m.geom_pos[i, 2] -= 0.18
    return Fixture(m, task)


def starts(f, task, count, seed):
    rng = np.random.default_rng(seed)
    states, velocities, amounts = [], [], []
    for i in range(count):
        if task == "seam-pull":
            f.reset()
            j = f.model.joint("slab_free").qposadr[0]
            f.data.qpos[j + 1] += rng.uniform(-0.01, 0.01)
            amount = 1000 * (f.data.body(PANEL).xpos[1] - f.data.qpos[j + 1])
        else:
            amount = rng.uniform(14, 30) if task in PRESS_FIXTURES else rng.uniform(16, 40)
            f.rise = amount / 1000 if task in PRESS_FIXTURES else 0.0
            f.reset()
            if task not in PRESS_FIXTURES:
                dx, dy = {"pull": (1, 0), "push": (-1, 0), "sideways": (0, (-1) ** i)}[task]
                j = f.model.joint("slab_free").qposadr[0]
                f.data.qpos[j : j + 2] += np.array([dx, dy]) * amount / 1000
        mujoco.mj_forward(f.model, f.data)
        # Native staging uses only actuator torques; no independent gravity force.
        mujoco.mj_step(f.model, f.data, nstep=500)
        mujoco.mj_forward(f.model, f.data)
        if task == "seam-pull" and not f.supported_across_seam():
            raise RuntimeError("Invalid seam support")
        if f.data.warning.number.any() or any(f.touching()):
            raise RuntimeError("Invalid start")
        states.append(f.data.qpos.copy())
        velocities.append(f.data.qvel.copy())
        amounts.append(amount)
    return dict(
        qpos=np.array(states),
        qvel=np.array(velocities),
        amount=np.array(amounts),
        seed=seed,
    )


class PalmEnv(CornerEnv):
    def __init__(self, directory, task, worlds, device):
        self.task = task
        f = fixture_for(directory, task)
        super().__init__(directory, worlds, device, fixture=f, move=40)
        if task == "seam-pull":
            # Sample the near long edge from robot-left to robot-right.
            self.landmarks = [self.m.geom(f"pad_surface_{i}_2_1").id for i in (12, 9, 6, 3, 0)]
            self.local_points = self.t(self.m.geom_size[self.landmarks] * [0, 1, 1]).float()
            self.rim_origin = self.t([0.0, self.opening[1].item(), self.rim]).float()
        self.horizon = 60
        self.scale = self.t(
            [0.008, 0.006, 0.009]
            if task in ("seat-firm", "touch")
            else [0.058, 0.055, 0.025]
        )
        self.groups = []
        for i, b in enumerate(self.m.geom_bodyid):
            name = self.m.body(b).name
            if name.startswith(("L_", "R_")):
                role = 0 if "hand_base" in name else (1 if "thumb" in name else 2)
                group = 3 * int(name.startswith("R_")) + role
            elif b >= self.m.body("pelvis").id:
                group = 6
            elif i in f.slab_geoms:
                group = -1
            elif self.m.geom(i).name.startswith(("panel_", "stand", "installed_")):
                group = -2
            else:
                group = -3
            self.groups.append(group)
        self.groups = wp.array(self.groups, dtype=int, device=device)
        dofs = self.m.jnt_dofadr[f.joints[f.arm]].ravel().astype(np.int32)
        self.dofs_wp = wp.array(dofs, dtype=int, device=device)
        self.limits_nm = self.t(
            self.m.jnt_actfrcrange[f.joints[f.arm], 1].ravel()
        ).float()
        # Unitree G1 rev 1.0 with DFQ: shoulder P/R/Y, elbow, wrist R/P/Y.
        published = np.array([25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0])
        bounds = self.m.jnt_actfrcrange[f.joints[f.arm]]
        if (
            not self.m.jnt_actfrclimited[f.joints[f.arm]].all()
            or np.any(bounds[..., 0] < -published)
            or np.any(bounds[..., 1] > published)
        ):
            raise ValueError("Arm model exceeds the published G1 DFQ effort range")
        self.forces = wp.zeros((SUBSTEPS, worlds, 8), dtype=float, device=device)
        self.torques = wp.zeros(
            (SUBSTEPS, worlds, len(dofs)), dtype=float, device=device
        )

    def outcome(self):
        if self.task == "touch":
            # The support and final height do not score this preparatory skill.
            return self.zeros(), torch.ones(
                self.n, dtype=torch.bool, device=self.device
            )
        if self.task in (*SEATING, "seam-pull"):
            return self.geometry()
        # Both ends must be aligned in the horizontal plane, including yaw.
        ends = [self.m.geom("base_0").id, self.m.geom("base_12").id]
        pos = self.d.geom_xpos[:, ends, :2] - self.origin[:2]
        half = 6 * self.m.geom_size[self.m.geom("base_0").id, 0] * 2
        err = (pos - pos.new_tensor([[-half, 0], [half, 0]])).norm(dim=-1).amax(1)
        return 15 * err, err < 0.008

    def reset(self, bank, ids, seed):
        obs = super().reset(bank, ids, seed)
        self.cost, _ = self.outcome()
        self.start_cost = self.cost.clone()
        self.peak = self.zeros(8)
        self.peak_nm = self.zeros(14)
        self.saturation_s = self.zeros(14)
        self.palm_seconds = self.zeros()
        self.light_seconds = self.zeros()
        self.seat_hold = self.hold_ok.clone()
        self.wait = False
        return obs

    def step(self, action):
        d = self.s.wp_data
        tick = self.tick
        k = min(tick, self.move - 1)
        gate = max(0.0, min(1.0, (tick + 1) / 4, (self.move - 1 - tick) / 6))
        filtered = (
            0.65 * self.last + 0.35 * action
            if self.task in ("seat-firm", "touch")
            else action
        )
        self.last = gate * filtered.clamp(-1, 1)
        delta = self.last.reshape(self.n, 2, 3) * self.scale
        dq = (self.maps[k] @ delta[..., None]).squeeze(-1).clamp(-0.38, 0.38)
        cmd = self.path[k].expand(self.n, -1).clone()
        cmd[:, self.arm] = (cmd[:, self.arm] + dq).clamp(
            self.limits[..., 0], self.limits[..., 1]
        )
        if self.wait:
            cmd[:] = self.t(self.fixture.poses[0]).float()
        previous = self.d.ctrl.clone()
        self.forces.zero_()
        for i in range(SUBSTEPS):
            if i % 10 == 0:
                self.d.ctrl[:] = torch.lerp(previous, cmd, (i + 10) / SUBSTEPS)
            self.s.step()
            c = d.contact
            wp.launch(
                log_contacts,
                dim=d.naconmax,
                inputs=[
                    i,
                    int(self.m.opt.cone),
                    d.njmax,
                    d.nacon,
                    c.geom,
                    c.worldid,
                    c.frame,
                    c.friction,
                    c.dim,
                    c.efc_address,
                    d.efc.force,
                    self.groups,
                    self.forces,
                ],
                device=self.device,
            )
            wp.launch(
                log_torque,
                dim=(self.n, 14),
                inputs=[i, self.dofs_wp, d.qfrc_actuator, self.torques],
                device=self.device,
            )
            if tick >= self.horizon - 10 and i % 10 == 9:
                _, fit = self.outcome()
                self.seat_hold &= fit
                if self.task in (*SEATING, "seam-pull"):
                    self.seat_hold &= self.contacts()[2]
        fs = wp.to_torch(self.forces)
        peaks = fs.amax(0)
        self.peak = torch.maximum(self.peak, peaks)
        torque = wp.to_torch(self.torques)
        self.peak_nm = torch.maximum(self.peak_nm, torque.amax(0))
        near_limit = (torque >= 0.95 * self.limits_nm).float().mean(0)
        self.saturation_s += DT * near_limit
        both = (fs[:, :, [0, 3]].amin(2) > 1.0).float().mean(0)
        self.palm_seconds += DT * both
        if tick >= self.horizon - 10:
            self.seat_hold &= peaks.amax(1) < 0.05
        cost, _ = self.outcome()
        # Penalize all digit loading and robot-on-wood contact. The 0.05 N
        # numerical detection threshold is not a mechanical load rating.
        unwanted = peaks[:, [1, 2, 4, 5, 6, 7]].amax(1)
        reward = (
            8 * (self.cost - cost)
            + 0.12 * both
            - 0.08 * torch.log1p(unwanted)
            - 0.12 * near_limit.mean(1)
            - 0.01 * self.last.square().sum(1)
        )
        if self.task == "touch":
            # Light simultaneous contact is a training target, in simulation.
            palm = fs[:, :, [0, 3]]
            light = ((palm.amin(2) > 1.0) & (palm.amax(2) < 5.0)).float().mean(0)
            self.light_seconds += DT * light
            reward = (
                0.6 * light
                - 0.4 * torch.log1p(unwanted)
                - 0.1 * (palm.amax((0, 2)) - 5.0).relu()
                - 0.12 * near_limit.mean(1)
            )
        self.cost = cost
        self.tick += 1
        if self.tick == self.horizon:
            self.hold_ok = (
                self.seat_hold
                & (self.palm_seconds >= 0.1)
                & (self.peak[:, [1, 2, 4, 5, 6, 7]].amax(1) < 0.05)
            )
            if self.task == "touch":
                self.seat_hold &= self.light_seconds >= 0.1
                self.hold_ok &= self.seat_hold & (self.peak[:, [0, 3]].amax(1) < 5.0)
            reward += 6 * self.hold_ok.float() + self.seat_hold.float() - cost
        if (
            not torch.isfinite(self.d.qpos).all()
            or (self.d.nefc > d.njmax).any()
            or self.d.nacon[0] > d.naconmax
        ):
            raise RuntimeError("Invalid simulation or solver capacity")
        if (self.peak_nm > self.limits_nm + 0.01).any():
            raise RuntimeError("Actuator torque exceeded the model limit")
        return self.observe(), reward


@torch.no_grad()
def evaluate(env, bank, net, args):
    rows = []
    for start in range(0, len(bank["qpos"]), env.n):
        ids = np.arange(start, start + env.n) % len(bank["qpos"])
        for mode in ("wait", "script", "policy"):
            obs = env.reset(bank, ids, 92000 + start)
            env.wait = mode == "wait"
            replay = []
            for _ in range(env.horizon):
                if start == 0:
                    replay.append(env.d.qpos[:2].cpu().numpy().copy())
                action = net.actor(obs).tanh() if mode == "policy" else env.zeros(6)
                obs, _ = env.step(action)
            if replay:
                replay.append(env.d.qpos[:2].cpu().numpy().copy())
                np.savez_compressed(
                    args.output / f"{mode}.npz", qpos=replay, dt=DT, task=env.task
                )
            for i, idx in enumerate(ids[: min(env.n, len(bank["qpos"]) - start)]):
                p = env.peak[i].tolist()
                rows.append(
                    dict(
                        task=env.task,
                        case=int(idx),
                        mode=mode,
                        start_mm=bank["amount"][idx],
                        held=bool(env.seat_hold[i]),
                        clean_two_palm=bool(env.hold_ok[i]),
                        cost=float(env.cost[i]),
                        bilateral_s=float(env.palm_seconds[i]),
                        palm_l=p[0],
                        palm_r=p[3],
                        thumb_l=p[1],
                        thumb_r=p[4],
                        finger_l=p[2],
                        finger_r=p[5],
                        other_body=p[6],
                        wood=p[7],
                        arm_peak_nm=json.dumps(env.peak_nm[i].tolist()),
                        arm_near_limit_s=json.dumps(env.saturation_s[i].tolist()),
                    )
                )
        with (args.output / "evaluation.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for mode in ("wait", "script", "policy"):
        group = [r for r in rows if r["mode"] == mode]
        print(
            mode,
            "hold",
            sum(r["held"] for r in group),
            "clean",
            sum(r["clean_two_palm"] for r in group),
            "of",
            len(group),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--model-dir")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--updates", type=int, default=16)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--cases", type=int, default=32)
    p.add_argument(
        "--checkpoint", type=Path, help="Evaluate an existing policy on fresh starts."
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.worlds < 2 or args.worlds % 2 or args.updates < 1 or args.cases < 1:
        p.error(
            "Use an even number of worlds >=2 and positive update and evaluation counts."
        )
    args.output.mkdir(parents=True, exist_ok=False)
    args.stroke = args.task
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    env = PalmEnv(model_directory(args.model_dir), args.task, args.worlds, args.device)
    test = starts(env.fixture, args.task, args.cases, args.seed + 1000)
    np.savez_compressed(args.output / "held-out.npz", **test)
    obs = env.reset(test, np.arange(env.n) % args.cases, args.seed)
    net = PPO(obs[0].numel()).to(env.device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=env.device, weights_only=True)
        if ckpt["stroke"] != args.task or ckpt["features"] != obs[0].numel():
            p.error(
                "Checkpoint task or observation shape does not match the requested task."
            )
        net.load_state_dict(ckpt["model"])
    else:
        bank = starts(env.fixture, args.task, max(16, args.worlds * 2), args.seed)
        train(env, bank, net, args)
    evaluate(env, test, net.eval(), args)


if __name__ == "__main__":
    main()
