"""slab_env.py batched on the GPU: thousands of copies of the slab scene in MuJoCo Warp (mjlab), PPO from RSL-RL.

The scene, the sweeps, the randomisation, the observation and the reward are slab_env.py's: this
file imports them (and slab_policy.py's reach and action mapping) rather than restating them, and
only re-implements in torch what has to run over many worlds at once.

    python slab_mjlab.py check                       same starts and sweeps here and in slab_env.py
    python slab_mjlab.py speed --envs 4096           sweeps per second
    python slab_mjlab.py train --envs 4096 --iterations 400
    python slab_mjlab.py evaluate --checkpoint runs/slab_mjlab/<run>/model_300.pt
    python slab_mjlab.py export --checkpoint runs/slab_mjlab/<run>/model_300.pt     -> model_300.npz
    python slab_mjlab.py cpu-evaluate --policy runs/slab_mjlab/<run>/model_300.npz  (CPU slab_env.py)

The exported .npz runs with numpy alone (NumpyPolicy, with the predict() of a Stable-Baselines3
model), so the deployment side needs neither torch nor mjlab.

Needs mjlab (MuJoCo 4.0.1, MuJoCo Warp, RSL-RL) and, like slab_env.py, Derck's sim/ package on the
path. Measured on one Snellius H100 (2026-11-28): about 1.05 million physics steps per second from
4096 worlds on, so about 500 sweeps per second. The CPU version did about 225 per second on a full
192-core node.

Where this differs from slab_env.py:
  - All worlds step until the longest sweep in the batch is over, but a world whose sweep and 0.5 s
    rest are over is held at that state, so it ends where slab_env.py would stop simulating.
  - Starts come from a pool settled at startup, sampled as SlabEnv.reset samples them and kept only
    if the slab ended up "on top". Each start keeps the physics it settled under.
  - The critic sees the true slab pose; the actor sees it with camera noise (slab_env.NOISE).
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

import slab_env as se
import slab_policy as sp

OUTCOMES = ("on top", "seated", "near edge up", "in, one end up", "far edge up", "off")
CASES = ("diagonal", "toward", "away", "along")
PARK_XY = (0.0, -1.2)


# ---- slab_policy.py's geometry, over a batch (float64 so it matches the numpy version exactly)
def wrap(yaw):
    return torch.remainder(yaw + math.pi / 2, math.pi) - math.pi / 2


def front_span(x):
    side = x.abs()
    ok = (side >= sp.FRONT_NEAR - 1e-9) & (side <= sp.FRONT_FAR + 1e-9)
    farthest = torch.where(side <= 0.22, torch.full_like(side, 0.30), 0.30 - 0.20 * (side - 0.22) / (sp.FRONT_FAR - 0.22))
    nearest = torch.where(side < 0.15, torch.full_like(side, 0.15), torch.full_like(side, -sp.FRONT_STRIP))
    return torch.where(ok, nearest, torch.ones_like(side)), torch.where(ok, farthest, torch.zeros_like(side))


def reachable(stance, x, y):
    if stance == "front":
        nearest, farthest = front_span(x)
        depth = y + sp.HALF_BLOCK
        return (nearest - 1e-9 <= depth) & (depth <= farthest + 1e-9)
    inside = torch.minimum(torch.minimum(x + sp.HALF_LENGTH, sp.HALF_LENGTH - x),
                           torch.minimum(y + sp.HALF_BLOCK, sp.HALF_BLOCK - y))
    return (inside >= -0.20) & (inside <= 0.40)


def sweep_from_action(action, offset, yaw, stance="front"):
    """slab_policy.sweep_from_action for (n, 4) actions: returns x, y, height, heading, length, on_top."""
    a = action.clamp(-1, 1)
    move = a[:, 2:] * sp.SWEEP / a[:, 2:].norm(dim=1, keepdim=True).clamp(min=1.0)
    c, s = torch.cos(yaw), torch.sin(yaw)
    rotate = lambda v: torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], 1)
    unrotate = lambda v: torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)
    target = torch.as_tensor(sp.TARGET, dtype=a.dtype, device=a.device)
    slab = torch.as_tensor(sp.SLAB, dtype=a.dtype, device=a.device)
    if stance == "front":
        x = torch.where(a[:, 0] >= 0, 1.0, -1.0) * (sp.FRONT_NEAR + a[:, 0].abs() * (sp.FRONT_FAR - sp.FRONT_NEAR))
        nearest, farthest = front_span(x)
        start = torch.stack([x, nearest + (a[:, 1] + 1) / 2 * (farthest - nearest) - sp.HALF_BLOCK], 1)
        steps = torch.linspace(0.04, 1, 25, dtype=a.dtype, device=a.device)
        points = start[:, None, :] + steps[None, :, None] * move[:, None, :]
        inside = reachable(stance, points[..., 0], points[..., 1]).to(a.dtype).cumprod(1)   # until it first leaves
        move = move * (inside * steps).max(1).values[:, None]
    else:
        start = target + offset + rotate(a[:, :2] * (slab + sp.MARGIN))
        move = rotate(move)
    on_top = (unrotate(start - target - offset).abs() <= slab).all(1)
    height = torch.where(on_top, sp.DEPTH - sp.TOP_DEPTH, sp.SIDE_HEIGHT)
    return start[:, 0], start[:, 1], height, torch.atan2(move[:, 1], move[:, 0]), move.norm(dim=1), on_top


class ArmReach:
    """How far the arms can carry a sweep, from the table tools/sweep_reach.py plans with press.plan_sweep.

    covered(action, heading, on_top) interpolates the table linearly in the start point
    (action[0], action[1]) and the heading. A sweep whose nearest table cell could not be started
    at all gets -1: on the robot the planner refuses it and nothing happens.
    """

    def __init__(self, path, device):
        table = np.load(path)
        if str(table["stance"]) != "front":
            raise SystemExit(f"{path}: only a front-stance table can be used, this one is for {table['stance']}")
        f64 = lambda a: torch.as_tensor(np.asarray(a, float), dtype=torch.float64, device=device)
        self.a0, self.a1, self.headings = f64(table["a0"]), f64(table["a1"]), f64(table["headings"])
        self.covered_table = f64(table["covered"])                    # (a0, a1, heading, on_top)
        self.path = str(path)

    @staticmethod
    def _bracket(grid, value):
        """Lower index and weight of the upper neighbour for a value inside a sorted grid."""
        upper = torch.searchsorted(grid, value.contiguous()).clamp(1, len(grid) - 1)
        lower = upper - 1
        weight = ((value - grid[lower]) / (grid[upper] - grid[lower])).clamp(0, 1)
        return lower, weight

    def covered(self, action, heading, on_top):
        a = action.clamp(-1, 1).to(torch.float64)
        i0, w0 = self._bracket(self.a0, a[:, 0])
        i1, w1 = self._bracket(self.a1, a[:, 1])
        count = len(self.headings)
        step = 2 * np.pi / count
        position = torch.remainder((heading.to(torch.float64) - self.headings[0]) / step, count)   # a full turn, not wrap()
        ih = position.floor().long() % count
        wh = position - position.floor()
        top = on_top.long()
        table = self.covered_table
        total = torch.zeros_like(w0)
        for d0, f0 in ((0, 1 - w0), (1, w0)):
            for d1, f1 in ((0, 1 - w1), (1, w1)):
                for dh, fh in ((0, 1 - wh), (1, wh)):
                    total = total + f0 * f1 * fh * table[i0 + d0, i1 + d1, (ih + dh) % count, top].clamp(min=0)
        nearest = table[i0 + (w0 > 0.5).long(), i1 + (w1 > 0.5).long(), (ih + (wh > 0.5).long()) % count, top]
        return torch.where(nearest < 0, -1.0, total)


class SlabBatch:
    """slab_env.SlabEnv over `num_envs` worlds, behind RSL-RL's VecEnv interface."""

    def __init__(self, num_envs=4096, device="cuda:0", stance="front", horizon=10, noise=True, rim_height=0.798,
                 seed=0, pool_size=None, nconmax=256, njmax=1800, solver=None, arm_reach=None, arm_reach_both=None,
                 push_only=False, no_away=False, filled_tray=False, with_history=False, bimanual=False,
                 ready_reward=False, pull_back=False, g1_safe=False):
        import inspect
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

        self.cpu = cpu = se.SlabEnv(stance, rim_height, horizon, noise,
                                    filled_tray=filled_tray, with_history=with_history, bimanual=bimanual)
        model = cpu.model
        self.bimanual, self.ready_reward, self.pull_back, self.g1_safe = bimanual, ready_reward, pull_back, g1_safe
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, (5 if bimanual else 4), horizon
        self.device, self.stance, self.horizon, self.noise = torch.device(device), stance, horizon, noise
        self.push_only, self.no_away = push_only, no_away
        self.filled_tray, self.with_history = filled_tray, with_history
        # arm_reach: a table from tools/sweep_reach.py; each sweep is then cut where the arms stop
        self.arm_reach = ArmReach(arm_reach, self.device) if arm_reach else None
        self.arm_reach_both = ArmReach(arm_reach_both, self.device) if arm_reach_both else None
        self.cfg = {"task": "slab", "stance": stance, "horizon": horizon, "noise": noise, "rim_height": rim_height,
                    "arm_reach": self.arm_reach.path if self.arm_reach else None,
                    "arm_reach_both": self.arm_reach_both.path if self.arm_reach_both else None,
                    "push_only": push_only, "no_away": no_away, "ready_reward": ready_reward,
                    "filled_tray": filled_tray, "with_history": with_history, "bimanual": bimanual}
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        # solver: MujocoCfg overrides, e.g. {"iterations": 20, "tolerance": 1e-5}. MuJoCo's defaults
        # (100 iterations, tolerance 1e-8) are what slab_env.py uses; float32 never reaches 1e-8.
        if filled_tray:
            nconmax, njmax = max(nconmax, 512), max(njmax, 2200)
        sim_kwargs = dict(nconmax=nconmax, njmax=njmax,
                          mujoco=MujocoCfg(timestep=model.opt.timestep, integrator="implicitfast", **(solver or {})))
        if "graph_conditional" in inspect.signature(SimulationCfg).parameters:
            sim_kwargs["graph_conditional"] = True
        self.sim = Simulation(num_envs, SimulationCfg(**sim_kwargs), model=model, device=device)
        self.sim.expand_model_fields(("geom_friction", "body_mass", "body_inertia", "jnt_stiffness"))
        ids = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=self.device)
        self.slab, self.ends = cpu.slab, cpu.ends
        self.slab_q = cpu.slab_q
        self.hand_q, self.hand_v, self.hand_u = ids(cpu.hand_q), ids(cpu.hand_v), ids(cpu.hand_u)
        self.tray_geoms, self.hand_geom = ids(cpu.tray_geoms), cpu.hand_geom
        if bimanual:
            self.hand2_q, self.hand2_v, self.hand2_u = ids(cpu.hand2_q), ids(cpu.hand2_v), ids(cpu.hand2_u)
            self.hand2_geom = cpu.hand2_geom
        else:
            self.hand2_q = self.hand2_v = self.hand2_u = self.hand2_geom = None
        self.installed_geoms = ids(cpu.installed_geoms) if len(cpu.installed_geoms) else None
        self.slab_bodies, self.pad_joints, self.hinge_joints = ids(cpu.slab_bodies), ids(cpu.pad_joints), ids(cpu.hinge_joints)
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        self.nominal = {key: f32(value) for key, value in cpu.nominal.items()}
        self.top = cpu.park + se.HAND[2]
        self.seated_z, self.on_rails, self.rim = cpu.seated_z, cpu.on_rails, rim_height
        self.chunk = 10 * model.opt.timestep                        # slab_env.py sets the hand's target every 10 steps
        self.target, self.aim = f32(sp.TARGET), f32(sp.AIM)
        self.reward_of = f32([0.0] + [se.REWARD.get(name, 0.0) for name in OUTCOMES[1:]])
        self.success_of = torch.tensor([name in se.SUCCESS for name in OUTCOMES], device=self.device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._last_action = torch.zeros((num_envs, 4), dtype=torch.float32, device=self.device)
        self._prev_true_offset = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self._prev_true_yaw = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self._prev_noisy_offset = torch.zeros((num_envs, 2), dtype=torch.float32, device=self.device)
        self._prev_noisy_yaw = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self._has_prev = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self._fill_pool(pool_size or max(4096, 2 * num_envs))
        self._reset(torch.arange(num_envs, device=self.device))

    # ---- state
    def _pose(self):
        """(offset (n, 2), yaw (n,)) of the slab relative to the cavity, as SlabEnv.pose."""
        xpos, xmat = self.sim.data.xpos, self.sim.data.xmat
        rotation = xmat[:, self.slab].reshape(-1, 3, 3)
        return xpos[:, self.slab, :2] - self.target, wrap(torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0]))

    def _outcome(self):
        """SlabEnv.outcome as an index into OUTCOMES."""
        xpos, xmat = self.sim.data.xpos, self.sim.data.xmat
        rows = []
        for body in (self.ends[0], self.slab, self.ends[1]):
            rotation, centre = xmat[:, body].reshape(-1, 3, 3), xpos[:, body]
            sign = torch.sign(rotation[:, 1, 1])
            across = rotation[:, :, 1] * torch.where(sign == 0, torch.ones_like(sign), sign)[:, None]
            rows.append(torch.stack([centre[:, 2] - sp.SLAB[1] * across[:, 2], centre[:, 2] + sp.SLAB[1] * across[:, 2]], 1))
        edges = torch.stack(rows, 1) - self.seated_z                 # (n, 3 places, near/far)
        near, far = edges[..., 0], edges[..., 1]
        offset, _ = self._pose()
        whole = edges.flatten(1).amax(1)
        place_max = edges.amax(2)                                    # (n, 3)
        code = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        rules = [  # checked in reverse, so the first rule in slab_env.py wins
            (edges[:, 1].mean(1) < -0.15) | (offset[:, 0].abs() > 0.9) | (offset[:, 1].abs() > 0.7),
            whole < 0.02,
            (place_max[:, 1] < 0.02) & ((place_max[:, 0] < 0.02) | (place_max[:, 2] < 0.02)),
            (far.amax(1) < 0.03) & (near.amin(1) > 0.05),
            (near.amax(1) < 0.03) & (far.amin(1) > 0.05),
        ]
        for index, rule in reversed(list(zip((5, 1, 3, 2, 4), rules))):
            code = torch.where(rule, index, code)
        return code

    def _error(self, offset, yaw):
        return (offset - self.aim).norm(dim=1) / 0.10 + yaw.abs() / 0.35

    def _observations(self):
        offset, yaw = self._pose()
        left = (1 - self.episode_length_buf.float() / self.horizon)[:, None]
        true = torch.cat([offset / sp.POSE_SCALE, torch.sin(2 * yaw)[:, None], torch.cos(2 * yaw)[:, None], left], 1)
        if self.noise:
            noisy_offset = offset + torch.randn(offset.shape, generator=self.gen, device=self.device) * se.NOISE[0]
            noisy_yaw = yaw + torch.randn(yaw.shape, generator=self.gen, device=self.device) * se.NOISE[1]
        else:
            noisy_offset, noisy_yaw = offset, yaw
        noisy = torch.cat([noisy_offset / sp.POSE_SCALE, torch.sin(2 * noisy_yaw)[:, None],
                           torch.cos(2 * noisy_yaw)[:, None], left], 1)
        if self.with_history:
            has = self._has_prev.float()[:, None]
            d_true_off = has * (offset - self._prev_true_offset) / sp.POSE_SCALE
            d_true_yaw = has * (wrap(yaw - self._prev_true_yaw) / 0.5)[:, None]
            d_noisy_off = has * (noisy_offset - self._prev_noisy_offset) / sp.POSE_SCALE
            d_noisy_yaw = has * (wrap(noisy_yaw - self._prev_noisy_yaw) / 0.5)[:, None]
            true = torch.cat([true, self._last_action, d_true_off, d_true_yaw], 1)
            noisy = torch.cat([noisy, self._last_action, d_noisy_off, d_noisy_yaw], 1)
            self._prev_true_offset = offset.clone()
            self._prev_true_yaw = yaw.clone()
            self._prev_noisy_offset = noisy_offset.clone()
            self._prev_noisy_yaw = noisy_yaw.clone()
            self._has_prev[:] = True
        return TensorDict({"actor": noisy, "critic": true}, batch_size=[self.num_envs])

    # ---- physics per world
    def _draw(self, count):
        return {key: torch.as_tensor(self.rng.uniform(*span, count), dtype=torch.float32, device=self.device)
                for key, span in se.RANGES.items()}

    def _apply(self, worlds, drawn):
        m, w = self.sim.model, worlds[:, None]
        m.geom_friction[w, self.tray_geoms[None, :], 0] = drawn["timber_friction"][:, None]
        if self.installed_geoms is not None:
            m.geom_friction[w, self.installed_geoms[None, :], 0] = drawn["batt_friction"][:, None]
        m.geom_friction[worlds, self.hand_geom, 0] = drawn["hand_friction"]
        if self.bimanual:
            m.geom_friction[worlds, self.hand2_geom, 0] = drawn["hand_friction"]
        m.body_mass[w, self.slab_bodies[None, :]] = self.nominal["mass"][None] * drawn["mass"][:, None]
        m.body_inertia[w, self.slab_bodies[None, :]] = self.nominal["inertia"][None] * drawn["mass"][:, None, None]
        m.jnt_stiffness[w, self.pad_joints[None, :]] = self.nominal["pad"][None] * drawn["pad_stiffness"][:, None]
        m.jnt_stiffness[w, self.hinge_joints[None, :]] = self.nominal["hinge"][None] * drawn["bending"][:, None]

    def _hand_to(self, mask, xyz, mask2=None, xyz2=None):
        """Put the hand(s) at xyz (and target there, at rest) in the worlds where mask is set."""
        data = self.sim.data
        for field, columns in ((data.qpos, self.hand_q), (data.ctrl, self.hand_u)):
            field[:, columns] = torch.where(mask[:, None], xyz.to(torch.float32), field[:, columns])
        data.qvel[:, self.hand_v] = torch.where(mask[:, None], 0.0, data.qvel[:, self.hand_v])
        if self.bimanual:
            m2 = mask if mask2 is None else mask2
            p2 = self._park2() if xyz2 is None else xyz2
            for field, columns in ((data.qpos, self.hand2_q), (data.ctrl, self.hand2_u)):
                field[:, columns] = torch.where(m2[:, None], p2.to(torch.float32), field[:, columns])
            data.qvel[:, self.hand2_v] = torch.where(m2[:, None], 0.0, data.qvel[:, self.hand2_v])

    # ---- starts
    def _sample_starts(self, count):
        """Slab poses drawn as SlabEnv.reset draws them: (count, 7) free-joint qpos."""
        wide = 1.6 if self.stance != "front" else 1.0
        if self.filled_tray:
            cases = ("seam",)
        elif self.pull_back:
            cases = ("diagonal", "toward", "along", "pull")
        else:
            cases = ("diagonal", "toward", "along") if self.no_away else CASES
        out = np.zeros((count, 7))
        for i in range(count):
            kind = self.rng.choice(cases)
            sign = self.rng.choice([-1, 1], size=2)
            offset = np.array([self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.06, 0.04)])
            yaw = sign[0] * np.radians(self.rng.uniform(0, 6))
            if kind == "seam":
                offset[1] = self.rng.uniform(0.18, 0.34)
            elif kind == "pull":
                offset[0] = sign[1] * self.rng.uniform(0.02, 0.18)
                offset[1] = self.rng.uniform(0.005, 0.055)
            elif kind == "diagonal":
                yaw = sign[0] * np.radians(self.rng.uniform(10, 30 * wide))
            elif kind == "toward":
                offset[1] = -self.rng.uniform(0.06, 0.22)
            elif kind == "away":
                offset[1] = self.rng.uniform(0.05, 0.15 * wide)
            else:
                offset[0] = sign[1] * self.rng.uniform(0.06, 0.20 * wide)
            out[i] = (*(sp.TARGET + offset), self.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        return out

    def _fill_pool(self, size):
        """Settle random starts in all worlds at once (500 steps, as SlabEnv.reset) and keep the
        ones that stay on top, with the physics each settled under."""
        data, every = self.sim.data, torch.arange(self.num_envs, device=self.device)
        qpos, qvel, drawn, rounds = [], [], [], 0
        while sum(len(q) for q in qpos) < size:
            rounds += 1
            physics = self._draw(self.num_envs)
            self._apply(every, physics)
            self.sim.reset()
            data.qpos[:, self.slab_q:self.slab_q + 7] = torch.as_tensor(self._sample_starts(self.num_envs),
                                                                       dtype=torch.float32, device=self.device)
            self._hand_to(torch.ones(self.num_envs, dtype=torch.bool, device=self.device), self._park())
            for _ in range(500):
                self.sim.step()
            finite = torch.isfinite(data.qpos).all(1) & torch.isfinite(data.qvel).all(1)
            keep = (self._outcome() == 0) & finite                   # NaN fails every rule, so check it apart
            qpos.append(data.qpos[keep].clone())
            qvel.append(data.qvel[keep].clone())
            drawn.append({key: value[keep] for key, value in physics.items()})
        self.pool_qpos, self.pool_qvel = torch.cat(qpos), torch.cat(qvel)
        self.pool_physics = {key: torch.cat([d[key] for d in drawn]) for key in drawn[0]}
        print(f"start pool: {len(self.pool_qpos)} settled starts in {rounds} round(s) "
              f"({len(self.pool_qpos) / (rounds * self.num_envs):.0%} stayed on top)", flush=True)

    def _park(self, count=None):
        count = count or self.num_envs
        return torch.tensor([*PARK_XY, self.top], dtype=torch.float64, device=self.device).expand(count, 3)

    def _park2(self, count=None):
        count = count or self.num_envs
        return torch.tensor([PARK_XY[0] + 0.2, PARK_XY[1], self.top], dtype=torch.float64, device=self.device).expand(count, 3)

    def _reset(self, worlds):
        if len(worlds) == 0:
            return
        pick = torch.randint(len(self.pool_qpos), (len(worlds),), generator=self.gen, device=self.device)
        self.sim.reset(worlds)                                       # clears everything, also a blown-up world's
        data = self.sim.data
        data.qpos[worlds] = self.pool_qpos[pick]
        data.qvel[worlds] = self.pool_qvel[pick]
        self._apply(worlds, {key: value[pick] for key, value in self.pool_physics.items()})
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[worlds] = True
        self._hand_to(mask, self._park())
        self.episode_length_buf[worlds] = 0
        self._last_action[worlds] = 0.0
        self._has_prev[worlds] = False
        self.sim.forward()

    # ---- one sweep in every world
    def _sweep(self, valid, x, y, height, heading, length, two_hands=None):
        """SlabEnv.sweep in all worlds at once. Worlds with valid False keep the hand(s) parked."""
        dx, dy = length * torch.cos(heading), length * torch.sin(heading)
        ex, ey = x + dx, y + dy
        top, low = torch.full_like(x, self.top), height + se.HAND[2]
        n1, n3 = int(0.5 / self.chunk), int(0.4 / self.chunk)       # int(), as slab_env.py, so the ticks agree
        n2 = ((torch.clamp(length / se.SPEED, min=0.05) + 0.2) / self.chunk).floor().long()
        end1, end2 = n1, n1 + n2
        end3 = end2 + n3
        finish = torch.where(valid, end3 + 25, 0)                    # then 250 steps of rest
        total = int(finish.max())
        if total == 0:
            return
        use2 = (valid & two_hands) if (self.bimanual and two_hands is not None) else None
        x2, ex2 = -x, -x + dx
        self._hand_to(valid, torch.stack([x, y, top], 1),
                      mask2=use2, xyz2=torch.stack([x2, y, top], 1) if use2 is not None else None)
        phases = (  # (in phase, tick, ticks, start, goal, start2, goal2)
            lambda k: (valid & (k < end1), k, torch.full_like(n2, n1),
                       torch.stack([x, y, top], 1), torch.stack([x, y, low], 1),
                       torch.stack([x2, y, top], 1), torch.stack([x2, y, low], 1)),
            lambda k: (valid & (k >= end1) & (k < end2), k - end1, n2,
                       torch.stack([x, y, low], 1), torch.stack([ex, ey, low], 1),
                       torch.stack([x2, y, low], 1), torch.stack([ex2, ey, low], 1)),
            lambda k: (valid & (k >= end2) & (k < end3), k - end2, torch.full_like(n2, n3),
                       torch.stack([ex, ey, low], 1), torch.stack([ex, ey, top], 1),
                       torch.stack([ex2, ey, low], 1), torch.stack([ex2, ey, top], 1)),
        )
        data = self.sim.data
        ctrl = data.ctrl
        frozen_q, frozen_v = data.qpos.clone(), data.qvel.clone()
        for k in range(total):
            done = finish <= k                                        # sweep and rest over: hold that state,
            if bool(done.any()):                                      # as slab_env.py stops simulating there
                frozen_q = torch.where((finish == k)[:, None], data.qpos, frozen_q)
                frozen_v = torch.where((finish == k)[:, None], data.qvel, frozen_v)
            target = ctrl[:, self.hand_u].to(torch.float64)
            target2 = ctrl[:, self.hand2_u].to(torch.float64) if use2 is not None else None
            for phase in phases:
                inside, tick, ticks, start, goal, start2, goal2 = phase(torch.full_like(n2, k))
                blend = torch.clamp((tick + 1).to(torch.float64) / torch.clamp(ticks - 10, min=1), max=1.0)
                target = torch.where(inside[:, None], start + (goal - start) * blend[:, None], target)
                if use2 is not None:
                    inside2 = inside & use2
                    target2 = torch.where(inside2[:, None], start2 + (goal2 - start2) * blend[:, None], target2)
            ctrl[:, self.hand_u] = target.to(torch.float32)
            if use2 is not None:
                ctrl[:, self.hand2_u] = target2.to(torch.float32)
            self._hand_to(valid & (end3 == k), self._park(),
                          mask2=(use2 & (end3 == k)) if use2 is not None else None)
            for _ in range(10):
                self.sim.step()
            if bool(done.any()):
                data.qpos[:] = torch.where(done[:, None], frozen_q, data.qpos)
                data.qvel[:] = torch.where(done[:, None], frozen_v, data.qvel)
        stopped = finish < total                                       # worlds that were held: recompute poses
        if bool(stopped.any()):
            data.qpos[:] = torch.where(stopped[:, None], frozen_q, data.qpos)
            data.qvel[:] = torch.where(stopped[:, None], frozen_v, data.qvel)
            self.sim.forward()

    # ---- RSL-RL VecEnv interface
    def get_observations(self):
        return self._observations()

    def step(self, actions):
        act4 = actions[:, :4]
        self._last_action = act4.clamp(-1, 1).to(torch.float32)
        two_hands = (actions[:, 4] > 0.0) if self.bimanual else None
        offset, yaw = self._pose()
        before = self._error(offset, yaw)
        x, y, height, heading, length, on_top = sweep_from_action(act4.to(torch.float64), offset.to(torch.float64),
                                                                  yaw.to(torch.float64), self.stance)
        dx, dy = length * torch.cos(heading), length * torch.sin(heading)
        if two_hands is not None:
            # Keep mirrored two-hand sweeps straight (±y) so both hands stay cleanly inside their reach lobes.
            dx = torch.where(two_hands, torch.zeros_like(dx), dx)
            heading = torch.where(two_hands, torch.atan2(dy, dx), heading)
            length = torch.where(two_hands, dy.abs(), length)
        valid = reachable(self.stance, x, y) & reachable(self.stance, x + dx, y + dy)
        if two_hands is not None:
            valid2 = reachable(self.stance, -x, y) & reachable(self.stance, -x + dx, y + dy)
            valid = torch.where(two_hands, valid & valid2, valid)
        if self.push_only:
            valid = valid & (~on_top)
        asked = length
        if self.arm_reach is not None:                               # as far as the robot's arm planner gets
            covered = self.arm_reach.covered(act4, heading, on_top)
            if two_hands is not None:
                both_table = self.arm_reach_both or self.arm_reach
                covered_both = both_table.covered(act4, heading, on_top)
                mirrored = act4.clone()
                mirrored[:, 0] = -mirrored[:, 0]
                covered_both2 = both_table.covered(mirrored, heading, on_top)
                covered = torch.where(two_hands, torch.minimum(covered_both, covered_both2), covered)
            valid = valid & (covered >= 0)
            length = torch.minimum(length, covered.clamp(min=0))
        if self.g1_safe:
            # Keep sweeps inside the G1's zero-abort wrist-torque envelope (<=18 cm) and discourage arm-cut pushes.
            length = torch.clamp(length, max=0.18)
        self._sweep(valid, x, y, height, heading, length, two_hands=two_hands)
        self.episode_length_buf += 1
        # A world whose physics blew up (float32 Warp, about one sweep in 1500 here) ends without
        # reward or penalty, as if cut off by time, and starts afresh.
        broken = ~(torch.isfinite(self.sim.data.qpos).all(1) & torch.isfinite(self.sim.data.qvel).all(1))
        outcome = torch.where(broken, 0, self._outcome())
        offset, yaw = self._pose()
        aligned = (offset[:, 0].abs() <= 0.020) & (yaw.abs() <= math.radians(3.0)) & (offset[:, 1] >= -0.04) & (offset[:, 1] <= 0.005)
        ready_win = (self.ready_reward and (outcome == 0) & aligned & ~broken) if self.ready_reward else torch.zeros_like(broken)
        arm_cut = (valid & (length < asked - 0.011)) if self.arm_reach is not None else torch.zeros_like(valid)
        reward = before - self._error(offset, yaw) - 0.02 - 0.1 * (~valid).float() - (0.08 * arm_cut.float() if self.g1_safe else 0.0) + self.reward_of[outcome] + 3.5 * ready_win.float()
        reward = torch.where(broken, 0.0, reward)
        terminated = ((outcome != 0) | ready_win) & ~broken
        truncated = (self.episode_length_buf >= self.horizon) | broken
        done = terminated | truncated
        extras = {"time_outs": truncated & ~terminated, "log": {"blown_up_worlds": broken.float().mean()}}
        finished = int((done & ~broken).sum())
        if finished:
            done_ok = done & ~broken
            succeeded = self.success_of[outcome[done_ok]] | ready_win[done_ok]
            extras["log"]["success"] = succeeded.float().mean()
            if self.ready_reward:
                extras["log"]["end/ready_to_press"] = ready_win[done_ok].float().mean()
            for index, name in enumerate(OUTCOMES):
                extras["log"]["end/" + name.replace(", ", "_").replace(" ", "_")] = (outcome[done_ok] == index).float().mean()
            extras["log"]["sweeps_per_episode"] = self.episode_length_buf[done_ok].float().mean()
            extras["log"]["invalid_sweeps"] = (~valid).float().mean()
            if self.arm_reach is not None:
                extras["log"]["arm_cut_sweeps"] = (valid & (length < asked - 0.011)).float().mean()
            if two_hands is not None:
                extras["log"]["bimanual_sweeps"] = (valid & two_hands).float().mean()
        self._last = {"outcome": outcome, "valid": valid, "on_top": on_top, "broken": broken,
                      "sweep": (x, y, height, heading, length)}
        self._reset(torch.nonzero(done).flatten())
        return self._observations(), reward.float(), done.long(), extras

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        return self._observations(), {}


def runner_cfg(args):
    """PPO settings, in the form RSL-RL's OnPolicyRunner takes (via mjlab's config classes)."""
    from dataclasses import asdict

    from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    cfg = RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(128, 128), activation="elu", obs_normalization=False,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6, "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(128, 128), activation="elu", obs_normalization=False),
        # Simulating a sweep costs far more than learning from it, so learn hard from each batch:
        # with 4096 worlds x 5 sweeps, 10 epochs x 16 minibatches is about 8 updates per 1000
        # sweeps (Stable-Baselines3 on the CPU does about 40; 5 x 4 here was 1).
        algorithm=RslRlPpoAlgorithmCfg(learning_rate=args.lr, gamma=0.95, lam=0.95, entropy_coef=0.003,
                                       num_learning_epochs=args.epochs, num_mini_batches=args.minibatches,
                                       desired_kl=0.01),
        obs_groups={"actor": ("actor",), "critic": ("critic",)}, num_steps_per_env=args.steps_per_env,
        max_iterations=args.iterations, save_interval=args.save_interval, experiment_name="slab_mjlab",
        logger="tensorboard", seed=args.seed)
    cfg = asdict(cfg)
    for key in ("actor", "critic"):                                 # as mjlab's runner: RSL-RL's MLPModel rejects
        for option in ("cnn_cfg", "distribution_cfg", "rnn_type"):   # unused optional settings
            if cfg[key].get(option) is None:
                cfg[key].pop(option, None)
        if "rnn_type" not in cfg[key]:
            cfg[key].pop("rnn_hidden_dim", None)
            cfg[key].pop("rnn_num_layers", None)
    return cfg


def check(args):
    """Same start, physics and actions in slab_env.py (CPU) and here (world 0): compare after each sweep."""
    batch = SlabBatch(num_envs=args.envs, device=args.device, seed=args.seed, noise=False, pool_size=args.envs, solver=args.solver)
    cpu, rng = batch.cpu, np.random.default_rng(args.seed)
    import mujoco
    worst = 0.0
    for trial in range(args.trials):
        world = torch.tensor([0], device=batch.device)
        batch._reset(torch.arange(batch.num_envs, device=batch.device))
        mujoco.mj_resetData(cpu.model, cpu.data)                    # copy world 0 into the CPU env
        cpu.data.qpos[:] = batch.sim.data.qpos[0].cpu().numpy()
        cpu.data.qvel[:] = batch.sim.data.qvel[0].cpu().numpy()
        cpu.data.ctrl[:] = batch.sim.data.ctrl[0].cpu().numpy()
        model = cpu.model
        model.geom_friction[cpu.tray_geoms, 0] = float(batch.sim.model.geom_friction[0, batch.tray_geoms[0], 0])
        model.geom_friction[cpu.hand_geom, 0] = float(batch.sim.model.geom_friction[0, batch.hand_geom, 0])
        model.body_mass[cpu.slab_bodies] = batch.sim.model.body_mass[0, batch.slab_bodies].cpu().numpy()
        model.body_inertia[cpu.slab_bodies] = batch.sim.model.body_inertia[0, batch.slab_bodies].cpu().numpy()
        model.jnt_stiffness[:] = batch.sim.model.jnt_stiffness[0].cpu().numpy()
        mujoco.mj_forward(cpu.model, cpu.data)
        cpu.steps = 0
        for sweep in range(3):
            action = rng.uniform(-1, 1, 4)
            numpy_sweep = sp.sweep_from_action(action, *cpu.pose(), cpu.stance)
            _, _, _, _, info = cpu.step(action)
            batch.step(torch.as_tensor(np.tile(action, (batch.num_envs, 1)), device=batch.device))
            torch_sweep = [float(v[0]) for v in batch._last["sweep"]]
            gpu_outcome = OUTCOMES[int(batch._last["outcome"][0])]
            pose_gap = 0.0
            if gpu_outcome == "on top" and info["outcome"] == "on top":
                pose_gap = float(np.abs(batch.sim.data.xpos[0, batch.slab].cpu().numpy() - cpu.data.xpos[cpu.slab]).max())
                worst = max(worst, pose_gap)
            print(f"trial {trial} sweep {sweep}: action map gap {np.abs(np.array(numpy_sweep[:5]) - torch_sweep).max():.1e}; "
                  f"outcome cpu '{info['outcome']}' gpu '{gpu_outcome}'; slab position gap {1000 * pose_gap:.1f} mm")
            if info["outcome"] != "on top" or gpu_outcome != "on top":
                break
    print(f"largest slab position gap while both on top: {1000 * worst:.1f} mm")


def speed(args):
    batch = SlabBatch(num_envs=args.envs, device=args.device, seed=args.seed, solver=args.solver)
    actions = torch.rand(args.envs, 4, device=batch.device) * 2 - 1
    batch.step(actions)
    torch.cuda.synchronize() if batch.device.type == "cuda" else None
    started = time.time()
    for _ in range(args.rounds):
        batch.step(torch.rand(args.envs, 4, device=batch.device) * 2 - 1)
    torch.cuda.synchronize() if batch.device.type == "cuda" else None
    rate = args.rounds * args.envs / (time.time() - started)
    print(f"{rate:,.0f} sweeps per second with {args.envs} worlds")


def train(args):
    from rsl_rl.runners import OnPolicyRunner
    batch = SlabBatch(num_envs=args.envs, device=args.device, stance=args.stance, horizon=args.horizon,
                      seed=args.seed, solver=args.solver,
                      arm_reach=args.arm_reach, arm_reach_both=args.arm_reach_both,
                      push_only=args.push_only, no_away=args.no_away,
                      filled_tray=args.filled_tray, with_history=args.with_history, bimanual=args.bimanual,
                      ready_reward=args.ready_reward, pull_back=args.pull_back, g1_safe=args.g1_safe)
    if args.amp_demos:
        from tools.reference_motion import AMPWrapper
        batch = AMPWrapper(batch, args.amp_demos, style_weight=args.amp_weight,
                           with_history=args.with_history, bimanual=args.bimanual)
    log_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    runner = OnPolicyRunner(batch, runner_cfg(args), str(log_dir), device=args.device)
    if args.resume:
        runner.load(args.resume)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    print(f"policies in {log_dir}")


def evaluate(args):
    """One episode per world with a trained policy, or with random sweeps when no checkpoint is given."""
    batch = SlabBatch(num_envs=args.envs, device=args.device, stance=args.stance, horizon=args.horizon,
                      seed=args.seed + 7, solver=args.solver,
                      arm_reach=args.arm_reach, arm_reach_both=args.arm_reach_both,
                      push_only=args.push_only, no_away=args.no_away,
                      filled_tray=args.filled_tray, with_history=args.with_history, bimanual=args.bimanual,
                      ready_reward=args.ready_reward, pull_back=args.pull_back, g1_safe=args.g1_safe)
    if args.checkpoint:
        from rsl_rl.runners import OnPolicyRunner
        runner = OnPolicyRunner(batch, runner_cfg(args), None, device=args.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=args.device)
    else:
        policy = lambda obs: torch.rand(args.envs, 4, device=batch.device) * 2 - 1
    obs = batch.get_observations()
    ended = torch.zeros(args.envs, dtype=torch.bool, device=batch.device)
    final = torch.zeros(args.envs, dtype=torch.long, device=batch.device)
    with torch.inference_mode():
        for _ in range(batch.horizon):
            obs, _, done, _ = batch.step(policy(obs))
            fresh = done.bool() & ~ended
            final[fresh] = batch._last["outcome"][fresh]
            ended |= done.bool()
    shares = {name: f"{float((final == i).float().mean()):.0%}" for i, name in enumerate(OUTCOMES)}
    print(f"{args.envs} episodes: success {float(batch.success_of[final].float().mean()):.1%}; {shares}")


class NumpyPolicy:
    """A policy exported by `export`, run with numpy alone, with the predict() that slab_policy.decide
    and slab_env.py call on a Stable-Baselines3 model. Returns the mean action (deterministic)."""

    def __init__(self, path):
        weights = np.load(path)
        self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(int(weights["layers"]))]

    def predict(self, observation, deterministic=True):
        h = np.asarray(observation, dtype=np.float32)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(h))                  # ELU, as in runner_cfg()
        return h, None


def export(args):
    """Write the actor of an RSL-RL checkpoint as plain arrays (w0, b0, w1, ...) for NumpyPolicy."""
    import re
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = next(value for key, value in state.items() if "actor" in key and isinstance(value, dict))
    linear = sorted({int(m.group(1)) for k in actor for m in [re.match(r"mlp\.(\d+)\.weight$", k)] if m})
    arrays = {"layers": np.array(len(linear))}
    for i, index in enumerate(linear):
        arrays[f"w{i}"] = actor[f"mlp.{index}.weight"].numpy()
        arrays[f"b{i}"] = actor[f"mlp.{index}.bias"].numpy()
    spread = [value for key, value in actor.items() if key.endswith("std_param")]
    if spread:                                                        # std_type "scalar": the std itself
        arrays["std"] = spread[0].numpy()                             # slab_policy.ArrayPolicy samples with it
    out = Path(args.out_policy or Path(args.checkpoint).with_suffix(".npz"))
    np.savez(out, **arrays)
    # The numpy version must give the torch version's actions.
    from rsl_rl.runners import OnPolicyRunner  # noqa: F401  (only to fail early if the format is unexpected)
    obs_dim = int(actor[f"mlp.{linear[0]}.weight"].shape[1])
    probe = np.random.default_rng(0).uniform(-1, 1, (64, obs_dim)).astype(np.float32)
    h = torch.as_tensor(probe)
    for i, index in enumerate(linear):
        h = torch.nn.functional.linear(h, actor[f"mlp.{index}.weight"], actor[f"mlp.{index}.bias"])
        h = torch.nn.functional.elu(h) if i < len(linear) - 1 else h
    gap = np.abs(NumpyPolicy(out).predict(probe)[0] - h.numpy()).max()
    print(f"{out}: {len(linear)} layers, numpy matches torch to {gap:.1e}")


def _cpu_episode(job):
    """One slab_env.py episode on the CPU with a NumpyPolicy; returns the final outcome."""
    path, seed, stance = job
    policy, env = NumpyPolicy(path), se.SlabEnv(stance)
    obs = env.reset(seed=seed)
    for _ in range(env.horizon):
        obs, _, terminated, truncated, info = env.step(policy.predict(obs)[0])
        if terminated or truncated:
            break
    return info["outcome"]


def cpu_evaluate(args):
    """The exported policy in the original slab_env.py (CPU MuJoCo): does it transfer from Warp?"""
    from collections import Counter
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        outcomes = Counter(pool.map(_cpu_episode, [(args.policy, 50_000 + i, args.stance) for i in range(args.episodes)]))
    success = sum(outcomes[name] for name in se.SUCCESS) / args.episodes
    print(f"slab_env.py (CPU), {args.episodes} episodes: success {success:.1%}; "
          + ", ".join(f"{name} {count / args.episodes:.0%}" for name, count in outcomes.most_common()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("check", "speed", "train", "evaluate", "export", "cpu-evaluate"))
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stance", choices=("front", "any"), default="front")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=4, help="check: starts compared")
    parser.add_argument("--rounds", type=int, default=3, help="speed: batches of sweeps timed")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--steps-per-env", type=int, default=10, help="sweeps per world per PPO iteration")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=10, help="train: passes over each batch")
    parser.add_argument("--minibatches", type=int, default=16, help="train: minibatches per pass")
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--out", default="runs/slab_mjlab")
    parser.add_argument("--resume", help="train: checkpoint to continue from")
    parser.add_argument("--checkpoint", help="evaluate: the model_*.pt to test")
    parser.add_argument("--out-policy", help="export: where the .npz goes (default: next to the checkpoint)")
    parser.add_argument("--policy", help="cpu-evaluate: an exported .npz")
    parser.add_argument("--episodes", type=int, default=256, help="cpu-evaluate: episodes")
    parser.add_argument("--workers", type=int, default=8, help="cpu-evaluate: processes")
    parser.add_argument("--arm-reach", help="Table from tools/sweep_reach.py: cut each sweep where the arms stop")
    parser.add_argument("--arm-reach-both", help="Two-hand no-waist-twist reach table for --bimanual sweeps")
    parser.add_argument("--horizon", type=int, default=10, help="Max sweeps per episode")
    parser.add_argument("--ready-reward", action="store_true", help="Award +3.5 terminal success when aligned in ready_to_press while on top")
    parser.add_argument("--pull-back", action="store_true", help="Include 25%% slightly-far (across +0.5..+5.5cm) starts to train top-drag pull-back")
    parser.add_argument("--g1-safe", action="store_true", help="Cap sweeps <=18cm and penalize arm-cut pushes to stay inside G1 zero-abort wrist-torque envelope")
    parser.add_argument("--push-only", action="store_true", help="Disallow top drags (side pushes only)")
    parser.add_argument("--no-away", action="store_true", help="Exclude unreachable 'away' starts from front-stance training")
    parser.add_argument("--filled-tray", action="store_true", help="Scenario 2: fill far tray with installed batt and start across the seam")
    parser.add_argument("--with-history", action="store_true", help="12-dim observation with last sweep and observed displacement")
    parser.add_argument("--bimanual", action="store_true", help="5-dim action allowing mirrored two-hand sweeps (2x force)")
    parser.add_argument("--amp-demos", help="Path to JSON/JSONL reference demos to enable AMP style reward during PPO training")
    parser.add_argument("--amp-weight", type=float, default=0.3, help="Weight on AMP style reward when --amp-demos is set")
    parser.add_argument("--solver", default="", help='MujocoCfg overrides, e.g. "iterations=20,ls_iterations=10,tolerance=1e-5"')
    args = parser.parse_args()
    args.solver = {k: (int(v) if k.endswith("iterations") else float(v))
                   for k, v in (item.split("=") for item in args.solver.split(",") if item)}
    {"check": check, "speed": speed, "train": train, "evaluate": evaluate, "export": export,
     "cpu-evaluate": cpu_evaluate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
