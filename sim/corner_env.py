"""Batched mjlab contact task with independent Cartesian palm corrections."""

import mujoco
import numpy as np
import torch
from mjlab.sim import Simulation, SimulationCfg
from mjlab.sim.sim import MujocoCfg

from .g1_scene import BOX_CORNERS
from .raised_edge import PANEL, RaisedEdge, build

DT = 0.1
SUBSTEPS = 50
MOVE = 24
HISTORY = 4


class CornerEnv:
    def __init__(
        self, directory, worlds, device, stroke="sweep", slab_model="coupled-strips",
        *, fixture=None, move=None,
    ):
        self.n, self.device = worlds, device
        self.move = move if move is not None else (MOVE if stroke == "sweep" else 2 * MOVE)
        self.horizon = self.move + 10
        self.stroke = stroke
        self.slab_model = slab_model
        if fixture is None:
            fixture = RaisedEdge(build(directory, slab_model=slab_model), "sweep", 0)
        f = self.fixture = fixture
        self.m = f.model
        self.t = lambda x: torch.as_tensor(x, device=device)
        # Precompute local inverse kinematics around each nominal palm pose.
        # Residuals are expressed in metres of the level tray axes.
        path = np.asarray(f.poses)
        if stroke == "sweep-tuck":
            tuck = f.tuck_path(-0.68, -0.54, 0.91, 1.15, 0.805, -0.06, 120)
            # Give the sweep and the tuck equal control time.
            grid = np.linspace(0.0, len(path) - 1, len(tuck))
            sweep = np.stack(
                [np.interp(grid, np.arange(len(path)), col) for col in path.T], axis=1
            )
            path = np.concatenate([sweep, tuck])
        self.path, maps = [], []
        m = self.m
        for tick in range(self.move):
            phase = (tick + 1) * (len(path) - 1) / self.move
            i = min(int(phase), len(path) - 2)
            q = path[i] + (phase - i) * (path[i + 1] - path[i])
            self.path.append(q)
            f.ik.qpos[f.qpos_addresses] = q
            mujoco.mj_forward(m, f.ik)
            jac = []
            for arm, site in zip(f.arm, f.palms):
                mujoco.mj_jacSite(m, f.ik, f.jac_pos, f.jac_rot, site)
                dofs = m.jnt_dofadr[f.joints[arm]]
                j = np.vstack([f.jac_pos[:, dofs], 0.12 * f.jac_rot[:, dofs]])
                jac.append(
                    (j.T @ np.linalg.solve(j @ j.T + 0.0004 * np.eye(6), np.eye(6)))[
                        :, :3
                    ]
                )
            maps.append(jac)
        self.path = self.t(np.array(self.path)).float()
        self.maps = self.t(np.array(maps)).float()
        self.scale = self.t([0.065, 0.09, 0.055])
        self.arm = self.t(np.asarray(f.arm))
        self.qadr = self.t(f.qpos_addresses[f.arm])
        self.vadr = self.t(m.jnt_dofadr[f.joints[f.arm]])
        self.limits = self.t(m.jnt_range[f.joints[f.arm]]).float()
        self.tray = m.body(PANEL).id
        self.origin = self.t(f.data.body(PANEL).xpos.copy()).float()
        self.rim = float(f.rail.pos[2] + f.rail.size[2])
        backing = m.geom(f.backing)
        self.floor = float(backing.pos[2] + backing.size[2])
        side_rail = m.geom(f"{PANEL}_long_rail_1")
        opening = [
            -(f.rail.pos[0] + f.rail.size[0]),
            side_rail.pos[1] - side_rail.size[1],
        ]
        self.opening = self.t(opening).float()
        self.rim_origin = self.t([-opening[0], 0.0, self.rim]).float()
        self.slab = self.t(sorted(f.slab_geoms))
        self.base_idx = self.t([sorted(f.slab_geoms).index(g) for g in f.bases])
        self.local_boxes = self.t(
            m.geom_size[sorted(f.slab_geoms), None, :] * BOX_CORNERS
        ).float()
        # Five top front-edge samples, ordered from robot left to robot right.
        ends = ["2_1", "2", "1", "0", "0_-1"] if slab_model == "coupled-strips" else ["2", "2", "1", "0", "0"]
        self.landmarks = [m.geom(f"pad_surface_0_{k}").id for k in ends]
        size = m.geom_size[self.landmarks]
        self.local_points = self.t(
            size * np.array([[-1, y, 1] for y in [1, 0, 0, 0, -1]])
        ).float()
        self.s = Simulation(
            worlds,
            SimulationCfg(
                nconmax=384,
                njmax=2048,
                mujoco=MujocoCfg(iterations=12, ls_iterations=8),
            ),
            model=m,
            device=device,
        )
        self.d = self.s.data
        self.robot_dofs = self.t(f.robot_dofs)
        self.hand_kind = torch.full((m.ngeom,), -1, device=device)
        for k, ids in enumerate(f.hand_geoms):
            self.hand_kind[list(ids)] = k
        self.is_slab = torch.zeros(m.ngeom, dtype=torch.bool, device=device)
        self.is_slab[self.slab] = True
        self.is_robot = self.t(m.geom_bodyid >= m.body("pelvis").id)
        self.is_rail = self.t(
            [
                m.geom(i).name.startswith(PANEL) and "rail" in m.geom(i).name
                for i in range(m.ngeom)
            ]
        )
        self.slots = torch.arange(self.s.wp_data.naconmax, device=device)
        self.worlds = torch.arange(worlds, device=device)

    def zeros(self, *shape):
        return torch.zeros((self.n, *shape), device=self.device)

    def reset(self, bank, ids, seed):
        self.s.reset()
        self.tick = 0
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.d.qpos[:] = self.t(bank["qpos"][ids]).float()
        self.d.qvel[:] = self.t(bank["qvel"][ids]).float()
        self.d.ctrl[:] = self.t(self.fixture.poses[0]).float()
        self.s.forward()
        self.last = self.zeros(6)
        self.last_points = self.zeros(5, 3)
        self.age = self.zeros(5) + 1.0
        self.bias = self.noise(1, 3) * 0.002
        self.frames = []
        self.side = self.t(np.asarray(ids) % 2)
        self.cost, _ = self.geometry()
        self.hold_ok = torch.ones_like(self.side, dtype=torch.bool)
        self.contact_sum = self.zeros(2, 3)
        self.contact_weight = self.zeros(2)
        self.action_sum = self.zeros(2, 3)
        self.initial_catch = self.contacts()[4]
        return self.observe()

    def noise(self, *shape):
        return torch.randn((self.n, *shape), generator=self.rng, device=self.device)

    def observe(self):
        d = self.d
        rot = d.geom_xmat[:, self.landmarks].reshape(self.n, 5, 3, 3)
        points = d.geom_xpos[:, self.landmarks] + (
            rot @ self.local_points[..., None]
        ).squeeze(-1)
        hands = d.site_xpos[:, self.fixture.palms]
        # Visibility emulator for a fixed oblique RGB-D view. Test with real
        # camera estimates before deployment. No contact identity enters the actor.
        camera = self.origin + self.t([-0.75, -0.15, 1.05])
        ray = points - camera
        diff = hands[:, None, :, :] - camera
        fraction = (diff * ray[:, :, None, :]).sum(-1) / ray.square().sum(
            -1, keepdim=True
        )
        dist = (diff - fraction[..., None] * ray[:, :, None, :]).norm(dim=-1)
        hidden = ((dist < 0.075) & (fraction > 0) & (fraction < 1)).any(-1)
        visible = ~hidden & (
            torch.rand(hidden.shape, device=self.device, generator=self.rng) > 0.035
        )
        rel = points - self.origin - self.rim_origin
        measured = rel + self.bias + 0.003 * self.noise(5, 3)
        self.last_points = torch.where(visible[..., None], measured, self.last_points)
        self.age = torch.where(visible, 0.0, (self.age + DT).clamp(max=1.0))
        feature = torch.cat(
            [
                self.last_points * self.t([12.0, 4.0, 10.0]),
                visible[..., None],
                self.age[..., None],
            ],
            -1,
        )
        q = d.qpos[:, self.qadr] + 0.001 * self.noise(2, 7)
        dq = d.qvel[:, self.vadr] + 0.01 * self.noise(2, 7)
        palms = (hands - self.origin + self.bias).flatten(1)
        frame = torch.cat(
            [
                feature.flatten(1),
                q.flatten(1),
                dq.flatten(1) * 0.2,
                palms,
                self.last,
                self.zeros(1) + self.tick / self.horizon,
            ],
            1,
        )
        self.frames = (self.frames + [frame])[-HISTORY:]
        return torch.stack(
            ([self.frames[0]] * (HISTORY - len(self.frames)) + self.frames), 1
        )

    def geometry(self):
        d = self.d
        rotation = d.geom_xmat[:, self.slab].reshape(self.n, -1, 3, 3)
        corners = (
            self.local_boxes @ rotation.transpose(-1, -2)
            + d.geom_xpos[:, self.slab, None, :]
        )
        trayrot = d.xmat[:, self.tray].reshape(self.n, 3, 3)
        local = (corners - d.xpos[:, None, None, self.tray, :]) @ trayrot[:, None, :, :]
        over = (local[..., :2].abs() - self.opening).amax(dim=(1, 2, 3))
        height = local[..., 2].amax(dim=(1, 2)) - self.rim
        bottom = (local[:, self.base_idx, ::2, 2] - self.floor).abs().amax(dim=(1, 2))
        cost = height.relu() * 5 + over.relu() * 8 + bottom * 3
        return cost, (height < 0.002) & (over < 0.0005) & (bottom < 0.002)

    def contacts(self):
        """Average real solver contact locations per hand, ignoring inactive slots."""
        d, c = self.d, self.d.contact
        a, b = c.geom.long().clamp(0, self.m.ngeom - 1).unbind(-1)
        world = c.worldid.long().clamp(0, self.n - 1)
        live = (
            (self.slots < d.nacon[0]) & (c.efc_address[:, 0] >= 0) & (c.dist <= 0.0005)
        )
        other = torch.where(self.is_slab[a], b, a)
        active = live & (self.is_slab[a] | self.is_slab[b])
        # Pyramidal friction constraints. Each row contributes to the normal load.
        addr = c.efc_address.long()
        forces = (
            torch.where(
                addr >= 0,
                d.efc.force[world[:, None], addr.clamp(0, self.s.wp_data.njmax - 1)],
                0.0,
            )
            .sum(1)
            .clamp_min(0)
        )
        active = active & (forces > 0.02)
        palm = self.hand_kind[other]
        key = world * 2 + palm.clamp_min(0)
        w = forces * (active & (palm >= 0))
        total = self.zeros(2).view(-1).scatter_add_(0, key, w).view(self.n, 2)
        pos = c.pos - self.origin
        summed = (
            self.zeros(2, 3)
            .view(-1, 3)
            .index_add_(0, key, torch.where(w[:, None] > 0, pos * w[:, None], 0.0))
            .view(self.n, 2, 3)
        )
        rail = (
            active & self.is_rail[other] & (pos[:, 0] < -0.4) & (pos[:, 1].abs() > 0.07)
        )
        rail_key = world * 2 + (pos[:, 1] < 0).long()
        loads = (
            self.zeros(2)
            .flatten()
            .scatter_add_(0, rail_key, forces * rail)
            .view(self.n, 2)
        )
        backing = (
            self.zeros().scatter_add_(
                0, world, (active & (other == self.fixture.backing)).float()
            )
            > 0
        )
        robot = (
            self.zeros().scatter_add_(0, world, (active & self.is_robot[other]).float())
            > 0
        )
        return total, summed, backing, robot, loads

    def step(self, action):
        active = self.tick < self.move
        before = self.d.ctrl.clone()
        k = min(self.tick, self.move - 1)
        cmd = self.path[k].expand(self.n, -1).clone()
        gate = max(0.0, min(1.0, (self.tick + 1) / 3, (self.move - 1 - self.tick) / 5))
        self.last = action.clamp(-1, 1) * gate
        delta = self.last.reshape(self.n, 2, 3) * self.scale
        dq = (self.maps[k] @ delta[..., None]).squeeze(-1).clamp(-0.40, 0.40)
        cmd[:, self.arm] = (cmd[:, self.arm] + dq).clamp(
            self.limits[..., 0], self.limits[..., 1]
        )
        if active:
            self.action_sum += delta
        reward = self.zeros()
        for j in range(5):
            self.d.ctrl[:] = torch.lerp(before, cmd, (j + 1) / 5)
            self.d.qfrc_applied[:, self.robot_dofs] = self.d.qfrc_bias[
                :, self.robot_dofs
            ]
            for _ in range(SUBSTEPS // 5):
                self.s.step()
            if not active or j == 4:
                weight, pos, backing, robot, _ = self.contacts()
                if not active:
                    _, seated = self.geometry()
                    self.hold_ok &= seated & backing & ~robot
                else:
                    self.contact_sum += pos
                    self.contact_weight += weight
                    # Modest guidance for a loaded palm on the initially supported side.
                    w = weight[self.worlds, self.side]
                    hit = pos[self.worlds, self.side, 1] / w.clamp_min(0.01)
                    toward = torch.where(self.side == 0, hit, -hit)
                    reward += (
                        0.12 * (w > 0.5) * torch.exp(-((toward - 0.20) / 0.07).square())
                    )
                    if self.stroke == "sweep-tuck":
                        # Teach load redistribution using real contacts. Left/right
                        # labels only shape rewards and never enter the actor.
                        centre = pos[:, :, 1].sum(1) / weight.sum(1).clamp_min(0.1)
                        signed = torch.where(self.side == 0, centre, -centre)
                        bilateral = (weight.amin(1) / 1.0).clamp(0, 1)
                        reward += 0.55 * bilateral * torch.tanh(signed / 0.065)
        cost, _ = self.geometry()
        reward += 5 * (self.cost - cost) - 0.002 * self.last.square().sum(1)
        self.cost = cost
        self.tick += 1
        if self.tick == self.horizon:
            reward += 8 * self.hold_ok.float() - cost
        if (
            not torch.isfinite(self.d.qpos).all()
            or (self.d.nefc > self.s.wp_data.njmax).any()
            or self.d.nacon[0] > self.s.wp_data.naconmax
        ):
            raise RuntimeError("Invalid physics or solver capacity overflow")
        return self.observe(), reward
