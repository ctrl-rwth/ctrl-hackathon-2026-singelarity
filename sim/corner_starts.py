"""Stage mirrored, physically supported near-corner catches for PPO."""

from pathlib import Path

import mujoco
import numpy as np

from .raised_edge import PANEL, RaisedEdge, build, model_directory


def classify(fixture):
    """Name the corner from upward rail contact load, in the robot's left/right frame."""
    m, d = fixture.model, fixture.data
    tray = d.body(PANEL)
    force = np.zeros(2)
    backing_load = 0.0
    wrench = np.empty(6)
    for i, c in enumerate(d.contact):
        a, b = c.geom
        if a in fixture.slab_geoms:
            partner, direction = b, -1
        elif b in fixture.slab_geoms:
            partner, direction = a, 1
        else:
            continue
        mujoco.mj_contactForce(m, d, i, wrench)
        up = max(0.0, direction * (c.frame.reshape(3, 3).T @ wrench[:3])[2])
        if partner == fixture.backing:
            backing_load += up
        p = (c.pos - tray.xpos) @ tray.xmat.reshape(3, 3)
        if (
            p[0] < -0.40
            and abs(p[1]) > 0.07
            and m.geom(partner).name.startswith(PANEL)
            and "rail" in m.geom(partner).name
        ):
            force[int(p[1] < 0)] += up
    if backing_load < 0.5 or max(force) < 0.8 or min(force) > 0.2 * max(force):
        return -1
    return int(force.argmax())


def generate(path, pairs, seed, directory):
    fixture = RaisedEdge(build(directory), "wait", 0)
    m, d = fixture.model, fixture.data
    start = m.joint("slab_free").qposadr[0]
    rng = np.random.default_rng(seed)
    states, velocities = [], []
    for attempt in range(50 * pairs):
        dx, dy, yaw, roll, pitch = rng.uniform(
            [-0.014, 0.005, 0.012, -0.12, 0.01], [0.024, 0.030, 0.09, 0.12, 0.13]
        )
        pair = {}
        for sign in (1, -1):
            fixture.reset()
            d.qpos[start : start + 3] += [-dx, sign * dy, 0.015]
            quat = np.empty(4)
            mujoco.mju_euler2Quat(
                quat, np.array([sign * roll, pitch, -sign * yaw]), "xyz"
            )
            d.qpos[start + 3 : start + 7] = quat
            mujoco.mj_forward(m, d)
            for _ in range(125):
                fixture.advance_physics()
            side = classify(fixture)
            if side < 0 or any(fixture.touching()) or d.warning.number.any():
                break
            pair[side] = (d.qpos.copy(), d.qvel.copy())
        if len(pair) == 2:
            for side in (0, 1):
                q, v = pair[side]
                states.append(q)
                velocities.append(v)
            if len(states) == pairs * 2:
                break
    if len(states) < pairs * 2:
        raise RuntimeError(f"Only created {len(states) // 2}/{pairs} valid pairs")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, qpos=states, qvel=velocities, seed=seed, slab_model="coupled-strips")
    print(
        f"Saved {pairs} physically paired catches to {path} in {attempt + 1} candidate pairs",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--pairs", type=int, default=24)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model-dir")
    args = p.parse_args()
    generate(args.path, args.pairs, args.seed, model_directory(args.model_dir))
