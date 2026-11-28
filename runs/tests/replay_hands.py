"""Replay a human take in the sim by driving the block hands along the recorded palm paths, and compare the
slab's motion with the recorded slab track (release demo-depth-v1: hands.csv, slab_track.csv; local only).

Box frame (release) -> sim: x = x_box - 0.655 (along, robot's right +), y = y_box - 0.30875 (across, away from
the person +), z = z_box (0 = rim top). The hands are position-driven with force caps (the person's forces are
unknown), pressing `--depth` below the recorded palm height so they grip; a hand away from the slab (no row,
or more than 25 cm above the rim) goes up. Scenario-2 tray (filled second tray), calibrated slab.

    python runs/tests/replay_hands.py booth_22 [--friction 1.0,2.0,3.0] [--depth 0.02] [--plot out.png]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slab_calib as sc                                     # noqa: E402

RELEASE = Path.home() / "gm461_recordings/_release/share_juell"
BOX = np.array([0.655, 0.30875])


def load(take):
    import pandas as pd
    track = pd.read_csv(RELEASE / take / "slab_track.csv")
    hands = pd.read_csv(RELEASE / take / "hands.csv")
    hands = hands[(hands.frame3d == "box") & ~hands.source.astype(str).str.contains("suspect|rejected")]
    return track, hands


def palm_paths(hands, times):
    """Per hand (L, R): array over `times` of (x, y, z) in sim coordinates, NaN where unseen."""
    out = {}
    for side in ("L", "R"):
        h = hands[hands.hand == side].sort_values("t_s")
        path = np.full((len(times), 3), np.nan)
        if len(h):
            t = h.t_s.values
            for k, col in enumerate(("x", "y", "z")):
                v = h[col].values - (BOX[k] if k < 2 else 0.0)
                inside = (times >= t.min()) & (times <= t.max())
                path[inside, k] = np.interp(times[inside], t, v)
                # gaps longer than 0.6 s count as unseen
            gap = np.array([np.min(np.abs(t - tt)) if len(t) else np.inf for tt in times]) > 0.6
            path[gap] = np.nan
        out[side] = path
    return out


def run(job):
    take, hand_mu, depth, cap, press_cap, forward = job[:6]
    surfaces = len(job) > 6 and job[6]            # also return the slab's top surface and the hands, per frame
    track, hands = load(take)
    se = sc.setup("full", 250.0, 10, 2.0)
    import slab_policy as sp
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2, filled_tray=True)
    env.reset(seed=0, case="toward")
    env.reachable = lambda x, y: True
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = 1.3
    m.geom_friction[env.installed_geoms, 0] = 0.9
    m.geom_friction[env.hand_geoms, 0] = hand_mu
    for u in env.hands_u:
        m.actuator_forcerange[u[:2]] = (-cap, cap)
        m.actuator_forcerange[u[2]] = (-press_cap, press_cap)
    mujoco.mj_resetData(m, d)
    first = track.iloc[0]
    yaw = np.radians(first.yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + first.along_cm / 100 - BOX[0], sp.TARGET[1] + first.across_cm / 100 - BOX[1],
                                         env.on_rails + 0.01, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park()
    mujoco.mj_step(m, d, nstep=1000)
    rim_z = env.seated_z + sp.DEPTH / 2
    times = track.t_s.values
    paths = palm_paths(hands, times)
    bodies = set(env.slab_bodies.tolist())
    geom = np.zeros(1, np.int32)

    def measure():
        mujoco.mj_forward(m, d)
        (x, y), yaw_now = env.pose()[0], env.pose()[1]
        tops = {}
        for name, ys in (("near", -0.22), ("far", 0.22), ("mid", 0.0)):
            hits = []
            for xx in np.arange(-0.4, 0.41, 0.1):
                dist = mujoco.mj_ray(m, d, np.array([sp.TARGET[0] + x + xx, sp.TARGET[1] + y + ys, rim_z + 0.8]),
                                     np.array([0, 0, -1.0]), None, 1, -1, geom)
                if dist >= 0 and m.geom_bodyid[geom[0]] in bodies:
                    hits.append(0.8 - dist)
            tops[name] = 100 * np.median(hits) if hits else np.nan
        return 100 * x, 100 * y, np.degrees(yaw_now), tops["near"], tops["far"], tops["mid"]

    def surface():
        pts = []
        for xx in np.arange(-0.62, 0.621, 0.03):
            for yy in np.arange(-0.30, 0.90, 0.03):
                dist = mujoco.mj_ray(m, d, np.array([sp.TARGET[0] + xx, sp.TARGET[1] + yy, rim_z + 0.8]), np.array([0, 0, -1.0]), None, 1, -1, geom)
                if dist >= 0 and m.geom_bodyid[geom[0]] in bodies:
                    pts.append((xx, yy, 0.8 - dist))
        hand_pos = [d.xpos[m.geom_bodyid[g]] - (sp.TARGET[0], sp.TARGET[1], rim_z) for g in env.hand_geoms]
        return np.array(pts), np.array(hand_pos)

    rows = [measure()]
    extra = [surface()] if surfaces else []
    step_time = 10 * m.opt.timestep
    for i in range(1, len(times)):
        ticks = max(1, int(round((times[i] - times[i - 1]) / step_time)))
        for tick in range(ticks):
            a = (tick + 1) / ticks
            for hand, side in enumerate(("L", "R")):
                p0, p1 = paths[side][i - 1], paths[side][i]
                u = env.hands_u[hand]
                if np.isnan(p0).any() or np.isnan(p1).any() or max(p0[2], p1[2]) > 0.25:
                    cur = d.qpos[env.hands_q[hand]]
                    d.ctrl[u] = (cur[0], cur[1], 0.45 + se.HAND[2])      # away: lift
                    continue
                p = p0 + a * (p1 - p0)
                d.ctrl[u] = (sp.TARGET[0] + p[0], sp.TARGET[1] + p[1] + forward, p[2] - depth + se.HAND[2])   # fingers lie further in
            mujoco.mj_step(m, d, nstep=10)
        rows.append(measure())
        if surfaces:
            extra.append(surface())
    return (job, np.array(rows), extra) if surfaces else (job, np.array(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("take")
    parser.add_argument("--friction", default="1.0,2.0,3.0", help="hand-on-slab friction values")
    parser.add_argument("--depth", default="0.05", help="aim this far below the recorded palm point (m; the palm point sits\n"
                        "~2-4 cm above the skin), comma-separated values allowed")
    parser.add_argument("--forward", default="0.0", help="shift the hand this far away from the person (m): the palm point\n"
                        "is at the wrist end, the fingers lie further in; comma-separated values allowed")
    parser.add_argument("--press-cap", type=float, default=20.0, help="downward force cap per hand (N)")
    parser.add_argument("--cap", type=float, default=40.0, help="force cap per hand axis (N)")
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    track, _ = load(args.take)
    jobs = [(args.take, float(f), float(dp), args.cap, args.press_cap, float(fw)) for fw in args.forward.split(",")
            for dp in args.depth.split(",") for f in args.friction.split(",")]
    with Pool(min(len(jobs), 12), maxtasksperchild=1) as pool:
        results = pool.map(run, jobs)
    rec = np.c_[track.along_cm - 65.5, track.across_cm - 30.9, track.yaw_deg, track.near_edge_cm, track.far_edge_cm, track.top_mean_cm]
    names = ["along", "across", "yaw", "near edge", "far edge", "top"]
    t = track.t_s.values
    print(f"{args.take}: recorded vs replayed (mean abs gap over the take, and at the end)")
    for job, sim in results:
        gaps = np.nanmean(np.abs(sim - rec), axis=0)
        print(f"hand friction {job[1]}, depth {job[2]}, forward {job[5]}: " + ", ".join(f"{n} {g:.1f}" for n, g in zip(names, gaps)) +
              f" | end: across {sim[-1, 1]:+.1f} (rec {rec[-1, 1]:+.1f}), near {sim[-1, 3]:+.1f} (rec {rec[-1, 3]:+.1f}), far {sim[-1, 4]:+.1f} (rec {rec[-1, 4]:+.1f})")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
        for ax, k in zip(axes, (1, 0, 3, 4)):
            ax.plot(t, rec[:, k], "k.-", lw=2, label="recorded")
            for job, sim in results:
                ax.plot(t, sim[:, k], label=f"sim, mu {job[1]}, depth {job[2]}, fwd {job[5]}")
            ax.set_title(names[k] + " (cm)"); ax.set_xlabel("s")
        axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(args.plot, dpi=110)
        print(args.plot)


if __name__ == "__main__":
    main()
