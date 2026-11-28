"""Record a grid of parallel slab_env episodes side-by-side in Rerun (like Juell's multi-table view).

    .venv/bin/python -m viz.compare_grid --policy runs/5090_live/s1_iter75.npz --tables 6 --out runs/rerun/grid-iter75.rrd
    .venv/bin/rerun runs/rerun/grid-iter75.rrd
"""

import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=Path, required=True, help="Trained .npz or .zip policy")
    parser.add_argument("--tables", type=int, default=6, help="Number of side-by-side tables to run")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--out", type=Path, default=REPO / "runs/rerun/grid-demo.rrd")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()

    from viz import mjrr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="singelarity_grid", out=None if args.spawn else args.out, spawn=args.spawn)
    recorder = mjrr.Recorder(fps=20).install()

    import slab_env
    import slab_policy

    policy = slab_policy.load_policy(str(args.policy))
    use_hist = slab_policy.policy_obs_dim(policy) > 5
    bimanual = hasattr(policy, "layers") and policy.layers[-1][0].shape[0] >= 5
    cases = ("toward", "diagonal", "along")

    # Instantiate N independent SlabEnv worlds; mjrr.Recorder lays them out side-by-side automatically!
    envs = [slab_env.SlabEnv("front", with_history=use_hist, bimanual=bimanual) for _ in range(args.tables)]
    obs_list = [env.reset(seed=args.seed + i, case=cases[i % len(cases)]) for i, env in enumerate(envs)]
    done = [False] * args.tables
    outcomes = ["on top"] * args.tables

    for sweep in range(1, 11):
        if all(done):
            break
        for i, env in enumerate(envs):
            if done[i]:
                continue
            act = policy.predict(obs_list[i], deterministic=True)[0]
            obs_list[i], _, term, trunc, info = env.step(act)
            outcomes[i] = info["outcome"]
            if term or trunc:
                done[i] = True
                print(f"table {i + 1} ({cases[i % len(cases)]}): {info['outcome']} after {sweep} sweeps", flush=True)

    for i in range(args.tables):
        if not done[i]:
            print(f"table {i + 1} ({cases[i % len(cases)]}): {outcomes[i]} after 10 sweeps", flush=True)
    wins = sum(o in slab_env.SUCCESS for o in outcomes)
    recorder.finish()
    print(f"Grid summary: {wins}/{args.tables} succeeded -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
