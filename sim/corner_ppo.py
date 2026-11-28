"""Train and compare a G1 PPO actor on mirrored real-contact catches."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .corner_env import CornerEnv
from .reach_demo import model_directory


class PPO(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(features, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 6),
        )
        self.critic = nn.Sequential(
            nn.Linear(features + 3, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.actor[-1].weight, 0.05)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((6,), -0.45))

    def dist(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-2, 0).exp())

    def value(self, obs, aux):
        return self.critic(torch.cat([obs.flatten(1), aux], 1)).squeeze(-1)


def privileged(env):
    return torch.cat([env.cost[:, None], env.initial_catch.clamp(0, 20) * 0.1], 1)


def train(env, bank, net, args):
    rng = np.random.default_rng(args.seed)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    since = time.monotonic()
    for update in range(args.updates):
        ids = rng.integers(len(bank["qpos"]) // 2, size=env.n // 2)[
            :, None
        ] * 2 + np.arange(2)
        obs = env.reset(bank, ids.ravel(), args.seed * 10000 + update)
        records = []
        with torch.no_grad():
            for step in range(env.horizon):
                aux = privileged(env)
                dist = net.dist(obs)
                raw = dist.sample()
                value = net.value(obs, aux)
                nxt, reward = env.step(raw.tanh())
                records.append(
                    (obs, aux, raw, dist.log_prob(raw).sum(-1), reward, value)
                )
                obs = nxt
        ob, aux, raw, old_log, r, v = map(torch.stack, zip(*records))
        adv = torch.zeros_like(r)
        carry = torch.zeros_like(r[0])
        for step in reversed(range(env.horizon)):
            following = v[step + 1] if step + 1 < env.horizon else 0.0
            carry = r[step] + 0.995 * following - v[step] + 0.995 * 0.95 * carry
            adv[step] = carry
        ret = (adv + v).flatten()
        ob, aux, raw, old_log = [x.flatten(0, 1) for x in (ob, aux, raw, old_log)]
        # Exclude the compulsory withdrawal/hold from the policy objective.
        mask = (
            torch.arange(env.horizon, device=env.device) < env.move - 1
        ).repeat_interleave(env.n)
        adv = adv.flatten()
        adv = (adv - adv[mask].mean()) / adv[mask].std().clamp_min(1e-5)
        for _ in range(5):
            for ix in torch.randperm(len(adv), device=env.device).chunk(4):
                dist = net.dist(ob[ix])
                ratio = (dist.log_prob(raw[ix]).sum(-1) - old_log[ix]).exp()
                surr = torch.minimum(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix])
                loss = (
                    -surr[mask[ix]].mean()
                    + 0.5 * (net.value(ob[ix], aux[ix]) - ret[ix]).square().mean()
                )
                loss -= 0.002 * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        row = dict(
            update=update + 1,
            return_mean=float(r.sum(0).mean()),
            seated=int(env.hold_ok.sum()),
            worlds=env.n,
            elapsed_s=round(time.monotonic() - since, 2),
        )
        with (args.output / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        temp = args.output / "checkpoint.tmp"
        torch.save(
            dict(
                model=net.state_dict(),
                features=ob[0].numel(),
                seed=args.seed,
                update=update + 1,
                stroke=args.stroke,
                slab_model=env.slab_model,
            ),
            temp,
        )
        temp.replace(args.output / "checkpoint.pt")


def choose(mode, net, obs):
    if mode == "fixed":
        return torch.zeros((len(obs), 6), device=obs.device)
    if mode == "edge":
        edges = obs[:, -1, :25].reshape(-1, 5, 5)
        # More projection outside the short rail plus higher visible edge.
        score = (-edges[:, :, 0] + edges[:, :, 2]) * edges[:, :, 3]
        signal = (score[:, :2].mean(1) - score[:, -2:].mean(1)).tanh()
        return torch.stack(
            [
                0.4 * signal,
                0.7 * signal,
                -0.5 * signal,
                -0.4 * signal,
                0.7 * signal,
                0.5 * signal,
            ],
            1,
        )
    if mode == "swap":
        other = torch.arange(len(obs), device=obs.device) ^ 1
        obs = obs.clone()
        obs[:, :, :25] = obs[other, :, :25]
    return net.actor(obs).tanh()


@torch.no_grad()
def evaluate(env, bank, net, args):
    rows = []
    for start in range(0, len(bank["qpos"]), env.n):
        count = min(env.n, len(bank["qpos"]) - start)
        ids = np.arange(start, start + env.n) % len(bank["qpos"])
        for mode in args.modes:
            obs = env.reset(bank, ids, 27000 + start)
            # Save the first paired replay in native MuJoCo-compatible coordinates.
            frames = [env.d.qpos[:2].cpu().numpy().copy()] if start == 0 else []
            for step in range(env.horizon):
                obs, _ = env.step(choose(mode, net, obs))
                if start == 0:
                    frames.append(env.d.qpos[:2].cpu().numpy().copy())
            if frames:
                np.savez_compressed(
                    args.output / f"replay-{mode}.npz", qpos=np.asarray(frames), slab_model=env.slab_model, dt=0.1
                )
            w = env.contact_weight.cpu().numpy()
            xy = env.contact_sum.cpu().numpy()
            loads = env.initial_catch.cpu().numpy()
            for i in range(count):
                side = int(ids[i] % 2)
                record = dict(
                    mode=mode,
                    pair=int(ids[i] // 2),
                    side=["left", "right"][side],
                    catch_verified=bool(
                        loads[i, side] > 0.8
                        and loads[i, 1 - side] < 0.2 * loads[i, side]
                    ),
                    seated=bool(env.hold_ok[i]),
                    cost=float(env.cost[i]),
                )
                for hand, name in enumerate(["left", "right"]):
                    record[f"{name}_load_samples_N"] = float(w[i, hand])
                    for axis, k in enumerate("xyz"):
                        record[f"{name}_contact_{k}_m"] = (
                            float(xy[i, hand, axis] / w[i, hand])
                            if w[i, hand] > 0.1
                            else None
                        )
                        record[f"{name}_command_{k}_m"] = float(
                            env.action_sum[i, hand, axis] / env.move
                        )
                record["contact_y_m"] = (
                    float(xy[i, :, 1].sum() / w[i].sum()) if w[i].sum() > 0.1 else None
                )
                rows.append(record)
            print(
                "eval",
                mode,
                start,
                count,
                "seated",
                int(env.hold_ok[:count].sum()),
                flush=True,
            )
        temporary = args.output / "evaluation.tmp"
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(args.output / "evaluation.csv")
    print("Saved paired contact locations and checks to", args.output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--updates", type=int, default=30)
    p.add_argument("--stroke", choices=["sweep", "sweep-tuck"], default="sweep")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--train-bank", type=Path, default=Path(".build/corner-train.npz"))
    p.add_argument("--eval-bank", type=Path, default=Path(".build/corner-test.npz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Evaluate saved weights in a separate output directory.",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["policy", "fixed", "edge", "swap"],
        default=["policy", "fixed", "edge", "swap"],
    )
    args = p.parse_args()
    if args.worlds < 2 or args.worlds % 2 or args.updates < 1:
        p.error("Use an even number of worlds and at least one update.")
    args.eval_only = args.eval_only or args.checkpoint is not None
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.eval_only and (args.output / "checkpoint.pt").exists():
        p.error("Select a fresh output directory for training.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    test = np.load(args.eval_bank)
    bank = test if args.eval_only else np.load(args.train_bank)
    if not args.eval_only and int(bank["seed"]) == int(test["seed"]):
        p.error("Use independently generated train and evaluation banks.")
    slab_model = str(bank.get("slab_model", "legacy"))
    if slab_model != str(test.get("slab_model", "legacy")):
        p.error("Training and evaluation banks use different slab models.")
    env = CornerEnv(
        model_directory(args.model_dir), args.worlds, args.device, args.stroke, slab_model
    )
    first = env.reset(bank, np.arange(env.n) % len(bank["qpos"]), 0)
    net = PPO(first[0].numel()).to(args.device)
    if args.eval_only:
        checkpoint = torch.load(
            args.checkpoint or args.output / "checkpoint.pt",
            map_location=args.device,
            weights_only=True,
        )
        if checkpoint.get("stroke", "sweep") != args.stroke:
            p.error("Use the stroke used during training.")
        trained_on = checkpoint.get("slab_model", "legacy")
        if trained_on != slab_model:
            print(f"Material transfer evaluation: trained on {trained_on}, running on {slab_model}.", flush=True)
        net.load_state_dict(checkpoint["model"])
    else:
        train(env, bank, net, args)
    evaluate(env, test, net.eval(), args)


if __name__ == "__main__":
    main()
