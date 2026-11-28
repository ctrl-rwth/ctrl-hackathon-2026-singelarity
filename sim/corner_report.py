"""Summarize paired held-out corner rollouts and draw their contact locations."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def paired(rows, field):
    catches = {
        side: {int(r["pair"]): r for r in rows if r["side"] == side}
        for side in ("left", "right")
    }
    pairs = sorted(catches["left"].keys() & catches["right"].keys())
    return np.array(
        [
            [float(catches[s][p][field]) for s in ("left", "right")]
            for p in pairs
            if all(catches[s][p][field] for s in ("left", "right"))
        ]
    ).reshape(-1, 2)


def interval(differences):
    if not len(differences):
        return (np.nan,) * 3
    samples = np.random.default_rng(3).choice(
        differences, (5000, len(differences)), replace=True
    )
    return differences.mean(), *np.quantile(samples.mean(axis=1), [0.025, 0.975])


def summarize(directory):
    with (directory / "evaluation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), constrained_layout=True)
    for mode in modes:
        all_mode = [r for r in rows if r["mode"] == mode]
        good = [r for r in all_mode if r["catch_verified"] == "True"]
        group = [
            sum(r["seated"] == "True" for r in good if r["side"] == s)
            for s in ("left", "right")
        ]
        by_side = [sum(r["side"] == s for r in good) for s in ("left", "right")]
        print(f"{mode}: verified {by_side}, seated {group}")
        for key in (
            "contact_y_m",
            "left_contact_y_m",
            "right_contact_y_m",
            "left_command_y_m",
            "right_command_y_m",
        ):
            p = paired(good, key) * 1000
            result = interval(p[:, 0] - p[:, 1])
            print(
                f"  {key} | pairs {len(p)} | left catch minus right catch (mm), mean and 95% paired bootstrap CI: "
                + ", ".join(f"{x:.2f}" for x in result)
            )
        ix = modes.index(mode)
        p = paired(good, "contact_y_m") * 1000
        if len(p):
            diffs = p[:, 0] - p[:, 1]
            axes[0].scatter(
                np.full(len(p), ix) + np.linspace(-0.12, 0.12, len(p)),
                diffs,
                alpha=0.4,
                s=14,
                color="#39778a",
            )
            mean, lo, hi = interval(diffs)
            axes[0].errorbar(
                ix,
                mean,
                yerr=[[mean - lo], [hi - mean]],
                fmt="o",
                color="black",
                capsize=4,
            )
        for j, (side, color) in enumerate(
            zip(("Left", "Right"), ("#457987", "#bc7742"))
        ):
            commands = paired(good, side.lower() + "_command_y_m") * 1000
            if len(commands):
                mean, lo, hi = interval(commands[:, 0] - commands[:, 1])
                axes[1].errorbar(
                    ix + (j - 0.5) * 0.22,
                    mean,
                    yerr=[[mean - lo], [hi - mean]],
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=side if ix == 0 else None,
                )
            if by_side[j]:
                axes[2].bar(
                    ix + (j - 0.5) * 0.34,
                    group[j] / by_side[j],
                    0.32,
                    color=color,
                    label=side if ix == 0 else None,
                )
                axes[2].text(
                    ix + (j - 0.5) * 0.34,
                    group[j] / by_side[j] + 0.025,
                    f"{group[j]}/{by_side[j]}",
                    ha="center",
                    fontsize=8,
                    rotation=35,
                )
    axes[0].axhline(0, color="#888", lw=1)
    axes[0].set(
        ylabel="Left-catch minus right-catch contact centre (mm)",
        title="Change in lateral push location",
    )
    axes[1].axhline(0, color="#888", lw=1)
    axes[1].set(
        ylabel="Left catch minus right catch (mm)", title="Commanded palm offsets"
    )
    axes[1].legend(title="Hand")
    axes[2].set(
        ylabel="Fraction seated after release",
        ylim=(0, 1.18),
        title="Hands-off seating by caught corner",
    )
    axes[2].legend(title="Caught corner")
    for ax in axes:
        ax.set_xticks(
            range(len(modes)),
            [
                {
                    "policy": "PPO",
                    "fixed": "Fixed",
                    "edge": "Edge rule",
                    "swap": "Swap vision",
                }[m]
                for m in modes
            ],
        )
        ax.spines[["top", "right"]].set_visible(False)
    # Difference of within-pair contrasts removes the passive mechanical shift
    # present even for a fixed stroke. Match by pair ID across controllers.
    for other in ("fixed", "swap"):
        for field in ("contact_y_m", "left_command_y_m", "right_command_y_m"):
            lookup = {
                (r["mode"], r["pair"], r["side"]): float(r[field]) * 1000
                for r in rows
                if r["catch_verified"] == "True" and r[field]
            }
            effect = []
            for pid in sorted({r["pair"] for r in rows}):
                keys = [
                    (m, pid, s) for m in ("policy", other) for s in ("left", "right")
                ]
                if all(k in lookup for k in keys):
                    a, b, c, d = (lookup[k] for k in keys)
                    effect.append((a - b) - (c - d))
            estimate = ", ".join(f"{x:.2f}" for x in interval(np.array(effect)))
            print(
                f"policy vs {other}, {field}, {len(effect)} complete pairs, "
                f"difference in paired contrast (mm): {estimate}"
            )
    # The independent sampling unit is the starting geometry (one left/right pair).
    outcomes = {
        (r["mode"], r["pair"], r["side"]): float(r["seated"] == "True")
        for r in rows
        if r["catch_verified"] == "True"
    }
    for other in ("fixed", "edge", "swap"):
        diff = []
        for pid in {r["pair"] for r in rows}:
            keys = [
                (m, pid, side) for m in ("policy", other) for side in ("left", "right")
            ]
            if all(k in outcomes for k in keys):
                left, right, left_control, right_control = (outcomes[k] for k in keys)
                diff.append(50 * (left + right - left_control - right_control))
        result = ", ".join(f"{x:.1f}" for x in interval(np.asarray(sorted(diff))))
        print(
            f"policy vs {other}, seating improvement and 95% paired bootstrap CI (percentage points): {result}"
        )
    fig.savefig(directory / "paired-contacts.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    summarize(p.parse_args().directory)
