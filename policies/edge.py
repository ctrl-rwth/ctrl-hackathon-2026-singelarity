"""Replay a finite-horizon action-value policy for bimanual insulation seating."""

import json
from math import dist
from pathlib import Path

CHECKPOINT = Path(__file__).with_name("edge.json")
# start x, end x, contact z, wrist pitch, press z, return x shift, hold ticks.
# World metres and radians for the level, short-edge fixture.
STROKES = {
    "near_tuck": (-.68, -.54, .91, 1.15, .805, -.06, 120),
    "short_press": (-.645, -.62, .895, -.55, .803, 0., 100),
    "outer_tuck": (-.70, -.55, .895, 1.0, .80, -.045, 100),
    "inner_press": (-.625, -.585, .885, -.40, .794, -.01, 100),
}
HORIZON = 3


def features(edge):
    # Give 10 mm of overhang about as much weight as 30 mm of raised height.
    return (edge[0] / 10., edge[1] / 30.)


def estimate(rows, state, action, level):
    candidates = [(dist(features(state), features(row["state"])), row["q"][level])
                  for row in rows if row["action"] == action]
    neighbors = sorted(candidates)[:3]
    weights = [1 / (.05 + distance) ** 2 for distance, _ in neighbors]
    return sum(w * value for w, (_, value) in zip(weights, neighbors)) / sum(weights)


def choose(rows, state, remaining):
    if not 1 <= remaining <= HORIZON:
        raise ValueError("remaining must be between 1 and 3")
    return max(STROKES, key=lambda action: estimate(rows, state, action, remaining - 1))


def fit(transitions):
    rows = [dict(row, q=[row["reward"]]) for row in transitions]
    for level in range(1, HORIZON):
        for row in rows:
            future = 0 if row["seated"] else max(
                estimate(rows, row["next_state"], action, level - 1) for action in STROKES
            )
            row["q"].append(row["reward"] + .90 * future)
    return rows


def load(path=CHECKPOINT):
    checkpoint = json.loads(Path(path).read_text())
    if checkpoint["strokes"] != {k: list(v) for k, v in STROKES.items()} or checkpoint["horizon"] != HORIZON:
        raise ValueError("Stroke definitions differ from the checkpoint")
    return checkpoint["transitions"]
