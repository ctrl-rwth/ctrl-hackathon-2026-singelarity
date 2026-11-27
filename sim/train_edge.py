"""Train and evaluate an observed-edge, two-hand policy using mjlab rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from policies.edge import CHECKPOINT, HORIZON, STROKES, choose, fit, load
from .mjlab_edge import MjlabRaisedEdge
from .raised_edge import SETTLE, build, model_directory

TRAIN_OFFSETS = (10, 25, 40)
TEST_OFFSETS = (15, 30, 36)


class PolicyScene(MjlabRaisedEdge):
    def __init__(self, model, device, offset, decision):
        self.decision = decision
        super().__init__(model, "wait", offset, device)
        self.paths = {name: self.tuck_path(*args) for name, args in STROKES.items()}

    def reset(self):
        super().reset()
        self.transitions = []
        self.action_name = None

    def report(self):
        if self.failure:
            raise RuntimeError(self.failure)
        passed = bool(self.transitions and self.transitions[-1]["seated"])
        print(f"Learned strokes: {[r['action'] for r in self.transitions]} | "
              f"post-release heights {self.heights} mm | {'SEATED' if passed else 'UNSEATED'}", flush=True)
        return passed

    def step(self):
        super().step()
        if self.failure or self.tick < SETTLE:
            return
        if self.done:
            end = self.edge_mm().tolist()
            loaded = self.loaded_ticks - self.loaded_before
            seated = self.seated_ticks == 100 and self.loaded_ticks >= 10
            progress = (self.state[1] - end[1] + self.state[0] - end[0]) / 120.
            reward = float(np.clip(progress, -1., 1.)) + 2. * seated - .08 - .10 * (loaded < 10)
            self.transitions.append(dict(state=self.state, action=self.action_name, next_state=end,
                                         reward=reward, seated=seated, loaded_ticks=loaded))
            if seated or len(self.transitions) == HORIZON:
                return
            self.done = False
        elif self.tick != SETTLE:
            return
        self.state = self.edge_mm().tolist()
        self.action_name = self.decision(self.state, len(self.transitions))
        self.retry_path = self.paths[self.action_name]
        self.retry_start = self.tick
        self.release_tick = self.tick + len(self.retry_path)
        self.loaded_before = self.loaded_ticks
        self.seated_ticks = 0


def run(scene):
    while not scene.done and not scene.failure:
        scene.step()
    if scene.failure:
        raise RuntimeError(scene.failure)


def collect(job):
    offset, directory, device = job
    # Each stroke is tried first at each start. Later strokes alternate to sample retries.
    names = list(STROKES)

    def explore(_state, index):
        return names[(trial + index * (1 if offset == 25 else 3)) % len(names)]

    trial = 0
    scene = PolicyScene(build(model_directory(directory)), device, offset, explore)
    samples = []
    for trial in range(len(names)):
        scene.reset()
        run(scene)
        samples.extend(dict(offset_mm=offset, trial=trial, **row) for row in scene.transitions)
        print(f"train {offset} mm, rollout {trial + 1}: "
              f"{[r['action'] for r in scene.transitions]}, height {scene.heights[-1]} mm, "
              f"seated={scene.transitions[-1]['seated']}", flush=True)
    return samples


def learned_result(scene):
    return dict(actions=[r["action"] for r in scene.transitions],
                learned_seated=scene.transitions[-1]["seated"], learned_heights_mm=scene.heights)


def scripted_result(model, offset, device):
    scene = MjlabRaisedEdge(model, "recover", offset, device)
    run(scene)
    return dict(scripted_seated=scene.seated_ticks == 100 and scene.loaded_ticks >= 10,
                scripted_heights_mm=scene.heights)


def evaluate(job):
    offset, directory, device, rows = job
    model = build(model_directory(directory))
    scene = PolicyScene(model, device, offset, lambda state, index: choose(rows, state, HORIZON - index))
    run(scene)
    result = learned_result(scene)
    del scene
    return dict(offset_mm=offset, **result, **scripted_result(model, offset, device))


def jobs(func, inputs, workers):
    if workers == 1:
        return [func(job) for job in inputs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(func, inputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "watch"))
    parser.add_argument("--model-dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--offset-mm", type=int, choices=range(10, 41), default=30)
    args = parser.parse_args()
    if args.workers < 1 or (args.device != "cpu" and args.workers != 1):
        parser.error("Use positive CPU worker counts or one worker on GPU.")
    if args.command == "train":
        batches = jobs(collect, [(o, args.model_dir, args.device) for o in TRAIN_OFFSETS], args.workers)
        rows = fit([row for batch in batches for row in batch])
        data = dict(strokes=STROKES, horizon=HORIZON, train_offsets_mm=TRAIN_OFFSETS, transitions=rows)
        serialized = json.dumps(data, indent=2, allow_nan=False) + "\n"
        with NamedTemporaryFile("w", dir=args.checkpoint.parent, delete=False) as tmp:
            tmp.write(serialized)
        Path(tmp.name).replace(args.checkpoint)
        print(f"Saved {len(rows)} mjlab transitions to {args.checkpoint}")
    else:
        rows = load(args.checkpoint)
        if args.command == "watch":
            from .g1_scene import run_demo
            scene = PolicyScene(build(model_directory(args.model_dir)), args.device, args.offset_mm,
                                lambda state, i: choose(rows, state, HORIZON - i))
            return run_demo(scene, False, 30., "Learned two-hand policy (mjlab)",
                            (-.40, .53, .84), (1.65, 158, -30))
        results = jobs(evaluate, [(o, args.model_dir, args.device, rows) for o in TEST_OFFSETS], args.workers)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
