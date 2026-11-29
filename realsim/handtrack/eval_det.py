"""Detector comparison from cached raw.json: per side, fraction of valid frames (person found, not
overexposed) with (a) pose wrist visible>0.3, (b) full-frame HandLandmarker hand attached, (c) crop hand
attached, (d) crop or full; plus pose L/R handedness agreement and robot/extra-person counts.

    python handtrack/eval_det.py booth_16 booth_21 ...
"""
import json
import sys

import numpy as np

import hands


def main(recs):
    tot = {}
    for rn in recs:
        raw = json.loads((hands.HERE / rn / "raw.json").read_text())
        n = 0
        c = {k: {"L": 0, "R": 0} for k in ("pose", "full", "crop", "both")}
        extra = robot = 0
        prev = None
        for fr in raw["frames"]:
            if fr["mean"] > hands.OVEREXPOSED_MEAN:
                continue
            for lm in fr["poses"]:
                ps = hands.pose_summary(np.asarray(lm), 1280, 960)
                robot += hands.is_robot(ps, 1280)
            pi = hands.pick_person(fr["poses"], 1280, 960, prev)
            if pi is None:
                continue
            extra += len(fr["poses"]) > 1
            lm = np.asarray(fr["poses"][pi])
            prev = hands.pose_summary(lm, 1280, 960)["torso"]
            n += 1
            only_full = dict(fr, hands_crop=[])
            only_crop = dict(fr, hands_full=[])
            af, ac, ab = (hands.attach_hands(x, pi, lm) for x in (only_full, only_crop, fr))
            for s, ix in hands.POSE_IDX.items():
                c["pose"][s] += lm[ix["wr"], 2] > 0.3
                c["full"][s] += s in af
                c["crop"][s] += s in ac
                c["both"][s] += s in ab
        if n == 0:
            print(f"{rn:9s} valid=0/{len(raw['frames'])} (no person found)"); continue
        line = " ".join(f"{k}:L{c[k]['L'] / n:.2f}/R{c[k]['R'] / n:.2f}" for k in c)
        print(f"{rn:9s} valid={n:3d}/{len(raw['frames'])} {line} multi-pose={extra} robot-poses={robot}")
        for k in c:
            for s in "LR":
                tot.setdefault((k, s), []).append(c[k][s] / n)
    print("MEAN", " ".join(f"{k}{s}:{np.mean(v):.2f}" for (k, s), v in tot.items()))


if __name__ == "__main__":
    main(sys.argv[1:])
