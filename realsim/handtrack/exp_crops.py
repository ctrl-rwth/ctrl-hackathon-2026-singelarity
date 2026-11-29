"""Experiment: recover missed hands with crop variants (scale, rotation, CLAHE). Counts recoveries per variant
on frames where the pose wrist exists (vis>0.3) but no hand was attached.

    python handtrack/exp_crops.py booth_10 booth_12 ...
"""
import json
import sys

import cv2
import numpy as np

import detect_raw
import hands


def crop_variant(img, c, half, rot, clahe, S=384):
    pad = 600
    P = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    x0, y0 = int(c[0] - half), int(c[1] - half)
    cr = P[y0 + pad:y0 + pad + int(2 * half), x0 + pad:x0 + pad + int(2 * half)]
    cr = cv2.resize(cr, (S, S), interpolation=cv2.INTER_CUBIC)
    if clahe:
        lab = cv2.cvtColor(cr, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[..., 0])
        cr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if rot:
        cr = cv2.rotate(cr, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
    return cr, (x0, y0, 2 * half / S)


def unrot(pts, rot, S=384):
    x, y = pts[:, 0], pts[:, 1]
    if rot == 90:
        return np.stack([y, S - x], 1)
    if rot == 180:
        return np.stack([S - x, S - y], 1)
    if rot == 270:
        return np.stack([S - y, x], 1)
    return pts


def main(recs):
    hand = detect_raw.mk_hand(2)
    variants = [(s, r, c) for s in (0.6, 0.9, 1.4) for r in (0, 90, 180, 270) for c in (0, 1)]
    wins = {v: 0 for v in variants}
    tot = rec_any = 0
    for rn in recs:
        raw = json.loads((hands.HERE / rn / "raw.json").read_text())
        d = detect_raw.find_rec(rn)
        prev = None
        for fr in raw["frames"]:
            if fr["mean"] > hands.OVEREXPOSED_MEAN:
                continue
            pi = hands.pick_person(fr["poses"], 1280, 960, prev)
            if pi is None:
                continue
            lm = np.asarray(fr["poses"][pi])
            prev = hands.pose_summary(lm, 1280, 960)["torso"]
            att = hands.attach_hands(fr, pi, lm)
            img = None
            for side, ix in hands.POSE_IDX.items():
                if side in att or lm[ix["wr"], 2] < 0.3:
                    continue
                tot += 1
                img = cv2.imread(str(d / "rgb" / f"{fr['stem']}.jpg")) if img is None else img
                wr = lm[ix["wr"], :2]
                c = wr + 0.4 * (lm[ix["ix"], :2] - wr)
                fa = max(30.0, np.linalg.norm(wr - lm[ix["el"], :2]))
                got = False
                for v in variants:
                    s, r, cl = v
                    cr, (x0, y0, sc) = crop_variant(img, c, max(50, s * fa), r, cl)
                    res = hand.detect(detect_raw.mpimg(cr))
                    for hl in res.hand_landmarks:
                        p = unrot(np.array([[q.x * 384, q.y * 384] for q in hl]), r)
                        p = p * sc + [x0, y0]
                        if np.linalg.norm(p[0] - wr) < 0.7 * fa:
                            wins[v] += 1
                            got = True
                            break
                rec_any += got
    print(f"missed (pose wrist vis>0.3, no hand): {tot}; recovered by any variant: {rec_any}")
    for v, n in sorted(wins.items(), key=lambda x: -x[1])[:12]:
        print("scale %.1f rot %3d clahe %d -> %d" % (*v, n))


if __name__ == "__main__":
    main(sys.argv[1:])
