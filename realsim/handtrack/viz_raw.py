"""Contact sheet of raw detections: python handtrack/viz_raw.py booth_16 [out.jpg] [every]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from detect_raw import ROOT, find_rec

POSE_E = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (15, 19), (16, 20),
          (23, 25), (24, 26), (25, 27), (26, 28)]
HAND_E = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
          (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw(img, fr):
    for pi, lm in enumerate(fr["poses"]):
        lm = np.array(lm)
        col = [(0, 255, 255), (255, 0, 255), (255, 255, 0)][pi % 3]
        for a, b in POSE_E:
            cv2.line(img, tuple(lm[a, :2].astype(int)), tuple(lm[b, :2].astype(int)), col, 3)
        cv2.circle(img, tuple(lm[15, :2].astype(int)), 10, (0, 0, 255), -1)  # L wrist red
        cv2.circle(img, tuple(lm[16, :2].astype(int)), 10, (255, 0, 0), -1)  # R wrist blue
    for c in fr["hands_crop"]:
        x0, y0, x1, y1 = c["box"]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255) if c["side"] == "L" else (255, 0, 0), 2)
        for h in c["hands"]:
            lm = np.array(h["lm"]).astype(int)
            for a, b in HAND_E:
                cv2.line(img, tuple(lm[a]), tuple(lm[b]), (0, 255, 0), 2)
    for h in fr["hands_full"]:
        lm = np.array(h["lm"]).astype(int)
        for a, b in HAND_E:
            cv2.line(img, tuple(lm[a]), tuple(lm[b]), (255, 255, 255), 1)
    cv2.putText(img, fr["stem"], (20, 60), 0, 2, (0, 0, 255), 4)
    return img


if __name__ == "__main__":
    rec = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / rec / "raw_sheet.jpg")
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    d = find_rec(rec)
    raw = json.loads((ROOT / rec / "raw.json").read_text())
    tiles = []
    for fr in raw["frames"][::every]:
        img = draw(cv2.imread(str(d / "rgb" / f"{fr['stem']}.jpg")), fr)
        tiles.append(cv2.resize(img, (480, 360)))
    n = 4
    while len(tiles) % n:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + n]) for i in range(0, len(tiles), n)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(out)
