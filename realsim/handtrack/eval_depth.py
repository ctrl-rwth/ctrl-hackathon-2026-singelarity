"""3D-lift sanity: (a) palm depth vs surrounding surface (ring around the hand) -> contact gap,
(b) FoundationStereo vs SGBM palm depth agreement, (c) box-frame palm height distribution.

    python handtrack/eval_depth.py booth_16 booth_21 ...
"""
import csv
import sys

import numpy as np

import hands
from stereo.depth_io import Recording


def ring_depth(dl, u, v, r_in, r_out, hand_m):
    H, W = dl.zimg.shape
    yy, xx = np.ogrid[:H, :W]
    d2 = (xx - u) ** 2 + (yy - v) ** 2
    m = (d2 >= r_in ** 2) & (d2 <= r_out ** 2) & ~hand_m
    z = dl.zimg[m]
    z = z[z > 0]
    return float(np.median(z)) if len(z) > 20 else None


def main(recs):
    allgap, alldiff = [], []
    for rn in recs:
        rows = [r for r in csv.DictReader(open(hands.HERE / rn / "hands.csv"))]
        rdir = hands.detect_raw.find_rec(rn)
        fs, sg = Recording(rdir, "fs_23-51-11_hiera"), Recording(rdir, "sgbm")
        gaps, diffs, zb = [], [], []
        cache = {}
        for r in rows:
            if not r["source"].startswith("hand") or r["z_cam"] == "":
                continue
            st = r["stem"]
            if st not in cache:
                cache[st] = (hands.DepthLookup([fs], st), hands.DepthLookup([sg], st))
            dfs, dsg = cache[st]
            u, v = float(r["u"]), float(r["v"])
            span = 40.0
            m = np.zeros(dfs.zimg.shape, bool)
            yy, xx = np.ogrid[:m.shape[0], :m.shape[1]]
            m = (xx - u) ** 2 + (yy - v) ** 2 <= (0.5 * span) ** 2
            zf, _, _ = dfs.palm_depth(m)
            if dsg.ok:
                zs, _, _ = dsg.palm_depth(m)
                if zf and zs:
                    diffs.append((zs - zf) * 1000)
            if r["frame3d"] == "box":
                zb.append(float(r["z"]))
            # contact gap: ring 1.6..2.6 x span (outside the hand), only for hands low over the slab
            if r["frame3d"] == "box" and float(r["z"]) < 0.06 and zf:
                rz = ring_depth(dfs, u, v, 1.6 * span, 2.6 * span, m)
                if rz:
                    gaps.append((rz - zf) * 1000)
        g, d = np.array(gaps), np.array(diffs)
        allgap += gaps
        alldiff += diffs
        print(f"{rn}: hand rows {len(zb)}, box z p10/50/90 {np.percentile(zb, [10, 50, 90]).round(3) if zb else '-'}"
              f" | ring-palm gap (mm, low hands) n={len(g)} median {np.median(g) if len(g) else 0:.0f} "
              f"IQR {np.subtract(*np.percentile(g, [75, 25])) if len(g) else 0:.0f}"
              f" | SGBM-FS palm depth diff n={len(d)} median {np.median(d) if len(d) else 0:.0f} "
              f"MAD {np.median(np.abs(d - np.median(d))) if len(d) else 0:.0f} mm")
    g, d = np.array(allgap), np.array(alldiff)
    print(f"ALL ring-palm gap median {np.median(g):.0f} mm IQR {np.subtract(*np.percentile(g, [75, 25])):.0f}; "
          f"SGBM-FS median {np.median(d):.0f} MAD {np.median(np.abs(d - np.median(d))):.0f} mm n={len(d)}")


if __name__ == "__main__":
    main(sys.argv[1:])
