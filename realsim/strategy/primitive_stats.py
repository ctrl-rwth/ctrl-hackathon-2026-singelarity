"""Aggregate the segmented human demos (realsim/strategy/<rec>.json) into per-primitive parameter statistics.

    .venv/bin/python realsim/strategy/primitive_stats.py          # prints tables, writes primitives.md + primitives.json

Box frame (cm): x along the tray, y = across, away from the person, z up (0 = rim top).
Slab centre is (along, across); slab is 121 x 51.75 cm, so its near edge is at across - 25.9 and far edge at across + 25.9.
For each hand on the slab we report where it touched relative to the slab: `rel_far` = hand y - far edge
(negative = on top, inside the far edge), `rel_along` = hand x - slab centre along.
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = 51.75
SKIP = {"none", "free", "carry"}


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summ(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    return f"{st.median(xs):6.1f} [{q(xs, .25):5.1f}, {q(xs, .75):5.1f}] n={len(xs)}"


def main():
    rows = defaultdict(list)
    seqs = {}
    for f in sorted(HERE.glob("*.json")):
        if f.name == "primitives.json":
            continue
        d = json.loads(f.read_text())
        seqs[d["recording"]] = d["sequence"]
        for p in d["phases"]:
            if p["label"] in SKIP or not p["slab_start"] or not p["slab_end"]:
                continue
            s0, s1 = p["slab_start"], p["slab_end"]
            hands = p["hands_on"]
            r = {"rec": d["recording"], "label": p["label"], "dur": p["t1"] - p["t0"], "n_hands": len(hands),
                 "span": p["hand_span_cm"] or None,
                 "d_across": s1["across_cm"] - s0["across_cm"], "d_along": s1["along_cm"] - s0["along_cm"],
                 "d_yaw": s1["yaw_deg"] - s0["yaw_deg"], "d_top": s1["top_mean_cm"] - s0["top_mean_cm"],
                 "start_across": s0["across_cm"], "start_yaw": s0["yaw_deg"]}
            near0 = s0["across_cm"] - W / 2
            r["rel_near"] = [v["y0"] - near0 for v in p["hand_pos_cm"].values()]
            r["rel_along"] = [v["x"] - s0["along_cm"] for v in p["hand_pos_cm"].values()]
            r["hand_dy"] = [v["y1"] - v["y0"] for v in p["hand_pos_cm"].values()]
            if p["label"] in ("pull", "push") and abs(r["d_across"]) < 3:
                continue  # no real slab motion: tracking blip
            if p["label"] == "rotate" and abs(r["d_yaw"]) < 3:
                continue
            rows[p["label"]].append(r)

    out, md = {}, ["# Motion primitives from the human demos", "",
                   f"{len(seqs)} recordings segmented with `segment.py`; stats are median [IQR] n. cm, s, deg. "
                   "rel_near: hand y at contact minus the slab near (person-side) edge (positive = on top, inside). "
                   "Hand dy < 0 = moving towards the person.", ""]
    for lab in sorted(rows, key=lambda k: -len(rows[k])):
        rs = rows[lab]
        flat = lambda k: [x for r in rs for x in r[k]]
        stats = {
            "count": len(rs), "recordings": len({r["rec"] for r in rs}),
            "two_hand_frac": round(sum(r["n_hands"] == 2 for r in rs) / len(rs), 2),
            "duration_s": summ([r["dur"] for r in rs]), "hand_span": summ([r["span"] for r in rs]),
            "hand_rel_near_edge": summ(flat("rel_near")), "hand_rel_along": summ(flat("rel_along")),
            "hand_dy": summ(flat("hand_dy")),
            "slab_d_across": summ([r["d_across"] for r in rs]), "slab_d_along": summ([r["d_along"] for r in rs]),
            "slab_d_yaw": summ([r["d_yaw"] for r in rs]), "slab_d_top": summ([r["d_top"] for r in rs]),
            "start_across": summ([r["start_across"] for r in rs]), "start_yaw": summ([r["start_yaw"] for r in rs]),
        }
        out[lab] = stats
        md += [f"## {lab}  ({stats['count']} phases in {stats['recordings']} demos, two-handed {stats['two_hand_frac']:.0%})",
               "```"] + [f"{k:18s} {v}" for k, v in stats.items() if k not in ("count", "recordings", "two_hand_frac")] + ["```", ""]
    md += ["## Sequences", "```"] + [f"{k:9s} {' > '.join(v)}" for k, v in seqs.items()] + ["```"]
    (HERE / "primitives.json").write_text(json.dumps({"stats": out, "sequences": seqs}, indent=1))
    (HERE / "primitives.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
