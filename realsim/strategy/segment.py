"""Segment a human demo into manipulation phases from hand tracks + slab tracks (both in box frame).

Inputs:  realsim/handtrack/<rec>/hands.csv   (palm x,y,z in box frame, per hand L/R)
         realsim/track/<rec>/slab_track.csv  (slab along/across/yaw/top/edges/seated per frame)
Output:  realsim/strategy/<rec>.json + a printed phase table; `--all` writes realsim/strategy/summary.md

Box frame: x along the near long side (0..1.31 m), y away from the person's side (0..0.6175), z up, 0 = rim top.
Seated slab: along 65.5 cm, across 30.9 cm (cavity centre), top ~0.

Per frame each hand is "on" the slab when its palm is inside the slab's top-view rectangle (+3 cm) and within
6 cm above the slab's top surface there. A phase label comes from what the slab does while hands are on it:
  pull / push : slab moves >= 1.5 cm/frame-window across, towards / away from the person
  slide       : slab moves along the tray
  rotate      : |d yaw| >= 2 deg over the window
  press       : hands on, slab top drops (or slab already in and hands still)
  sweep       : hands on and moving > 4 cm, slab (nearly) still and near seated
  carry       : slab not over the box (no slab track) while hands hold it
  hold        : hands on, nothing moves
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEAT_ALONG, SEAT_ACROSS = 65.5, 30.9
L, W = 121.0, 51.75  # slab cm


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load(rec: str):
    hands = {}
    for r in csv.DictReader(open(ROOT / "handtrack" / rec / "hands.csv")):
        if r.get("frame3d") != "box" or not r["x"]:
            continue
        src = r["source"]
        if "suspect" in src or "rejected" in src:
            continue
        hands.setdefault(int(r["frame"]), {})[r["hand"]] = {
            "t": float(r["t_s"]), "x": float(r["x"]) * 100, "y": float(r["y"]) * 100, "z": float(r["z"]) * 100,
            "good": src.startswith("hand"), "nz": _f(r.get("nz"))}
    slab = {}
    sp = ROOT / "track" / rec / "slab_track.csv"
    if sp.exists():
        for r in csv.DictReader(open(sp)):
            if _f(r.get("across_cm")) is None or (_f(r.get("confidence")) or 0) < 0.3:
                continue
            slab[int(r["frame"])] = {k: _f(r[k]) for k in ("t_s", "along_cm", "across_cm", "yaw_deg", "top_mean_cm",
                                                         "near_edge_cm", "far_edge_cm", "covered_frac")}
            slab[int(r["frame"])]["seated"] = r.get("seated") in ("1", "True", "true")
    return hands, slab


def on_slab(h, s) -> bool:
    if s is None:
        return False
    dx, dy = h["x"] - s["along_cm"], h["y"] - s["across_cm"]
    c, sn = math.cos(math.radians(s["yaw_deg"] or 0)), math.sin(math.radians(s["yaw_deg"] or 0))
    u, v = c * dx + sn * dy, -sn * dx + c * dy
    if abs(u) > L / 2 + 3 or abs(v) > W / 2 + 3:
        return False
    top = s["top_mean_cm"] if s["top_mean_cm"] is not None else 0.0
    # palm reads at the back of the hand: up to ~6 cm above the surface counts as touching
    return -4.0 <= h["z"] - top <= 6.0


def label_frames(hands, slab, win=2):
    frames = sorted(set(hands) | set(slab))
    out = []
    for i, f in enumerate(frames):
        s, hs = slab.get(f), hands.get(f, {})
        t = (s or next(iter(hs.values()), {})).get("t_s") if s else next(iter(hs.values()))["t"]
        on = {k: on_slab(v, s) for k, v in hs.items()}
        # slab and hand motion over a +-win window
        fa, fb = frames[max(0, i - win)], frames[min(len(frames) - 1, i + win)]
        sa, sb = slab.get(fa), slab.get(fb)
        d = {}
        if sa and sb:
            d = {"across": sb["across_cm"] - sa["across_cm"], "along": sb["along_cm"] - sa["along_cm"],
                 "yaw": (sb["yaw_deg"] or 0) - (sa["yaw_deg"] or 0),
                 "top": (sb["top_mean_cm"] or 0) - (sa["top_mean_cm"] or 0)}
        hm = {}
        for k in on:
            ha, hb = hands.get(fa, {}).get(k), hands.get(fb, {}).get(k)
            if ha and hb:
                hm[k] = (hb["x"] - ha["x"], hb["y"] - ha["y"])
        n_on = sum(on.values())
        if s is None:
            lab = "carry" if hs else "none"
        elif n_on == 0:
            lab = "free"
        elif d and d["across"] <= -3.0:
            lab = "pull"
        elif d and d["across"] >= 3.0:
            lab = "push"
        elif d and abs(d["yaw"]) >= 4.0:
            lab = "rotate"
        elif d and abs(d["along"]) >= 3.0 and not s["seated"]:
            lab = "slide"
        elif d and d["top"] <= -1.5:
            lab = "press"
        elif any(math.hypot(*hm[k]) > 8.0 for k in hm if on.get(k)):
            lab = "sweep"
        else:
            lab = "hold" if not (s["top_mean_cm"] is not None and s["top_mean_cm"] < 2.0) else "press"
        out.append({"frame": f, "t": round(t, 2), "label": lab, "on": [k for k, v in on.items() if v],
                    "hands": {k: {kk: round(vv, 1) for kk, vv in v.items() if isinstance(vv, float)} for k, v in hs.items()},
                    "slab": s, "d": {k: round(v, 1) for k, v in d.items()}})
    return out


def phases(frames, min_len=2):
    segs = []
    for fr in frames:
        if segs and segs[-1]["label"] == fr["label"]:
            segs[-1]["frames"].append(fr)
        else:
            segs.append({"label": fr["label"], "frames": [fr]})
    # absorb 1-frame blips into the neighbour
    merged = []
    for sg in segs:
        if merged and len(sg["frames"]) < min_len and sg["label"] not in ("pull", "rotate"):
            merged[-1]["frames"] += sg["frames"]
        elif merged and merged[-1]["label"] == sg["label"]:
            merged[-1]["frames"] += sg["frames"]
        else:
            merged.append(sg)
    out = []
    for sg in merged:
        fs = sg["frames"]
        a, b = fs[0].get("slab"), fs[-1].get("slab")
        hands_on = sorted({h for f in fs for h in f["on"]})
        pos = {}
        for h in ("L", "R"):
            pts = [f["hands"][h] for f in fs if h in f["on"] and h in f["hands"]]
            if pts:
                pos[h] = {"x": round(sum(p["x"] for p in pts) / len(pts)), "y0": round(pts[0]["y"]),
                          "y1": round(pts[-1]["y"]), "dx": round(pts[-1]["x"] - pts[0]["x"])}
        span = None
        if "L" in pos and "R" in pos:
            span = abs(pos["L"]["x"] - pos["R"]["x"])
        out.append({"label": sg["label"], "t0": fs[0]["t"], "t1": fs[-1]["t"], "hands_on": hands_on, "hand_pos_cm": pos,
                    "hand_span_cm": span,
                    "slab_start": {k: a[k] for k in ("along_cm", "across_cm", "yaw_deg", "top_mean_cm")} if a else None,
                    "slab_end": {k: b[k] for k in ("along_cm", "across_cm", "yaw_deg", "top_mean_cm", "seated")} if b else None})
    return out


def describe(rec, ph) -> list[str]:
    lines = []
    for p in ph:
        if p["label"] in ("none", "free") and p["t1"] - p["t0"] < 1.0:
            continue
        s0, s1 = p["slab_start"], p["slab_end"]
        sl = ""
        if s0 and s1:
            sl = (f"slab across {s0['across_cm']:.0f}->{s1['across_cm']:.0f}, along {s0['along_cm']:.0f}->{s1['along_cm']:.0f}, "
                  f"yaw {s0['yaw_deg']:.0f}->{s1['yaw_deg']:.0f}, top {s0['top_mean_cm']:.1f}->{s1['top_mean_cm']:.1f}"
                  + (" SEATED" if s1.get("seated") else ""))
        hp = "; ".join(f"{h} at x{v['x']} y{v['y0']}->{v['y1']}" for h, v in p["hand_pos_cm"].items())
        span = f", span {p['hand_span_cm']} cm" if p["hand_span_cm"] else ""
        lines.append(f"{p['t0']:5.1f}-{p['t1']:5.1f}s  {p['label']:6s} hands {''.join(p['hands_on']) or '-':2s}{span}  {hp}  | {sl}")
    return lines


def run(rec: str, quiet=False) -> dict:
    hands, slab = load(rec)
    fr = label_frames(hands, slab)
    ph = phases(fr)
    res = {"recording": rec, "n_frames": len(fr), "has_slab_track": bool(slab), "phases": ph,
           "sequence": [p["label"] for p in ph if p["label"] not in ("none", "free")]}
    (ROOT / "strategy").mkdir(exist_ok=True)
    (ROOT / "strategy" / f"{rec}.json").write_text(json.dumps(res, indent=1, default=str))
    if not quiet:
        print(f"== {rec}: {' > '.join(res['sequence'])}")
        print("\n".join(describe(rec, ph)))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("recs", nargs="*", default=["booth_16", "booth_21", "booth_25", "booth_26"])
    a = ap.parse_args()
    for r in a.recs:
        run(r)
