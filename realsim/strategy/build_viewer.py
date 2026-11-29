"""Build the primitive-extraction check viewer (an Artifact page + data.json + per-demo image strips).

    .venv/bin/python realsim/strategy/build_viewer.py        # -> realsim/out/viewer/{index.html,data.json,strips/*.jpg,sim/*.jpg}

Reads realsim/strategy/<rec>.json (segment.py), realsim/strategy/primitives.json (primitive_stats.py),
realsim/track/<rec>/{slab_track.csv,overlay/}, realsim/handtrack/<rec>/{hands.csv,overlay/} and
runs/pull_experiment/. Each demo's overlay frames are packed into one vertical JPEG strip per tracker
(strips/<rec>_slab.jpg, strips/<rec>_hand.jpg); data.json records which frame sits at which row.
"""
from __future__ import annotations

import csv
import shutil
import json
from pathlib import Path

from PIL import Image

REALSIM = Path(__file__).resolve().parent.parent
REPO = REALSIM.parent
OUT = REALSIM / "out" / "viewer"
SLAB_W, HAND_W = 520, 400


def fnum(v, nd=2):
    try:
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def strip(paths: list[Path], width: int, dest: Path):
    """Stack the frames vertically at `width`; returns (tile_w, tile_h) or None."""
    ims = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        ims.append(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS))
    if not ims:
        return None
    th = ims[0].height
    sheet = Image.new("RGB", (width, th * len(ims)))
    for i, im in enumerate(ims):
        sheet.paste(im.resize((width, th)) if im.height != th else im, (0, i * th))
    sheet.save(dest, "JPEG", quality=72, optimize=True, progressive=True)
    return [width, th]


def load_demo(rec: str) -> dict:
    seg = json.loads((REALSIM / "strategy" / f"{rec}.json").read_text())
    slab = []
    p = REALSIM / "track" / rec / "slab_track.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            slab.append({"f": int(r["frame"]), "t": fnum(r["t_s"]), "along": fnum(r["along_cm"], 1),
                         "across": fnum(r["across_cm"], 1), "yaw": fnum(r["yaw_deg"], 1),
                         "top": fnum(r["top_mean_cm"], 1), "seated": r["seated"] == "1"})
    hands = []
    p = REALSIM / "handtrack" / rec / "hands.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            if r.get("frame3d") != "box" or not r["x"]:
                continue
            hands.append({"f": int(r["frame"]), "t": fnum(r["t_s"]), "h": r["hand"],
                          "x": fnum(float(r["x"]) * 100, 1), "y": fnum(float(r["y"]) * 100, 1),
                          "z": fnum(float(r["z"]) * 100, 1)})
    times = {}
    for row in slab + hands:
        times.setdefault(row["f"], row["t"])
    imgs = {}  # tracker overlays left out: the page shows the video + phase label only
    vids = sorted((REALSIM / "out" / "videos").glob(f"*_{rec}.mp4"))
    video = None
    if vids:
        (OUT / "videos").mkdir(exist_ok=True)
        shutil.copyfile(vids[0], OUT / "videos" / f"{rec}.mp4")
        video = f"videos/{rec}.mp4"   # video frame k = recording frame k + 1 (frame 0 skipped), 4.2 fps
    frames = sorted(times)
    phases = [{k: ph[k] for k in ("label", "t0", "t1", "hands_on", "hand_span_cm", "hand_pos_cm", "slab_start", "slab_end")}
              for ph in seg["phases"]]
    return {"rec": rec, "sequence": seg["sequence"], "phases": phases, "slab": slab, "hands": hands,
            "frames": [{"f": f, "t": times[f]} for f in frames], "imgs": imgs,
            "video": video, "video_fps": 4.2}


def main():
    (OUT / "strips").mkdir(parents=True, exist_ok=True)
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    recs = sorted(p.stem for p in (REALSIM / "strategy").glob("*.json") if p.stem != "primitives")
    demos = [load_demo(r) for r in recs]
    stats = json.loads((REALSIM / "strategy" / "primitives.json").read_text())["stats"]
    simdir = REPO / "runs" / "pull_experiment"
    sim = json.loads((simdir / "results.json").read_text()) if (simdir / "results.json").exists() else []
    for name in ("settled", "both_h00"):
        if (simdir / f"{name}.png").exists():
            Image.open(simdir / f"{name}.png").convert("RGB").save(OUT / "sim" / f"{name}.jpg", "JPEG", quality=80)
    (OUT / "data.json").write_text(json.dumps({"demos": demos, "stats": stats, "sim": sim}, separators=(",", ":")))
    html = (Path(__file__).parent / "viewer_template.html").read_text()
    (OUT / "index.html").write_text(html)
    n = sum(1 for _ in (OUT / "strips").glob("*.jpg"))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {OUT}: {len(demos)} demos, {n} strips, {size:.1f} MB total")


if __name__ == "__main__":
    main()
