#!/usr/bin/env python3
"""Run ArUco localization over the camera frames of an existing recording, offline.

    uv run scripts/replay_localize.py logs/run.rrd --tags config/tags_box.json [--out logs/run_loc.rrd] [--max 500]

Reads obs/cam/rgb (jpeg) + obs/cam pinhole from the .rrd through a local `rerun server`, detects tags,
and writes a NEW recording with the same recording id (so `rerun run.rrd run_loc.rrd` overlays them):
obs/cam/rgb/aruco boxes, obs/cam/tags/<id>, world/fix per frame, and a summary. Odometry is used if the
recording has world/odom (recordings before 28 Nov 11:00 do not), else fixes are logged unfused.
"""
import argparse
import json
import math
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
import cv2
import numpy as np
import rerun as rr

sys.path.insert(0, str(Path(__file__).parent.parent))
from g1.aruco import ArucoLocalizer  # noqa: E402
from g1.blueprint import default_blueprint  # noqa: E402
from g1.boxfit import BOX_H, BOX_L, BOX_W, fit_box  # noqa: E402
from g1.geometry import MID360_RPY, MID360_XYZ, T_rpy  # noqa: E402
from g1.geometry import quat_xyzw  # noqa: E402
from g1.localizer import Localizer  # noqa: E402


def free_port():
    s = socket.socket(); s.bind(("", 0)); p = s.getsockname()[1]; s.close(); return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rrd")
    ap.add_argument("--tags", help="tag layout json (required unless --no-tags)")
    ap.add_argument("--out")
    ap.add_argument("--max", type=int, default=0, help="stop after this many frames (0 = all)")
    ap.add_argument("--spawn", action="store_true")
    ap.add_argument("--box", action="store_true", help="also fit the mock-up rectangle in every logged lidar scan")
    ap.add_argument("--no-tags", action="store_true", help="skip the camera/ArUco pass (lidar only)")
    a = ap.parse_args()
    src = Path(a.rrd).resolve()
    out = Path(a.out) if a.out else src.with_name(src.stem + "_loc.rrd")

    from rerun.catalog import CatalogClient
    port = free_port()
    import os, shutil
    tmp = src.parent / f".replay_{port}"; tmp.mkdir(exist_ok=True)     # rerun server skips symlinks: hardlink beside the file
    link = tmp / src.name
    if not link.exists():
        try:
            os.link(src, link)
        except OSError:
            shutil.copy2(src, link)
    srv = subprocess.Popen(["rerun", "server", "-d", f"src={tmp}", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                c = CatalogClient(f"rerun+http://localhost:{port}"); ds = c.get_dataset(name="src"); break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("rerun server did not come up")
        seg = ds.segment_ids()
        rec_id = str(seg[0]) if seg else None
        print(f"recording {src.name}  segment {rec_id}")

        rr.init("g1_insulate", recording_id=rec_id, spawn=a.spawn)
        rr.save(str(out))
        rr.send_blueprint(default_blueprint())      # older recordings carry a layout that hides obs/box, world/*
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        if a.box:
            T_l = T_rpy(MID360_XYZ, MID360_RPY)
            ld = ds.filter_contents("obs/lidar").reader(index="t").to_arrow_table()
            lts = ld.column("t").to_pylist(); lpos = ld.column("/obs/lidar:Points3D:positions").to_pylist()
            n_scan = n_hit = 0; fits = []; t_last_fit = -1e9
            for t_, P in zip(lts, lpos):
                if P is None:
                    continue
                if a.max and n_scan >= a.max:
                    break
                n_scan += 1
                pts = np.asarray(P, dtype=np.float32)
                pts = (T_l[:3, :3] @ pts.T).T + T_l[:3, 3]
                f = fit_box(pts)
                tsec = t_.total_seconds() if hasattr(t_, "total_seconds") else float(t_)
                rr.set_time("t", duration=tsec)
                if f is not None and f.quality > 0.3:
                    n_hit += 1; fits.append((f.x, f.y, f.yaw)); t_last_fit = tsec
                    rr.log("obs/box", rr.Transform3D(translation=[f.x, f.y, f.z_rim - BOX_H / 2], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=f.yaw)))
                    rr.log("obs/box/outline", rr.Boxes3D(half_sizes=[[BOX_L / 2, BOX_W / 2, BOX_H / 2]], colors=[[255, 180, 60]], labels=[f"lidar box q{f.quality:.2f} {f.size[0]:.2f}x{f.size[1]:.2f}"]))
                    rr.log("obs/box/fit", rr.Scalars([f.x, f.y, f.yaw, f.quality]))
                elif tsec - t_last_fit > 1.0:
                    rr.log("obs/box/outline", rr.Clear(recursive=False))   # keep the last fit visible for 1 s
            print(f"lidar: {n_hit} box fits (q>0.3) in {n_scan} scans" + (f", centre spread x {np.std([f[0] for f in fits]):.2f} y {np.std([f[1] for f in fits]):.2f} m" if fits else ""))
        if a.no_tags:
            print(f"wrote {out}  ->  uv run rerun {src} {out}")
            return
        if not a.tags:
            sys.exit("--tags LAYOUT.json needed unless --no-tags")
        pin = ds.filter_contents("obs/cam").reader(index=None).to_arrow_table().to_pydict()   # static rows need index=None
        fl = pin.get("/obs/cam:Pinhole:image_from_camera") or []
        res = pin.get("/obs/cam:Pinhole:resolution") or []
        if not fl:
            sys.exit("no obs/cam pinhole in this recording (no camera logged)")
        M = np.array(fl[0][0]).reshape(3, 3).T if np.array(fl[0][0]).size == 9 else np.array(fl[0][0])
        intr = (float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2]))
        print("intrinsics", [round(v, 1) for v in intr])

        tbl = ds.filter_contents("obs/cam/rgb").reader(index="t").to_arrow_table()
        cols = tbl.column_names
        blob_col = next(c for c in cols if c.endswith("EncodedImage:blob"))
        ts = tbl.column("t").to_pylist(); blobs = tbl.column(blob_col).to_pylist()
        print(f"{len(ts)} frames")

        odom = {}
        try:
            ot = ds.filter_contents("world/odom").reader(index="t").to_arrow_table().to_pydict()
            tr = next((k for k in ot if k.endswith("Transform3D:translation")), None)
            qu = next((k for k in ot if k.endswith("Transform3D:quaternion")), None)
            if tr:
                for t_, tv, qv in zip(ot["t"], ot[tr], ot[qu]):
                    x, y = tv[0][0], tv[0][1]; qx, qy, qz, qw = qv[0]
                    odom[t_] = (x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        except Exception:
            pass
        odom_t = np.array([t_.total_seconds() if hasattr(t_, "total_seconds") else float(t_) for t_ in odom])
        odom_v = list(odom.values())
        print(f"odom samples: {len(odom_v)}")

        loc = ArucoLocalizer(a.tags); fuse = Localizer()
        for i, T in loc.tags.items():
            rr.log(f"replay/world/tags/{i}", rr.Transform3D(translation=T[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(T[:3, :3]))), static=True)
            rr.log(f"replay/world/tags/{i}/marker", rr.Boxes3D(half_sizes=[[loc.sizes.get(i, loc.size) / 2] * 2 + [0.002]], labels=[f"tag {i}"]), static=True)
        n_det = n_fix = 0; ids = {}
        for k, (t_, blob) in enumerate(zip(ts, blobs)):
            if a.max and k >= a.max:
                break
            tsec = t_.total_seconds() if hasattr(t_, "total_seconds") else float(t_)
            bgr = cv2.imdecode(np.frombuffer(bytes(blob[0]) if isinstance(blob, list) else bytes(blob), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sight = loc.detect(rgb, intr)
            fix = loc.torso_in_world(sight)
            rr.set_time("t", duration=tsec)
            if sight:
                n_det += 1
                for s_ in sight:
                    ids[s_.id] = ids.get(s_.id, 0) + 1
                rr.log("obs/cam/rgb/aruco", rr.Boxes2D(mins=[s_.corners.min(0) for s_ in sight], sizes=[s_.corners.max(0) - s_.corners.min(0) for s_ in sight],
                                                       labels=[f"{s_.id} {s_.dist:.2f}m e{s_.reproj_err:.1f}" for s_ in sight], colors=[[255, 200, 0]]))
                for s_ in sight:
                    Tt = s_.T_opt_tag
                    rr.log(f"obs/cam/tags/{s_.id}", rr.Transform3D(translation=Tt[:3, 3], rotation=rr.Quaternion(xyzw=quat_xyzw(Tt[:3, :3]))))
                    rr.log(f"obs/cam/tags/{s_.id}/axes", rr.TransformAxes3D(0.1), static=True)
            else:
                rr.log("obs/cam/rgb/aruco", rr.Clear(recursive=False))
            if fix is not None:
                n_fix += 1
                rr.log("replay/world/fix", rr.Points3D([[fix[0], fix[1], 0.0]], radii=0.03, colors=[[255, 80, 80]]))
                rr.log("replay/world/fix_xy", rr.Scalars([fix[0], fix[1], math.degrees(fix[2])]))
                if len(odom_v):
                    o = odom_v[int(np.argmin(np.abs(odom_t - tsec)))]
                    fuse.update_odom(o)
                    fuse.update_fix(fix)
            if len(odom_v) and fuse.have_fix:
                o = odom_v[int(np.argmin(np.abs(odom_t - tsec)))]
                fuse.update_odom(o)
                x, y, yaw = fuse.pose()
                rr.log("replay/world/robot", rr.Transform3D(translation=[x, y, 0], rotation=rr.RotationAxisAngle(axis=[0, 0, 1], radians=yaw)))
            if k % 200 == 0:
                print(f"frame {k}/{len(ts)}  detections so far {n_det}  fixes {n_fix}")
        summary = {"frames": k + 1, "frames_with_tags": n_det, "fixes": n_fix, "tag_counts": ids, "rejected": fuse.n_rejected}
        rr.log("replay/summary", rr.TextDocument(json.dumps(summary, indent=2)), static=True)
        print(json.dumps(summary)); print(f"wrote {out}  ->  uv run rerun {src} {out}")
    finally:
        srv.terminate()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
