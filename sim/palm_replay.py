"""Render the same held-out G1 start under waiting and the learned palm controller."""

import argparse
import csv
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .palm_curriculum import fixture_for, model_directory
from .seam_pull import CAMERA, LOOKAT


def render(run, output, case, directory):
    modes = ("wait", "policy")
    with (run / "evaluation.csv").open() as stream:
        rows = {
            row["mode"]: row
            for row in csv.DictReader(stream)
            if int(row["case"]) == case and row["mode"] in modes
        }
    states = []
    for mode in modes:
        with np.load(run / f"{mode}.npz") as replay:
            if str(replay["task"]) != rows[mode]["task"]:
                raise ValueError("Replay and evaluation refer to different tasks")
            states.append(replay["qpos"][:, case])
            dt = float(replay["dt"])
    f = fixture_for(directory, rows["policy"]["task"])
    m, d = f.model, f.data
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.44, 0.53, 0.81]
    cam.distance, cam.azimuth, cam.elevation = 1.25, 138, -25
    if rows["policy"]["task"] == "seam-pull":
        cam.lookat[:] = LOOKAT
        cam.distance, cam.azimuth, cam.elevation = CAMERA
    font = ImageFont.load_default(size=18)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (960, 428),
        fps=1 / dt,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(m, height=324, width=480) as renderer:
            for tick, pair in enumerate(zip(*states)):
                image = Image.new("RGB", (960, 428), "#16222b")
                draw = ImageDraw.Draw(image)
                for i, (mode, q) in enumerate(zip(modes, pair)):
                    d.qpos[:] = q
                    mujoco.mj_forward(m, d)
                    renderer.update_scene(d, camera=cam)
                    image.paste(Image.fromarray(renderer.render()), (480 * i, 40))
                    draw.text(
                        (480 * i + 12, 10),
                        "Waiting" if mode == "wait" else "Learned policy",
                        font=font,
                    )
                    row = rows[mode]
                    if row["task"] == "seam-pull":
                        detail = f"Distance to tray center   {f.center_error() * 100:.1f} cm"
                    else:
                        detail = f"Slab above rim   {f.edge_mm()[1]:.0f} mm"
                    if row["task"] == "touch":
                        detail = f"Trial peaks L / R   {float(row['palm_l']):.1f} / {float(row['palm_r']):.1f} N"
                    draw.text(
                        (480 * i + 12, 373),
                        detail,
                        font=font,
                    )
                    if tick >= len(states[i]) - 10:
                        outcome = "passed" if row["held"] == "True" else "missed"
                        clean = (
                            "passed" if row["clean_two_palm"] == "True" else "missed"
                        )
                        draw.text(
                            (480 * i + 12, 398),
                            f"Hold   {outcome}     |     Two-palm check   {clean}",
                            font=font,
                        )
                draw.text((395, 10), f"{tick * dt:.1f} s", font=font)
                writer.send(np.asarray(image).tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", type=int, choices=(0, 1), default=0)
    p.add_argument("--model-dir")
    args = p.parse_args()
    render(args.run, args.output, args.case, model_directory(args.model_dir))
