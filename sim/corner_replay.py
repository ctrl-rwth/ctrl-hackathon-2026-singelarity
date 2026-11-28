"""Render the two held-out PPO worlds saved by corner_ppo side by side."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .raised_edge import build, model_directory


def render(path, directory):
    with np.load(path) as record:
        states, dt = record["qpos"], float(record["dt"])
        slab_model = str(record["slab_model"]) if "slab_model" in record else "legacy"
    model = build(directory, slab_model=slab_model)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [-0.61, 0.53, 0.85]
    camera.distance, camera.azimuth, camera.elevation = 1.43, 145, -34
    frames = []
    font = ImageFont.load_default(size=19)
    with mujoco.Renderer(model, height=330, width=460) as renderer:
        for tick, qpair in enumerate(states):
            canvas = Image.new("RGB", (920, 380), "#17212a")
            draw = ImageDraw.Draw(canvas)
            for i, qpos in enumerate(qpair):
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                canvas.paste(Image.fromarray(renderer.render()), (460 * i, 50))
                side = ("Left", "Right")[i]
                draw.text(
                    (12 + 460 * i, 13), f"{side} corner caught", font=font, fill="white"
                )
            draw.text((363, 15), f"{tick * dt:.1f} s", font=font, fill="#c3dce7")
            frames.append(canvas)
    frames[0].save(
        path.with_suffix(".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=round(dt * 1000),
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    render(args.path, model_directory(args.model_dir))
