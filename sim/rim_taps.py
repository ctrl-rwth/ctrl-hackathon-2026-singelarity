"""Compare repeated top taps, a mid-insertion pause, and an untouched aligned batt."""

import argparse
import copy
import json

import mujoco
import numpy as np

from .flexible_slab import SEGMENTS
from .panel_scene import ASSETS, load_model


def run(peak_n=30., observe=None):
    """Apply half-sine test loads to top pads. All branches share one rim catch."""
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    model = load_model(material="cut-face")
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    rim = model.geom("panel_2_long_rail_1")
    backing = model.geom("panel_2_backing")
    top = np.array([i for i in range(model.ngeom) if model.geom(i).name.startswith("pad_surface_")])
    bases = [model.geom(f"base_{i}").id for i in range(SEGMENTS)]
    # For level ties choose the middle first. During bending, target the
    # highest patch along the centreline. This bench uses simulator geometry.
    order = sorted(range(SEGMENTS), key=lambda i: abs(i - SEGMENTS // 2))
    pads = [model.body(f"pad_{i}_1").id for i in order]

    def measure(state):
        mujoco.mj_forward(model, state)
        if state.warning.number.any() or not np.isfinite(state.qpos).all():
            raise RuntimeError("Invalid tap simulation")
        rim_z = state.geom_xpos[rim.id, 2] + rim.size[2]
        axis_z = state.geom_xmat[top].reshape(-1, 3, 3)[:, 2, :]
        top_z = state.geom_xpos[top, 2] + (abs(axis_z) * model.geom_size[top]).sum(axis=1)
        axis_z = state.geom_xmat[bases].reshape(-1, 3, 3)[:, 2, :]
        floor_z = state.geom_xpos[backing.id, 2] + backing.size[2]
        bottom_z = (state.geom_xpos[bases, 2] - axis_z[:, 2] * model.geom_size[bases, 2]
                    + (abs(axis_z[:, :2]) * model.geom_size[bases, :2]).sum(axis=1))
        return dict(highest_mm=round(1000 * (top_z.max() - rim_z), 2),
                    largest_bottom_gap_mm=round(1000 * (bottom_z.max() - floor_z), 2))

    def advance(ticks, label, tap_site=None, pulse=False):
        for tick in range(ticks):
            force = peak_n * np.sin(np.pi * (tick + .5) / ticks) if pulse else 0.
            if pulse:
                data.xfrc_applied[tap_site, 2] = -force
            mujoco.mj_step(model, data)
            if observe and round(data.time / dt) % 25 == 0:
                observe("taps", model, data, label, tap_site, force)
        if pulse:
            data.xfrc_applied[tap_site, 2] = 0.

    # The lower face starts 1 mm clear of the horizontal rim.
    root = model.joint("slab_free").qposadr[0]
    data.qpos[root + 2] = dims["measured_rim_height"] + .001 + dims["cavity_depth"] / 2
    mujoco.mj_forward(model, data)
    advance(round(5 / dt), "Release and settle")
    caught = measure(data)
    untouched = copy.copy(data)
    history = []
    halfway = None
    for number in range(1, 13):
        site = max(pads, key=lambda i: round(data.xpos[i, 2], 3))
        advance(round(.1 / dt), f"Tap {number}", site, pulse=True)
        advance(round(.5 / dt), f"After tap {number}")
        outcome = measure(data)
        history.append(dict(tap=number, patch=model.body(site).name, **outcome))
        if halfway is None and 0 < outcome["highest_mm"] <= caught["highest_mm"] * .6:
            halfway = copy.copy(data)
            pause = dict(after_tap=number, before=outcome)
    advance(round(5 / dt), "Hands off")
    final = measure(data)
    mujoco.mj_step(model, untouched, nstep=round((data.time - untouched.time) / dt))
    if halfway is not None:
        for _ in range(round(5 / dt)):
            mujoco.mj_step(model, halfway)
            if observe and round(halfway.time / dt) % 25 == 0:
                observe("pause", model, halfway, "No further taps", None, 0.)
        pause["after_5s"] = measure(halfway)
    return dict(peak_N=peak_n, pulse_s=.1, rest_s=.5, caught=caught, untouched=measure(untouched),
                taps=history, interrupted=pause if halfway is not None else None, final=final)


def render_replay(peak_n, path, ffmpeg):
    from PIL import Image, ImageDraw, ImageFont

    from .terra_replay import movie

    frames = {"taps": {}, "pause": {}}

    def record(track, model, state, label, site, force):
        frame = round(state.time * 20)
        frames[track][frame] = (state.qpos.copy(), label, site, force)

    result = run(peak_n, record)
    model = load_model(material="cut-face")
    view = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, model.body("panel_2").pos[1], .82]
    camera.azimuth, camera.elevation, camera.distance = 102, -14, 1.62
    opts = mujoco.MjvOption()
    opts.sitegroup[:] = 0
    font = ImageFont.load_default(size=22)
    top = [i for i in range(model.ngeom) if model.geom(i).name.startswith("pad_surface_")]
    rim = model.geom("panel_2_long_rail_1")
    with movie(path, ffmpeg) as out, mujoco.Renderer(model, height=480, width=640) as renderer:
        for frame, active in frames["taps"].items():
            if frames["pause"] and frame > max(frames["pause"]):
                break
            img = Image.new("RGB", (1280, 584), "#182127")
            draw = ImageDraw.Draw(img)
            for i, (title, state) in enumerate((
                ("Repeated downward taps", active),
                ("Stop tapping halfway", frames["pause"].get(frame, active)),
            )):
                view.qpos[:], label, site, force = state
                mujoco.mj_forward(model, view)
                renderer.update_scene(view, camera=camera, scene_option=opts)
                if site is not None and force > 0:
                    scene = renderer.scene
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .027),
                                        view.xpos[site] + [0, 0, .065], np.eye(3).ravel(),
                                        np.array([1, .48, .06, 1], dtype=np.float32))
                    scene.ngeom += 1
                x = 640 * i
                img.paste(Image.fromarray(renderer.render()), (x, 32))
                axes = view.geom_xmat[top].reshape(-1, 3, 3)[:, 2, :]
                highest = (view.geom_xpos[top, 2] + (abs(axes) * model.geom_size[top]).sum(axis=1)).max()
                height = max(0., 1000 * (highest - view.geom_xpos[rim.id, 2] - rim.size[2]))
                draw.text((x + 12, 4), title, font=font)
                draw.text((x + 12, 518), f"{label}     {height:.0f} mm above rim", font=font)
                draw.text((x + 12, 550), f"{frame / 20:.2f} s     Applied top load {force:.0f} N", font=font)
            out.write(img.tobytes())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peak-n", type=float, default=30.)
    parser.add_argument("--video", help="Save a side-by-side comparison with the interrupted trial")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if not np.isfinite(args.peak_n) or args.peak_n < 0:
        parser.error("Tap force must be finite and nonnegative")
    result = render_replay(args.peak_n, args.video, args.ffmpeg) if args.video else run(args.peak_n)
    print(json.dumps(result, indent=2, allow_nan=False))
