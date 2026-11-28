"""Render recorded Terra targets with palm and thumb loads from a matched simulation."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .raised_edge import HAND_PARTS, PANEL, SETTLE, RaisedEdge, build, model_directory
from .terra_control import HOLD_TICKS, RAMP_TICKS, SIDES, TrialMeter
from .terra_practice import SensorPolicy


@contextmanager
def movie(path, ffmpeg):
    command = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1280x584", "-framerate", "20", "-i", "-", "-an",
               "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
        finally:
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Video encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    report = json.loads((args.run / "result.json").read_text())
    records = [json.loads(line) for line in (args.run / "steps.jsonl").read_text().splitlines()]
    if len(records) != report["steps"]:
        raise ValueError("Decision count differs from the run report")
    direct = report.get("interface") in {"rgb_encoders_to_absolute_joint_targets", "inspect_robots_coding_remote", "astra_pose_remote"}
    model = build(model_directory(args.model_dir), encoders=direct, material=report.get("material", "legacy"))
    sim = RaisedEdge(model, "wait", report["offset_mm"])
    for _ in range(SETTLE):
        sim.step()
    if sim.failure:
        raise RuntimeError(sim.failure)
    arms = np.array(sim.arm)
    cams = []
    for lookat, distance, azimuth, elevation in [
        ((-.48, .53, .89), 1.35, 137, -29), ((-.56, .53, .91), 1.32, 92, -5)
    ]:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        cams.append(cam)
    opts = mujoco.MjvOption()
    opts.sitegroup[:] = 0
    font = ImageFont.load_default(size=20)
    edge_reads = {r["step"]: r for r in report.get("edge_observations", [])}
    edge_caption = ""
    caption_end = 0
    time_tick = 0
    meter = TrialMeter(sim)
    path = args.run / "palm-loads.mp4"
    with movie(path, args.ffmpeg) as stream, mujoco.Renderer(model, height=480, width=640) as renderer:
        def draw_frame(label, loads, clear, seated):
            image = Image.new("RGB", (1280, 584), "#182127")
            draw = ImageDraw.Draw(image)
            for i, (cam, title) in enumerate(zip(cams, ("Front camera", "Side view"))):
                renderer.update_scene(sim.data, camera=cam, scene_option=opts)
                image.paste(Image.fromarray(renderer.render()), (640*i, 32))
                draw.text((640*i+12, 4), title, font=font)
            if edge_caption:
                draw.text((188, 4), edge_caption, fill="#8cebd9", font=font)
            overhang, height = sim.edge_mm()
            draw.text((12, 520), f"{time_tick/100:.2f} s    {label}", font=font)
            draw.text((420, 520), f"Overhang {overhang:.0f} mm    Above rim {height:.0f} mm", font=font)
            draw.text((846, 520), f"Hands {'clear' if clear else 'in contact'}    Slab {'seated' if seated else 'unseated'}", font=font)
            for col, (name, color) in enumerate((("Palm","#8cebd9"), ("Thumb","#ffd282"))):
                draw.text((12+420*col,552), f"{name} L / R    {loads[0,col]:.1f} / {loads[1,col]:.1f} N",
                          fill=color, font=font)
            draw.text((846,552), f"Other fingers L / R    {loads[0,2]:.1f} / {loads[1,2]:.1f} N", font=font)
            stream.write(image.tobytes())

        def advance(label):
            nonlocal time_tick
            contacts, loads, seated = meter.advance()
            time_tick += 1
            if time_tick % 5 == 0:
                draw_frame(label, loads, not any(contacts & hand for hand in sim.hand_geoms), seated)

        draw_frame("Starting pose", np.zeros_like(meter.peak_load), True, False)
        for index, record in enumerate(records):
            if index in edge_reads:
                reading = edge_reads[index]
                caption_end = index + 3
                heights = reading["rim_relative_mm"]
                if heights:
                    left, right = reading["left_target_z_m"], reading["right_target_z_m"]
                    lower = "both level" if left == right else ("left lower" if left < right else "right lower")
                    edge_caption = f'RGB-D  L {heights["left"]:.0f} / R {heights["right"]:.0f} mm   {lower}'
                else:
                    edge_caption = "RGB-D unavailable   both level"
            elif index >= caption_end:
                edge_caption = ""
            if direct:
                measured = SensorPolicy.read(sim)
                if json.loads(json.dumps(measured)) != record["observation"]:
                    raise ValueError(f"Sensor mismatch before decision {index + 1}")
            else:
                logged = [record["observation"][side]["q_rad"] for side in SIDES]
                np.testing.assert_array_equal(sim.data.qpos[sim.qpos_addresses[arms]].round(4), logged)
            previous = sim.data.ctrl[arms].copy()
            target = np.array(record["target_rad"])
            for tick in range(1, RAMP_TICKS + HOLD_TICKS + 1):
                sim.data.ctrl[arms] = previous + min(tick/RAMP_TICKS, 1) * (target-previous)
                advance(f"Move {index+1} / {len(records)}")
        for _ in range(100):
            advance("Final hold")
    np.testing.assert_allclose(sim.edge_mm(), report["final_overhang_height_mm"], atol=1e-6)
    if "max_backing_error_mm" in report:
        np.testing.assert_allclose(1000 * sim.check_seating(PANEL)[1], report["max_backing_error_mm"])
    if (meter.clear_seated_ticks >= 100) != report["seated_hands_off_1s"]:
        raise ValueError("Final seating differs from recorded outcome")
    if "both_palms_at_least_1N_s" in report:
        np.testing.assert_allclose(meter.simultaneous_palm_ticks/100, report["both_palms_at_least_1N_s"])
    if "final_seat_both_palms_s" in report:
        np.testing.assert_allclose(meter.longest_loaded_final_seat_ticks / 100, report["final_seat_both_palms_s"])
    if "last_loaded_overhang_height_mm" in report:
        if meter.last_loaded_edge_mm is None or report["last_loaded_overhang_height_mm"] is None:
            if meter.last_loaded_edge_mm is not report["last_loaded_overhang_height_mm"]:
                raise ValueError("Loaded contact differs from the recorded outcome")
        else:
            np.testing.assert_allclose(meter.last_loaded_edge_mm, report["last_loaded_overhang_height_mm"])
    if "hand_slab_contact" in report:
        for side, name in enumerate(SIDES):
            for j, part in enumerate(HAND_PARTS):
                logged = report["hand_slab_contact"][name][part]
                np.testing.assert_allclose([meter.peak_load[side,j], meter.impulse[side,j]],
                                           [logged["peak_normal_N"], logged["normal_impulse_Ns"]])
    print(f"Verified {len(records)} decisions and final outcome: {path}")


if __name__ == "__main__":
    main()
