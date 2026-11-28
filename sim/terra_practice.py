"""Practice with RGB and encoders, write observations to memory, then run a fresh tray trial."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw

from . import terra_control as tc


REFERENCE = Path(__file__).with_name("terra_robot_reference.md").read_text()
FINGERS = ("thumb_proximal_yaw", "thumb_proximal_pitch", "index_proximal",
           "middle_proximal", "ring_proximal", "pinky_proximal")
PRACTICE = (
    "Probe shoulder pitch and elbow motion. Try an approach, observe hand travel, then reverse.",
    "Probe wrist pitch and roll in hover. Learn which orientation presents the heel of each palm.",
    "Approach the edge. Compare visible thumb-first versus broad contact and encoder deflection.",
    "Combine the best observations into a tuck. Practice withdrawing without snagging the edge.",
)


def request(prompt, images, schema, decode):
    for attempt in range(3):
        try:
            return decode(tc.ask_terra(prompt, images, schema))
        except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
            print(f"Paused on {type(error).__name__} (attempt {attempt + 1}/3)", flush=True)
            if attempt == 2:
                raise


class SensorPolicy:
    def __init__(self, memory, exercise):
        self.memory = memory
        self.exercise = exercise
        self.previous = None

    @staticmethod
    def read(sim):
        def channels(names, suffix):
            return [round(float(sim.data.sensor(name + suffix).data[0]), 4) for name in names]

        obs = {"joint_order": [s.removeprefix("left_") for s in tc.ARM], "hand_order": FINGERS}
        for side, prefix in zip(tc.SIDES, ("L_", "R_")):
            arm = [name.replace("left", side) for name in tc.ARM]
            hand = [prefix + name for name in FINGERS]
            obs[side] = {"q_rad": channels(arm, "_q"), "dq_rad_s": channels(arm, "_dq"),
                         "hand_q_rad": channels(hand, "_q")}
        return obs

    def decide(self, frame, obs, step, steps):
        prompt = (
            f"{REFERENCE}\n{tc.PALM_INSTRUCTION}\n"
            "Goal: tuck the insulation into the near short rim, then withdraw and leave it seated. "
            f"Decision {step + 1} of {steps}. {self.exercise}\n"
            f"Prior practice notes (visual hypotheses): {self.memory}\n"
            f"Current measured encoders: {json.dumps(obs)}\n"
            "Return the two arrays of seven ABSOLUTE joint targets in radians. "
            "A target near the current measured angle holds the joint. To move, change that angle. "
        )
        images = [frame]
        if self.previous:
            previous_frame, previous_goal = self.previous
            images = [previous_frame, frame]
            prompt += f"Image order is previous then current. Previous requested targets: {previous_goal}."
        goal = request(prompt, images, tc.SCHEMA, lambda r: tc.decode(r, absolute=True))
        self.previous = (frame, goal.tolist())
        return goal


def reflect(directory, memory, exercise):
    rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    frames = [directory / row["frame"] for row in rows] + [directory / f"view-{len(rows):02}.png"]
    # Preserve the camera sequence while fitting all views in one subscription request.
    sheet = Image.new("RGB", (4 * 320, ((len(frames) + 3) // 4) * 262))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(frames):
        x, y = index % 4 * 320, index // 4 * 262
        with Image.open(path) as image:
            sheet.paste(image.resize((320, 240), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 4, y + 240), f"Before decision {index+1}" if index < len(rows) else "Final hold")
    contact_sheet = directory / "practice-views.jpg"
    sheet.save(contact_sheet)
    samples = [{"step": row["step"]+1, "encoders": row["observation"], "applied": row["target_rad"]}
               for row in rows]
    final = (directory / "final-encoders.json").read_text()
    prompt = (f"{REFERENCE}\nReview your practice: {exercise}\nPrior notes: {memory}\n"
              f"Commands and encoder readings: {json.dumps(samples)}\nFinal encoders: {final}\n"
              "Write a cumulative pocket guide of at most 180 words for the next rollout. "
              "Tie each useful joint direction or posture to a numbered frame and visible effect. "
              "Distinguish observed changes from guesses about force. Keep useful prior findings. "
              "Describe uncertainty. Use only the supplied observations.")
    schema = {"type":"object","properties":{"notes":{"type":"string"}},"required":["notes"],
              "additionalProperties":False}
    def extract(reply):
        notes = reply["notes"].strip()
        if not notes:
            raise ValueError("Empty practice notes")
        return notes
    return request(prompt, [contact_sheet], schema, extract)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice-episodes", type=int, choices=range(0, 33), metavar="0..32", default=4)
    parser.add_argument("--practice-steps", type=int, choices=range(1, 65), metavar="1..64", default=12)
    parser.add_argument("--steps", type=int, choices=range(1, 65), metavar="1..64", default=50)
    parser.add_argument("--offset-mm", type=int, choices=range(10, 41), metavar="10..40", default=25)
    parser.add_argument("--memory", type=Path, help="Start from a previous memory.md")
    parser.add_argument("--material", choices=("firm", "legacy"), default="firm")
    parser.add_argument("--model-dir")
    args = parser.parse_args()
    root = Path(".build/terra")
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="sensor-practice-", dir=root))
    print(f"Session: {run.resolve()}", flush=True)
    memory = args.memory.read_text() if args.memory else ""
    for i in range(args.practice_episodes + 1):
        exam = i == args.practice_episodes
        folder = run / ("evaluation" if exam else f"practice-{i+1:02}")
        folder.mkdir()
        exercise = "Scored rollout." if exam else PRACTICE[i % len(PRACTICE)]
        settings = argparse.Namespace(model_dir=args.model_dir, material=args.material, controller="terra", broad_palms=True,
                                      steps=args.steps if exam else args.practice_steps,
                                      offset_mm=args.offset_mm if exam else (14, 37, 18, 32)[i % 4])
        (folder / "memory-in.md").write_text(memory)
        print(f"{folder.name}: {exercise}", flush=True)
        tc.run(settings, folder, sensor_policy=SensorPolicy(memory, exercise))
        if not exam:
            memory = reflect(folder, memory, exercise)
            (folder / "memory-out.md").write_text(memory)
            (run / "memory.md").write_text(memory)


if __name__ == "__main__":
    main()
