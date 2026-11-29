"""Write an index (README.md) of a folder of press.py / grip.py runs: one row per run with the command, the settings
that differ from the defaults, and the outcome.   python tools/run_index.py runs/robot_2026-11-29"""
import json
import sys
from pathlib import Path

KEYS = ("side", "along", "standoff", "yaw_deg", "rim_height", "lean_deg", "face", "speed", "force", "press_push", "together",
        "edge_inward", "edge_top", "insert", "approach", "palm_gap", "fingers_up", "fingers", "thumb_bend", "distance",
        "pull_lift", "pull_limit", "in_limit", "press", "floor", "hover", "inward")
DEFAULTS = {"standoff": "0.2", "yaw_deg": "0.0", "rim_height": "0.798", "lean_deg": "12.0", "face": "back", "speed": "0.5",
            "together": "False", "press_push": "0.0"}


def row(path):
    d = json.loads(path.read_text())
    s = {k: str(v) for k, v in d.get("settings", {}).items()}
    s.update({k: str(v) for k, v in d.get("grip", {}).items()})
    command = d.get("grip", {}).get("command") or s.get("command", "?")
    tool = "grip.py" if "grip" in d else "press.py"
    shown = [f"{k}={s[k]}" for k in KEYS if k in s and s[k] not in ("None", "") and DEFAULTS.get(k) != s[k]]
    result = d.get("result", d.get("results"))
    text = json.dumps(result, separators=(",", ":")) if result else ""
    if len(text) > 220:
        text = text[:217] + "..."
    return f"| `{path.stem}` | {tool} {command} | {' '.join(shown)} | {d.get('stopped') or 'completed'} | {text} |"


def main(folder):
    folder = Path(folder)
    runs = sorted((folder / "runs").glob("*.json")) if (folder / "runs").is_dir() else sorted(folder.glob("*.json"))
    lines = ["| run | command | settings (non-default) | stopped | result |", "|---|---|---|---|---|"]
    lines += [row(p) for p in runs if not p.name.startswith("free-air")]
    return "\n".join(lines)


if __name__ == "__main__":
    print(main(sys.argv[1]))
