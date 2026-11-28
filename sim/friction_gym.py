"""Score an existing two-palm skill across timber friction and placement errors."""

import argparse
import json
from itertools import product

from . import terra_control as tc
from .astra_operator import Operator, pulse_tuck, tuck

# Coefficients are sensitivity tests around tan(54 degrees), not measured bounds.
CASES = {
    "practice": list(product((1.15, 1.4), (17, 27))),
    "heldout": list(product((1.25, 1.6), (21, 33))),
}
SKILLS = {"sweep": tuck, "pulse": pulse_tuck}


def start_case(model, mu, offset):
    # Leave the OSB backing and hand contact coefficients fixed.
    for pair, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2)):
        if any("_rail_" in model.geom(g).name for g in (a, b)):
            model.pair_friction[pair, :2] = mu
    return Operator(offset, model=model)


def grade(op):
    # Give all cases the same elapsed time with the last command held.
    for _ in range((50 - op.count) * (tc.RAMP_TICKS + tc.HOLD_TICKS)):
        op.meter.advance(op._audit_contacts)
    result = op.finish()
    if op.sim.data.warning.number.any():
        raise RuntimeError("MuJoCo reported a physics warning")
    last = result["last_loaded_overhang_height_mm"]
    return dict(valid=True, seated=result["seated_hands_off_1s"],
                initial_height_mm=round(op.initial[1], 1),
                last_loaded_height_mm=round(last[1], 1) if last else None,
                final_height_mm=round(result["final_overhang_height_mm"][1], 1),
                backing_error_mm=round(result["max_backing_error_mm"], 1),
                peak_thumb_N=round(max(row["thumb"] for row in result["peak_normal_2ms_N"].values()), 1),
                peak_robot_tray_N=round(result["peak_robot_tray_normal_N"], 1))


def episode(model, mu, offset, skill):
    try:
        op = start_case(model, mu, offset)
    except RuntimeError as exc:
        return dict(valid=False, staging_error=str(exc))
    if skill != "idle":
        SKILLS[skill](op)
    return grade(op)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=CASES, default="practice")
    parser.add_argument("--skill", choices=(*SKILLS, "idle"), default="pulse")
    args = parser.parse_args()
    model = tc.build(tc.model_directory(None), encoders=True, material="exact-fit")
    for mu, offset in CASES[args.split]:
        result = episode(model, mu, offset, args.skill)
        print(json.dumps(dict(split=args.split, skill=args.skill, mu=mu, offset_mm=offset, **result)), flush=True)


if __name__ == "__main__":
    main()
