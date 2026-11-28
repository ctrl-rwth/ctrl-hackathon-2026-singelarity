"""Replay the 27 mm palm tuck and an idle control under different wood friction."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import terra_control as tc
from .panel_scene import SLAB_TRAY_FRICTION

TRACE = Path(__file__).resolve().parents[1] / "policies/astra-palm-tuck/test-27/steps.jsonl"


# The baseline trace falls below 0.1 N total hand load after this sample.
RELEASE_TICK = 1328


def set_wood_friction(model, mu):
    # scene_xml defines explicit pairs only for slab-to-panel contacts.
    for index, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2)):
        if any(model.geom(g).name.startswith("panel_") for g in (a, b)):
            model.pair_friction[index, :2] = mu


def run(model, targets, *, idle, release_mu=None):
    sim = tc.RaisedEdge(model, "wait", 27)
    for _ in range(tc.SETTLE):
        sim.step()
    if sim.failure:
        raise RuntimeError(sim.failure)
    arms = np.array(sim.arm)
    start = np.array(sim.edge_mm())
    side_rails = {model.geom(f"{tc.PANEL}_long_rail_{i}").id for i in (-1, 1)}
    wrench = np.empty(6)
    peak_side_load = 0.
    last_touch = None
    first_seat = None
    consecutive = 0
    tick = 0
    for target in [*targets, None, None]:  # Two extra half-second slots at the last target.
        previous = sim.data.ctrl[arms].copy()
        desired = previous if idle or target is None else np.asarray(target)
        for frame in range(1, tc.RAMP_TICKS + tc.HOLD_TICKS + 1):
            if tick == RELEASE_TICK and release_mu is not None:
                set_wood_friction(model, release_mu)
            tick += 1
            sim.data.ctrl[arms] = previous + min(frame / tc.RAMP_TICKS, 1) * (desired - previous)
            sim.advance_physics()
            if sim.data.warning.number.any():
                raise RuntimeError("MuJoCo reported a simulation warning")
            contacts, loads = sim.slab_contact_loads()
            if loads.sum() > .1:
                last_touch = (tick / 100, *sim.edge_mm())
            side_load = 0.
            for i, c in enumerate(sim.data.contact):
                a, b = c.geom
                if ((a in side_rails and b in sim.slab_geoms) or
                        (b in side_rails and a in sim.slab_geoms)):
                    mujoco.mj_contactForce(model, sim.data, i, wrench)
                    side_load += wrench[0]
            peak_side_load = max(peak_side_load, side_load)
            seated, _ = sim.check_seating(tc.PANEL)
            if seated and first_seat is None:
                first_seat = tick / 100
            consecutive = consecutive + 1 if seated and not contacts & sim.robot_geoms else 0
    return {
        "start_overhang_height_mm": start.tolist(),
        "last_hand_load_over_0.1N_time_overhang_height": last_touch,
        "first_geometric_seat_s": first_seat,
        "final_overhang_height_mm": sim.edge_mm().tolist(),
        "hands_off_seated_1s": consecutive >= 100,
        "peak_long_rail_normal_N_at_100Hz": peak_side_load,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--friction", type=float, nargs="+", default=[.8, SLAB_TRAY_FRICTION, 2., 3.])
    parser.add_argument("--material", choices=("firm", "fitted", "cut-face"), default="firm")
    parser.add_argument("--trace", type=Path, default=TRACE, help="Encoder/target trace from a 27 mm run")
    args = parser.parse_args()
    targets = [json.loads(line)["target_rad"] for line in args.trace.read_text().splitlines()]
    for mu in args.friction:
        if not np.isfinite(mu) or mu <= 0:
            parser.error("Friction must be finite and positive.")
        model = tc.build(tc.model_directory(None), friction=mu, encoders=True, material=args.material)
        for idle in (True, False):
            result = run(model, targets, idle=idle)
            print(json.dumps(dict(mu=mu, material=args.material, motion="idle" if idle else "recorded", **result)), flush=True)
        if args.material == "firm" and args.trace.resolve() == TRACE and mu != SLAB_TRAY_FRICTION:
            model = tc.build(tc.model_directory(None), friction=SLAB_TRAY_FRICTION, encoders=True, material=args.material)
            result = run(model, targets, idle=False, release_mu=mu)
            print(json.dumps(dict(mu=mu, material=args.material, motion="change_at_release", **result)), flush=True)


if __name__ == "__main__":
    main()
