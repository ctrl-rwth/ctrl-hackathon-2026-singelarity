"""Check breakaway on one timber rim, and hands-off settling inside the tray."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .flexible_slab import PADS_ACROSS, SEGMENTS, add_flexible_slab
from .panel_scene import ASSETS, SLAB_TRAY_FRICTION, load_model, set_rim_test_solver


def incline(dims, material="cut-face", *, elliptic=False):
    # One horizontal rail in tray coordinates. Rotate gravity quasi-statically
    # along its length, keeping the batt centred across the 50 mm contact strip.
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", integrator="implicitfast", timestep=".002")
    ET.SubElement(ET.SubElement(root, "asset"), "material", name="insulation")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="rim", type="box",
                  size=f"{dims['outer_length'] / 2} {dims['rim_width'] / 2} .05", pos="0 0 -.05")
    slab = ET.SubElement(world, "body", name="slab", pos=f"0 0 {dims['cavity_depth'] / 2}")
    ET.SubElement(slab, "freejoint")
    add_flexible_slab(slab, dims, material=material)
    contacts = ET.SubElement(root, "contact")
    for geom in slab.iter("geom"):
        ET.SubElement(contacts, "pair", geom1="rim", geom2=geom.get("name"), condim="3",
                      solref=".01 1", friction=f"{SLAB_TRAY_FRICTION} {SLAB_TRAY_FRICTION} .01 .001 .001")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if elliptic:
        set_rim_test_solver(model)
    data = mujoco.MjData(model)
    # Report the first whole degree with sustained sliding during the hold.
    for degrees in range(61):
        angle = np.deg2rad(degrees)
        model.opt.gravity[:] = 9.81 * np.array([np.sin(angle), 0, -np.cos(angle)])
        mujoco.mj_step(model, data, nstep=250)
        before = data.subtree_com[model.body("slab").id, 0]
        mujoco.mj_step(model, data, nstep=250)
        distance = data.subtree_com[model.body("slab").id, 0] - before
        if data.warning.number.any():
            raise RuntimeError("Invalid incline simulation")
        if distance > .005:
            return degrees
    raise RuntimeError("No breakaway observed")


def tray_release(dims, material, top_above_rim, *, elliptic=False, panel="panel_2", tap_peak_n=None):
    """Release a flat slab over one opening and report where it comes to rest."""
    rim_z = dims["measured_rim_height"]
    model = load_model(rim_height=rim_z, material=material)
    if elliptic:
        set_rim_test_solver(model)
    data = mujoco.MjData(model)
    root = model.joint("slab_free").qposadr[0]
    half_depth = dims["cavity_depth"] / 2
    tray = model.body(panel)
    data.qpos[root:root + 2] = tray.pos[:2]
    data.qpos[root + 2] = rim_z + top_above_rim - half_depth
    mujoco.mj_forward(model, data)
    rim_ids = {i for i in range(model.ngeom) if model.geom(i).name.startswith(f"{panel}_") and
               "_rail_" in model.geom(i).name}
    slab = model.body("slab").id
    slab_geoms = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == slab))
    first = None
    for _ in range(round(5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if first is None and any(rim_ids.intersection(c.geom) and slab_geoms.intersection(c.geom)
                                 for c in data.contact):
            first = data.xpos[slab, 2] + half_depth - rim_z
    tap_sections = []
    if tap_peak_n is not None:
        # Zero force runs the same timeline as the ten-tap trial.
        dt = model.opt.timestep
        pulse_ticks = round(.2 / dt)
        rest_ticks = round(.4 / dt)
        pads = np.array([
            [model.body(f"pad_{section}_{column}").id for column in range(PADS_ACROSS)]
            for section in range(SEGMENTS)
        ])
        pulse = -.5 * tap_peak_n * np.sin(np.pi * (np.arange(pulse_ticks) + .5) / pulse_ticks)
        for tap in range(10):
            pose = data.body(panel)
            heights = (data.xpos[pads] - pose.xpos) @ pose.xmat.reshape(3, 3)[:, 2]
            # Alternate ends when the highest points agree to 0.1 mm.
            heights = heights.max(axis=1).round(4)
            highest = np.flatnonzero(heights == heights.max())
            section = SEGMENTS // 2 if tap == 0 else highest[-1 if tap % 2 else 0]
            tap_sections.append(int(section))
            loaded = pads[section, [0, -1]]
            for force_z in pulse:
                data.xfrc_applied[loaded, 2] = force_z
                mujoco.mj_step(model, data)
            data.xfrc_applied[loaded, 2] = 0.
            mujoco.mj_step(model, data, nstep=rest_ticks)
        mujoco.mj_step(model, data, nstep=round(5 / dt))
    if data.warning.number.any() or not np.isfinite(data.qpos).all():
        raise RuntimeError("Invalid release simulation")
    mujoco.mj_forward(model, data)
    tray_pose = data.body(panel)
    tray_rotation = tray_pose.xmat.reshape(3, 3)
    backing = model.geom(f"{panel}_backing")
    floor = backing.pos[2] + backing.size[2]
    long_rail = model.geom(f"{panel}_long_rail_1")
    rim = long_rail.pos[2] + long_rail.size[2]

    def box_heights(ids):
        centers = (data.geom_xpos[ids] - tray_pose.xpos) @ tray_rotation
        axes = (tray_rotation.T @ data.geom_xmat[ids].reshape(-1, 3, 3))[:, 2, :]
        offsets = axes * model.geom_size[ids]
        span = np.abs(offsets[:, :2]).sum(axis=1)
        return centers[:, 2], offsets[:, 2], span

    sections = (0, SEGMENTS // 2, SEGMENTS - 1)
    top_ids = [model.geom(f"pad_surface_{section}_{column}").id
               for section in sections for column in range(PADS_ACROSS)]
    centers, vertical, span = box_heights(top_ids)
    top_peaks = (centers + abs(vertical) + span).reshape(-1, PADS_ACROSS).max(axis=1)

    base_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith(("base_", "wing_base_"))]
    centers, vertical, span = box_heights(base_ids)
    bottom_error = np.max(abs(centers - vertical - floor) + span)

    # Resolve contact forces into the receiving tray's up axis. Inclined
    # contacts and friction can both contribute to the vertical load.
    supports = rim_ids | {backing.id}
    up = tray_rotation[:, 2]
    load = {model.geom(i).name: 0. for i in sorted(supports)}
    force = np.empty(6)
    for index, contact in enumerate(data.contact):
        a, b = contact.geom
        support, other, sign = (a, b, 1) if a in supports else (b, a, -1)
        if support not in supports or other not in slab_geoms:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        load[model.geom(support).name] += sign * (force[:3] @ contact.frame.reshape(3, 3) @ up)
    return dict(material=material, panel=panel, tap_peak_total_n=tap_peak_n, tap_sections=tap_sections,
                initial_top_mm=round(1000 * top_above_rim, 1),
                first_rail_contact_top_mm=None if first is None else round(1000 * first, 1),
                final_center_top_mm=round(1000 * (data.xpos[slab, 2] + half_depth - rim_z), 1),
                final_section_top_mm=(1000 * (top_peaks - rim)).round(2).tolist(),
                final_max_bottom_error_mm=round(1000 * bottom_error, 2),
                final_vertical_support_n={name: round(value, 2) for name, value in load.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=("exact-fit", "cut-face", "flex-edge", "fitted"))
    parser.add_argument("--elliptic", action="store_true", help="Use the RL branch contact solver")
    parser.add_argument("--panel", choices=("panel_1", "panel_2"), default="panel_2",
                        help="Receiving tray for the aligned release")
    parser.add_argument("--tap-peak-n", type=float,
                        help="Apply ten 200 ms test taps to the slab, specifying total force across two pads")
    args = parser.parse_args()
    if args.tap_peak_n is not None and (not np.isfinite(args.tap_peak_n) or args.tap_peak_n < 0):
        parser.error("Tap force must be finite and nonnegative")
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    measured = dims["slab_timber_tilt_test"]["breakaway_angle_deg"]
    print(f"Breakaway on one {dims['rim_width'] * 100:.0f} cm rim: {incline(dims, args.material or 'cut-face', elliptic=args.elliptic)} deg simulated, "
          f"{measured} deg measured (effective static coefficient {np.tan(np.deg2rad(measured)):.3f})")
    for material in ([args.material] if args.material else ["fitted", "cut-face"]):
        heights = (.025,) if args.tap_peak_n is not None else (dims["cavity_depth"] + .020, .025)
        for height in heights:
            print(json.dumps(tray_release(dims, material, height, elliptic=args.elliptic,
                                          panel=args.panel, tap_peak_n=args.tap_peak_n)))
