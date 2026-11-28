"""Check breakaway on one timber rim, and hands-off settling inside the tray."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .flexible_slab import add_flexible_slab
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


def tray_release(dims, material, top_above_rim, *, elliptic=False):
    model = load_model(material=material)
    if elliptic:
        set_rim_test_solver(model)
    data = mujoco.MjData(model)
    root = model.joint("slab_free").qposadr[0]
    half_depth = dims["cavity_depth"] / 2
    rim_z = dims["measured_rim_height"]
    data.qpos[root + 2] = rim_z + top_above_rim - half_depth
    mujoco.mj_forward(model, data)
    rim_ids = {i for i in range(model.ngeom) if model.geom(i).name.startswith("panel_2_") and
               "_rail_" in model.geom(i).name}
    first = None
    for _ in range(round(5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if first is None and any(a in rim_ids or b in rim_ids for a, b in (c.geom for c in data.contact)):
            first = data.body("slab").xpos[2] + half_depth - rim_z
    if first is None or data.warning.number.any():
        raise RuntimeError("Missing rail contact or invalid release simulation")
    return dict(material=material, initial_top_mm=round(1000 * top_above_rim, 1),
                first_rail_contact_top_mm=round(1000 * first, 1),
                final_center_top_mm=round(1000 * (data.body("slab").xpos[2] + half_depth - rim_z), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=("exact-fit", "cut-face", "flex-edge", "fitted"))
    parser.add_argument("--elliptic", action="store_true", help="Use the RL branch contact solver")
    args = parser.parse_args()
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    measured = dims["slab_timber_tilt_test"]["breakaway_angle_deg"]
    print(f"Breakaway on one {dims['rim_width'] * 100:.0f} cm rim: {incline(dims, args.material or 'cut-face', elliptic=args.elliptic)} deg simulated, "
          f"{measured} deg measured (effective static coefficient {np.tan(np.deg2rad(measured)):.3f})")
    for material in ([args.material] if args.material else ["fitted", "cut-face"]):
        for height in (dims["cavity_depth"] + .020, .025):
            print(json.dumps(tray_release(dims, material, height, elliptic=args.elliptic)))
