"""Replay the team's static overhang and bottle tests with the tray scene's slab."""

import argparse
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .flexible_slab import SEGMENTS, add_flexible_slab, slab_length
from .panel_scene import ASSETS


def bench(dims, overhang, material="firm", load_mass=None):
    root = ET.Element("mujoco", model="slab_test")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=".002", integrator="implicitfast")
    ET.SubElement(ET.SubElement(root, "asset"), "material", name="insulation", rgba=".6 .46 .31 1")
    world = ET.SubElement(root, "worldbody")
    length = slab_length(dims, material)
    edge = length / 2 - overhang
    ET.SubElement(world, "geom", type="box", size="1 .5 .05", pos=f"{edge-1} 0 -.05")
    slab = ET.SubElement(world, "body", name="slab", pos=f"0 0 {dims['cavity_depth']/2}")
    ET.SubElement(slab, "freejoint")
    add_flexible_slab(slab, dims, material=material)
    tip = slab.find(f".//body[@name='section_{SEGMENTS-1}']")
    ET.SubElement(tip, "site", name="tip", pos=f"{length/(2*SEGMENTS)} 0 {-dims['cavity_depth']/2}")
    if not overhang:
        # A vertically guided load stays centered on one pad. Footprint is assumed.
        bottle = ET.SubElement(world, "body", name="load", pos=f"0 0 {dims['cavity_depth']+.05}")
        ET.SubElement(bottle, "joint", type="slide", axis="0 0 1")
        ET.SubElement(bottle, "geom", type="box", size=".025 .025 .05",
                      mass=str(load_mass if load_mass is not None else dims["slab_bottle_test"]["water_mass_kg"]))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def free_rebound(dims, material):
    """Release an initially curved half-slab with its centre fixed in zero gravity."""
    xml = ET.Element("mujoco", model="bend_release")
    ET.SubElement(xml, "compiler", angle="radian")
    ET.SubElement(xml, "option", timestep=".002", gravity="0 0 0", integrator="implicitfast")
    ET.SubElement(ET.SubElement(xml, "asset"), "material", name="insulation")
    slab = ET.SubElement(ET.SubElement(xml, "worldbody"), "body", name="slab")
    add_flexible_slab(slab, dims, material=material)
    tip = slab.find(f".//body[@name='section_{SEGMENTS-1}']")
    half_segment = slab_length(dims, material) / (2 * SEGMENTS)
    ET.SubElement(tip, "site", name="tip", pos=f"{half_segment} 0 0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    for i in range(SEGMENTS // 2 + 1, SEGMENTS):
        joint = model.body(f"section_{i}").jntadr[0]
        data.qpos[model.jnt_qposadr[joint]] = .07
    mujoco.mj_forward(model, data)
    initial = data.site("tip").xpos[2]
    peak = 0.
    for _ in range(round(1 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        peak = max(peak, data.site("tip").xpos[2])
    print(f"Free rebound: initial drop {-initial*1000:.1f} mm | peak past flat {peak*1000:.1f} mm")
    return np.isfinite(data.qpos).all() and not data.warning.number.any()


def run(material="firm"):
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    valid = True
    for sample in dims["slab_bending_samples"] + [None]:
        overhang = sample["overhang_m"] if sample else 0
        model = bench(dims, overhang, material)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=2500)
        mujoco.mj_forward(model, data)
        if sample:
            prediction = -data.site("tip").xpos[2]
            measured = sample["tip_drop_m"]
            tolerance = .02
            label = f"{100*overhang:.0f} cm overhang"
        else:
            target = next(s for s in dims["slab_bottle_test"]["samples"] if s["location"] == "center")
            measured = target["reported_indentation_m"]
            prediction = dims["cavity_depth"] - (data.body("load").xpos[2] - .05)
            tolerance = .005
            label = "Center bottle"
        print(f"{label}: simulated {100*prediction:.2f} cm, measured {100*measured:.1f} cm")
        valid &= np.isfinite(data.qpos).all() and not data.warning.number.any() and abs(prediction - measured) < tolerance
    # Same assumed footprint with a larger load. This is a comparison between
    # material profiles; the team has no matching physical measurement yet.
    model = bench(dims, 0, material, load_mass=2.0)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, nstep=2500)
    mujoco.mj_forward(model, data)
    indentation = dims["cavity_depth"] - (data.body("load").xpos[2] - .05)
    print(f"2 kg comparison load: {1000*indentation:.1f} mm (simulation only)")
    valid &= np.isfinite(data.qpos).all() and not data.warning.number.any()
    return 0 if free_rebound(dims, material) and valid else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=("exact-fit", "flex-edge", "cut-face", "fitted", "firm", "legacy"), default="exact-fit")
    raise SystemExit(run(parser.parse_args().material))
