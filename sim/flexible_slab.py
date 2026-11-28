"""Articulated insulation proxy for lengthwise bending and local compression."""

import xml.etree.ElementTree as ET

import numpy as np


SEGMENTS = 13
PADS_ACROSS = 3
BENDING_RIGIDITY = 1.15  # Effective EI in N m², calibrated against the overhang tests.
BEND_DAMPING = 2.25  # N m s/rad per hinge. Provisional rebound estimate.


# Hypotheses pending a fitted-width and drag test at the rig.
EDGE_INTERFERENCE = .001  # m per side beyond the nominal opening when unloaded
EDGE_STIFFNESS = 450.  # N/m per side of each lengthwise segment


def values(array):
    return " ".join(map(str, array.ravel()))


def slab_length(dims, material):
    return dims["inner_length"] if material == "exact-fit" else dims["inner_length"] - .004


def add_flexible_slab(body, dims, deformable=None, *, material="legacy"):
    """The caller owns the central body's free joint and world pose."""
    length = slab_length(dims, material) / SEGMENTS
    width = (dims["inner_width"] - .004) / PADS_ACROSS
    depth = dims["cavity_depth"]
    mass = np.mean(dims["slab_mass_samples_kg"]) / SEGMENTS
    bottle = dims["slab_bottle_test"]
    drop = next(s["reported_indentation_m"] for s in bottle["samples"] if s["location"] == "center")
    pad_stiffness = bottle["water_mass_kg"] * 9.81 / drop
    if material not in ("legacy", "firm", "fitted", "cut-face", "flex-edge", "exact-fit"):
        raise ValueError(f"Unknown slab material {material!r}")
    flex_edge = material in ("flex-edge", "exact-fit")
    cut_face = material == "cut-face" or flex_edge
    fitted = material == "fitted" or cut_face
    # Lump neighbouring fibre mass onto each lateral spring. The mass total
    # stays fixed. This partition and unloaded edge fit are provisional.
    edge_fraction = .10 if cut_face else .01
    core_fraction = .85 - 2 * edge_fraction if fitted else .85
    firm = material != "legacy"
    # Keep the small-load springs fitted to the rig. Resist deep local dimples
    # and tight creases under a hand. The high-load limits are provisional.
    bend_limit = np.deg2rad(7.0)
    bend_range = f"{-bend_limit} {bend_limit}" if firm else "-55 55"
    pad_travel = 0.022 if firm else depth * .34
    stop = {"solreflimit": ".005 1", "solimplimit": ".95 .99 .001"} if firm else {}
    center = SEGMENTS // 2

    skin = None
    if deformable is not None:
        from tools.build_panel_assets import slab_mesh

        vertices, uv, faces = slab_mesh()
        # The rigid mesh has a triangle fan underneath. A gridded underside can bend.
        top_faces = faces[(vertices[faces, 2] > 0).all(axis=1)]
        bottom_faces = top_faces[:, ::-1] + len(vertices)
        faces = np.vstack((faces[(vertices[faces, 2] > 0).any(axis=1)], bottom_faces))
        top_count = int(top_faces.max()) + 1
        bottom = vertices[:top_count].copy()
        bottom[:, 2] = -depth / 2
        vertices = np.vstack((vertices, bottom))
        uv = np.vstack((uv, uv[:top_count]))
        skin = ET.SubElement(deformable, "skin", name="slab_surface", material="insulation",
                             vertex=values(vertices), texcoord=values(uv), face=values(faces))
        along = np.clip(vertices[:, 0] / length + center, 0, SEGMENTS - 1)
        across = np.clip(vertices[:, 1] / width + 1, 0, PADS_ACROSS - 1)
        top = vertices[:, 2] > 0

    def bind(name, x, y, weights):
        ids = np.flatnonzero(weights > 0)
        ET.SubElement(skin, "bone", body=name, bindpos=f"{x} {y} 0", bindquat="1 0 0 0",
                      vertid=values(ids), vertweight=values(weights[ids]))

    def section(parent, index, direction=0):
        if direction:
            parent = ET.SubElement(parent, "body", name=f"section_{index}", pos=f"{direction * length} 0 0")
            ET.SubElement(parent, "joint", type="hinge", axis="0 1 0",
                          pos=f"{-direction * length / 2} 0 0", stiffness=str(BENDING_RIGIDITY / length),
                          damping=str(3.0 if firm else BEND_DAMPING), limited="true", range=bend_range, **stop)
        # Slab elements contact the tray and external objects, including a test load.
        contact = dict(type="box", material="insulation", contype="2", conaffinity="1",
                       friction=".8 .01 .001", solref=".01 1")
        if skin is not None:
            contact.update(rgba="0 0 0 0", group="3")
            x = (index - center) * length
            wx = np.maximum(0, 1 - np.abs(along - index))
            middle_weight = np.maximum(0, 1 - np.abs(across - 1)) if flex_edge else 1.
            bind(parent.get("name"), x, 0, wx * ~top * middle_weight)
        columns = [parent] * PADS_ACROSS
        core_width = width if flex_edge else width * PADS_ACROSS
        core_mass = mass * core_fraction / (PADS_ACROSS if flex_edge else 1)
        if flex_edge:
            # The two outer thirds can shear vertically while remaining bonded
            # to the centre. Spring rate and travel are unmeasured effective values.
            for col in (0, 2):
                wing = ET.SubElement(parent, "body", name=f"pad_wing_{index}_{col}")
                columns[col] = wing
                ET.SubElement(wing, "joint", type="slide", axis="0 0 1", limited="true",
                              range="-.02 .02", stiffness="50", damping="1")
                ET.SubElement(wing, "geom", name=f"wing_base_{index}_{col}",
                              size=f"{length/2} {width/2} {depth*.30}",
                              pos=f"0 {(col-1)*width} {-depth*.20}", mass=str(core_mass), **contact)
                if skin is not None:
                    bind(wing.get("name"), x, 0, wx * ~top * np.maximum(0, 1 - np.abs(across - col)))
        ET.SubElement(parent, "geom", name=f"base_{index}", size=f"{length/2} {core_width/2} {depth*.30}",
                      pos=f"0 0 {-depth*.20}", mass=str(core_mass), **contact)
        if fitted:
            # Narrow, compressible strips bear against the two long rails.
            # Their mass comes out of this section's core mass.
            edge_halfwidth = .004
            interference = .002 if cut_face else EDGE_INTERFERENCE
            if material == "exact-fit":
                interference = 0.
            edge_center = dims["inner_width"] / 2 + interference - edge_halfwidth
            for sign in (-1, 1):
                name = f"pad_edge_{index}_{sign}"
                edge = ET.SubElement(columns[sign + 1], "body", name=name, pos=f"0 {sign * edge_center} 0")
                ET.SubElement(edge, "joint", type="slide", axis=f"0 {-sign} 0", limited="true",
                              range="0 .008", stiffness=str(600. if cut_face else EDGE_STIFFNESS), damping="1.5")
                # A straight vertical flank bears on the rail through most of
                # the thickness. Rounded ends allow the strip to enter the lip.
                shape = (dict(type="capsule", size=f"{edge_halfwidth} {depth / 2 - 2 * edge_halfwidth}")
                         if cut_face else dict(type="ellipsoid", size=f"{length / 2} {edge_halfwidth} {depth * .40}"))
                ET.SubElement(edge, "geom", name=name, mass=str(mass * edge_fraction), **(contact | shape))
        for col in range(PADS_ACROSS):
            pad = ET.SubElement(columns[col], "body", name=f"pad_{index}_{col}", pos=f"0 {(col-1)*width} 0")
            if skin is not None:
                wy = np.maximum(0, 1 - np.abs(across - col))
                bind(pad.get("name"), x, (col - 1) * width, wx * wy * top)
            ET.SubElement(pad, "joint", type="slide", axis="0 0 1", range=f"{-pad_travel} 0",
                          stiffness=str(pad_stiffness), damping="5" if firm else "2", **stop)
            ET.SubElement(pad, "geom", name=f"pad_surface_{index}_{col}", size=f"{length/2} {width/2} {depth*.21}",
                          pos=f"0 0 {depth*.29}", mass=str(mass * .15 / PADS_ACROSS), **contact)
        return parent

    section(body, center)
    for direction in (-1, 1):
        parent = body
        for offset in range(1, center + 1):
            parent = section(parent, center + direction * offset, direction)
