"""Measure where the right hand's parts are relative to the commanded contact point, fingers open vs closed.

    .venv/bin/python -m sim.hand_geometry
Prints, in the tray frame (cm: along, inward, height above rim), the commanded point and the palm, index tip,
middle tip, thumb tip, for a few finger settings, with the hand held in free air above the near rim.
"""
import contextlib
import io

import numpy as np

import press
from sim.grasp import _set_fingers
from sim.grasp import SlabGeometry  # noqa: F401  (keeps import path warm)
from sim.plank_grasp import line_one
from sim.tnijdam_primitives import TnijdamPrimitives

PARTS = {"palm": "R_hand_base_link", "index tip": "R_index_intermediate", "middle tip": "R_middle_intermediate",
         "thumb tip": "R_thumb_distal", "thumb base": "R_thumb_proximal"}


def to_tray(cfg, p):
    return np.array([p[1] - cfg.shift, p[0] - cfg.standoff - press.TRAY["rim_width"], p[2] - cfg.rim_height - cfg.height_offset])


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        sim = TnijdamPrimitives(0.0, 0.0, 0.0)
    m, d, cfg = sim.robot.model, sim.robot.data, sim.cfg
    names = {b: m.body(b).name for b in range(m.nbody)}
    have = {k: v for k, v in PARTS.items() if v in names.values()}
    if len(have) < len(PARTS):
        print("hand bodies:", sorted(n for n in names.values() if n.startswith("R_")))
    target = np.array([-0.22, -0.10, 0.06])            # in front of the near rim, 6 cm above it
    ready = sim.layout["transit"][-1].copy()
    cands = press.candidates(sim.hand, sim.checker, cfg, "right", press.tray_point(cfg, *target), ready, ready,
                             np.random.default_rng(0), starts=24, twist=0.0)
    route = sim.checker.route(ready, cands[0], slab=False) or [cands[0]]
    sim.player.move(route, label="probe", speed=cfg.speed, settle=0.3)
    for label, kw in (("open", dict(value=0.0, thumb_pitch=0.0, thumb_yaw=1.0)),
                      ("open, thumb down", dict(value=0.0, thumb_pitch=0.6, thumb_yaw=1.3)),
                      ("closed 1.5", dict(value=1.5, thumb_pitch=0.5, thumb_yaw=1.0)),
                      ("closed 1.7, thumb 0.6", dict(value=1.7, thumb_pitch=0.6, thumb_yaw=1.3))):
        _set_fingers(sim, "right", hold_s=0.8, **kw)
        print(f"-- {label}   (commanded point {np.round(100 * target, 1)} cm)")
        for k, body in have.items():
            p = to_tray(cfg, d.xpos[m.body(body).id])
            rel = 100 * (p - target)
            print(f"   {k:11s} at {np.round(100 * p, 1)}  rel to commanded: along {rel[0]:+5.1f} inward {rel[1]:+5.1f} height {rel[2]:+5.1f}")
    sim.close()


if __name__ == "__main__":
    main()
