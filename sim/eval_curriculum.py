"""20-Setting Graduated Full-G1 Evaluation Curriculum (S01-S20, Groups A-G).

Diagnostic progression in single-scene full-G1 MuJoCo simulation (elliptic friction cone,
soft tray contacts, mixed deformable batt) that mirrors the exact 20 tape-marked settings
for physical Unitree G1 rig testing. Every setting is verified to keep corner overhang
<= 10.0 cm (STAND_CLEAR) for a 20 cm robot standoff.

Examples:
    .venv/bin/python -m sim.eval_curriculum --rig-card
    .venv/bin/python -m sim.eval_curriculum \
        --settings S01,S02,S04,S07,S11 \
        --policy runs/5090_live/v3_single_tight_pull_iter125.npz \
        --router heuristic --with-primitives \
        --face back --sweep-contact -0.02 --press-force 20.0 \
        --out-json runs/curriculum_scorecard.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sim.flexible_slab import SEGMENTS, add_flexible_slab
from sim.panel_scene import ASSETS, SLAB_TRAY_FRICTION, vec
import slab_policy


@dataclass(frozen=True)
class CurriculumSetting:
    setting_id: str
    code: str
    along_cm: float
    across_cm: float
    yaw_deg: float
    rig_setup: str
    friction: float | None = None  # None -> use CLI --friction (SLAB_TRAY_FRICTION)
    filled_tray: bool = False


@dataclass(frozen=True)
class CurriculumGroup:
    group_id: str
    tier_id: str
    name: str
    description: str
    settings: tuple[CurriculumSetting, ...]
    max_edge_pass_cm: float = 2.5
    require_zero_aborts: bool = False
    aliases: tuple[str, ...] = ()


STAND_CLEAR_CM = 10.0
SEATED_MAX_EDGE_CM = 2.5
SOFT_TRAY_SOLREF = "0.02 1.0"
SOFT_TRAY_SOLIMP = "0.3 0.95 0.02 0.5 2"


def corner_overhang_cm(along_cm: float, across_cm: float, yaw_deg: float) -> float:
    """Nearest-corner overhang beyond tray1's outer near edge (cm; positive = toward robot)."""
    yaw = np.radians(yaw_deg)
    nearest_y = (
        slab_policy.TARGET[1]
        + across_cm / 100.0
        - slab_policy.SLAB[0] * abs(np.sin(yaw))
        - slab_policy.SLAB[1] * abs(np.cos(yaw))
    )
    return float((-slab_policy.HALF_BLOCK - nearest_y) * 100.0)


CURRICULUM_GROUPS: tuple[CurriculumGroup, ...] = (
    CurriculumGroup(
        group_id="A",
        tier_id="L1",
        name="Group A: Pure Insertion & Wedging",
        description="Press sanity check, diagonal-wedging trap, and 1.0 cm along-cliff boundary",
        settings=(
            CurriculumSetting(
                "S01",
                "A_press_center",
                0.0,
                -1.2,
                0.8,
                "Ready press mark (0, -1.2 cm, +0.8 deg): near edge perched ~1.4 cm proud on rail — requires real 20 N press to seat flush.",
            ),
            CurriculumSetting(
                "S02",
                "A_wedge_trap",
                0.0,
                -3.0,
                0.0,
                "Near mark (-3 cm): batt centered along tray, shifted 3 cm toward robot (diagonal-wedging trap).",
            ),
            CurriculumSetting(
                "S03",
                "A_along_cliff",
                1.0,
                -1.5,
                1.5,
                "Cliff mark (+1 cm right, -1.5 cm near, +1.5 deg): exact 1.0 cm along-cliff boundary.",
            ),
        ),
        max_edge_pass_cm=2.0,
        require_zero_aborts=True,
        aliases=("L1_PRESS_READY", "GROUP_A", "A_PRESS"),
    ),
    CurriculumGroup(
        group_id="B",
        tier_id="L2",
        name="Group B: Pure Back Pull",
        description="Pure back offsets (along=0, yaw=0) testing pull-back over timber friction",
        settings=(
            CurriculumSetting(
                "S04",
                "B_pull_3cm",
                0.0,
                3.0,
                0.0,
                "Back +3 cm mark: centered along tray, 0 deg, shifted 3 cm away from robot onto far rail.",
            ),
            CurriculumSetting(
                "S05",
                "B_pull_6cm",
                0.0,
                6.0,
                0.0,
                "Back +6 cm mark: centered along tray, 0 deg, shifted 6 cm away from robot.",
            ),
            CurriculumSetting(
                "S06",
                "B_pull_10cm",
                0.0,
                10.0,
                0.0,
                "Back +10 cm mark: centered along tray, 0 deg, deep 10 cm back near far reach limit.",
            ),
        ),
        aliases=("L2_PULL_BACK", "GROUP_B", "B_PULL"),
    ),
    CurriculumGroup(
        group_id="C",
        tier_id="L3",
        name="Group C: Pure Front Push",
        description="Pure near offsets (along=0, yaw=0) up to max safe overhang (STAND_CLEAR=10 cm)",
        settings=(
            CurriculumSetting(
                "S07",
                "C_push_5cm",
                0.0,
                -5.0,
                0.0,
                "Near -5 cm mark: centered along tray, 0 deg, near edge flush with outer near rail.",
            ),
            CurriculumSetting(
                "S08",
                "C_push_8cm",
                0.0,
                -8.0,
                0.0,
                "Near -8 cm mark: centered along tray, 0 deg, overhanging 3 cm past outer near rail.",
            ),
            CurriculumSetting(
                "S09",
                "C_push_10cm",
                0.0,
                -10.0,
                0.0,
                "Near -10 cm mark: centered along tray, 0 deg, overhanging 5 cm past outer near rail.",
            ),
        ),
        aliases=("L3_PUSH_FORWARD", "GROUP_C", "C_PUSH"),
    ),
    CurriculumGroup(
        group_id="D",
        tier_id="L4",
        name="Group D: Pure Yaw Turn",
        description="Pure yaw skews (along=0) testing mild to hard CW/CCW turning without crooked jams",
        settings=(
            CurriculumSetting(
                "S10",
                "D_yaw_cw_6",
                0.0,
                -1.5,
                6.0,
                "Yaw +6 deg mark: centered along tray, -1.5 cm near, angled +6 deg CCW (needs CW turn).",
            ),
            CurriculumSetting(
                "S11",
                "D_yaw_ccw_11",
                0.0,
                -1.5,
                -11.0,
                "Yaw -11 deg mark: centered along tray, -1.5 cm near, angled -11 deg CW (couple_turn_ccw).",
            ),
            CurriculumSetting(
                "S12",
                "D_yaw_cw_16",
                0.0,
                1.0,
                16.0,
                "Yaw +16 deg mark: centered along tray, +1.0 cm back (overhang 9.7 cm <= 10 cm), angled +16 deg.",
            ),
        ),
        aliases=("L4_YAW_TURN", "GROUP_D", "D_YAW"),
    ),
    CurriculumGroup(
        group_id="E",
        tier_id="L5",
        name="Group E: Pure Along-Tray Slide",
        description="Pure lateral offsets (across=-1.5 cm, yaw=0) testing left/right symmetry to <= 1.0 cm cliff",
        settings=(
            CurriculumSetting(
                "S13",
                "E_along_r4",
                4.0,
                -1.5,
                0.0,
                "Along +4 cm right mark: 4 cm to robot's right, -1.5 cm near, 0 deg.",
            ),
            CurriculumSetting(
                "S14",
                "E_along_l7",
                -7.0,
                -1.5,
                0.0,
                "Along -7 cm left mark: 7 cm to robot's left, -1.5 cm near, 0 deg (symmetry check).",
            ),
            CurriculumSetting(
                "S15",
                "E_along_r11",
                11.0,
                -1.5,
                0.0,
                "Along +11 cm right mark: 11 cm to robot's right (past end rail), -1.5 cm near, 0 deg.",
            ),
        ),
        aliases=("L5_ALONG_SLIDE", "GROUP_E", "E_ALONG"),
    ),
    CurriculumGroup(
        group_id="F",
        tier_id="L6",
        name="Group F: Compound 3-DOF & Human Demo Matches",
        description="Multi-DOF compound starts including kneeling human demo booth_24 match",
        settings=(
            CurriculumSetting(
                "S16",
                "F_human_booth24",
                -4.5,
                3.6,
                -10.0,
                "booth_24 mark: 4.5 cm left, +3.6 cm back, -10 deg (kneeling human demo match).",
            ),
            CurriculumSetting(
                "S17",
                "F_near_diag",
                4.0,
                -2.5,
                12.0,
                "Near+CW mark: 4 cm right, -2.5 cm near (overhang 9.5 cm <= 10 cm), +12 deg.",
            ),
            CurriculumSetting(
                "S18",
                "F_back_diag",
                -5.0,
                6.0,
                -12.0,
                "Back+CCW mark: 5 cm left, +6 cm back, -12 deg (compound back + CCW + lateral).",
            ),
        ),
        aliases=("L6_COMPOUND_HARD", "GROUP_F", "F_COMPOUND"),
    ),
    CurriculumGroup(
        group_id="G",
        tier_id="L7",
        name="Group G: Stress & Scenario 2",
        description="High-friction timber stress test and Scenario 2 seam bridge over filled tray 2",
        settings=(
            CurriculumSetting(
                "S19",
                "G_high_mu",
                3.0,
                -4.5,
                10.0,
                "High-mu mark (mu=1.50): 3 cm right, -4.5 cm near (overhang 9.6 cm <= 10 cm), +10 deg.",
                friction=1.50,
            ),
            CurriculumSetting(
                "S20",
                "G_seam_s2",
                0.0,
                13.0,
                3.0,
                "Scenario 2 seam mark (mu=1.30, tray 2 filled): centered along, +13 cm back across seam, +3 deg.",
                friction=1.30,
                filled_tray=True,
            ),
            CurriculumSetting(
                "S21",
                "G_flat_bridge",
                0.0,
                28.0,
                0.0,
                "Flat bridge mark (0, +28 cm, 0 deg): batt lies completely flat halfway across both trays spanning the center seam.",
                friction=1.30,
            ),
        ),
        aliases=("L7_SEAM_BRIDGE", "L7_STRESS_SEAM", "GROUP_G", "G_STRESS"),
    ),
)


def _verify_all_overhangs() -> None:
    violations = []
    for grp in CURRICULUM_GROUPS:
        for s in grp.settings:
            oh = corner_overhang_cm(s.along_cm, s.across_cm, s.yaw_deg)
            if oh > STAND_CLEAR_CM + 1e-6:
                violations.append(f"{s.setting_id} ({s.code}): overhang={oh:.2f}cm > {STAND_CLEAR_CM:.1f}cm")
    if violations:
        raise AssertionError("Settings exceed G1 STAND_CLEAR=10cm: " + "; ".join(violations))


_verify_all_overhangs()


def _add_slab(body, dims, deformable, tendons, slab_model: str) -> str:
    """Attach the requested deformable slab model, preferring slab_model.add_mixed_slab for 'mix'."""
    if slab_model == "mix":
        try:
            import slab_model as sm

            if hasattr(sm, "add_mixed_slab"):
                sm.add_mixed_slab(body, dims, deformable, tendons=tendons)
                return "mix"
        except Exception as exc:
            print(
                f"[eval_curriculum] slab_model.add_mixed_slab unavailable ({exc}); falling back to biaxial-firm",
                flush=True,
            )
        add_flexible_slab(body, dims, deformable, tendons=tendons, slab_model="biaxial-firm")
        return "biaxial-firm"
    add_flexible_slab(body, dims, deformable, tendons=tendons, slab_model=slab_model)
    return slab_model


def add_curriculum_scene(
    cfg,
    slab_model: str = "mix",
    friction: float = SLAB_TRAY_FRICTION,
    filled_tray: bool = False,
):
    """Build the full-G1 curriculum scene with elliptic cone, soft tray contacts, and mixed batt."""
    dims = json.loads((ASSETS / "dimensions.json").read_text())
    resolved = {"slab_model": slab_model}

    def scene(root):
        option = root.find("option")
        if option is None:
            option = ET.SubElement(root, "option")
        option.set("cone", "elliptic")
        option.set("impratio", "10")

        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        if asset.find("material[@name='insulation']") is None:
            ET.SubElement(asset, "texture", name="insulation", type="2d", file=str(ASSETS / "insulation.png"))
            ET.SubElement(
                asset, "material", name="insulation", texture="insulation", texuniform="false", specular=".08"
            )

        world = root.find("worldbody")
        yaw = np.radians(cfg.yaw_deg)
        frame = ET.SubElement(
            world,
            "body",
            name="trays",
            pos=f"{cfg.standoff} {cfg.shift} 0",
            quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}",
        )
        width, length, rim = dims["outer_width"], dims["outer_length"], dims["rim_width"]
        depth, back = dims["cavity_depth"], dims["backing_thickness"]

        def box(name, centre, size, rgba, geom_friction=friction):
            ET.SubElement(
                frame,
                "geom",
                name=name,
                type="box",
                pos=" ".join(f"{v:.4f}" for v in centre),
                size=" ".join(f"{v / 2:.4f}" for v in size),
                rgba=rgba,
                contype="1",
                conaffinity="3",
                priority="1",
                friction=f"{geom_friction} .01 .001",
                solref=SOFT_TRAY_SOLREF,
                solimp=SOFT_TRAY_SOLIMP,
            )

        for index, offset in enumerate((0.0, width + cfg.tray_gap), start=1):
            timber, osb, rail_z = "0.86 0.74 0.52 1", "0.80 0.70 0.45 1", cfg.rim_height - depth / 2
            box(
                f"tray{index}_backing",
                (offset + width / 2, 0, cfg.rim_height - depth - back / 2),
                (width, length, back),
                osb,
            )
            box(f"tray{index}_near_rail", (offset + rim / 2, 0, rail_z), (rim, length, depth), timber)
            box(f"tray{index}_far_rail", (offset + width - rim / 2, 0, rail_z), (rim, length, depth), timber)
            for sign, end in ((-1, "right"), (1, "left")):
                box(
                    f"tray{index}_end_rail_{end}",
                    (offset + width / 2, sign * (length - rim) / 2, rail_z),
                    (dims["inner_width"], rim, depth),
                    timber,
                )

        if filled_tray:
            # Scenario 2: tray 2 already holds a seated batt flush with the rim top.
            tray2_offset = width + cfg.tray_gap
            box(
                "tray2_installed_batt",
                (tray2_offset + width / 2, 0.0, cfg.rim_height - depth / 2),
                (dims["inner_width"] - 0.004, dims["inner_length"] - 0.004, depth),
                "0.58 0.47 0.34 1",
                geom_friction=0.8,
            )

        slab_z = cfg.rim_height + depth / 2 + 0.015
        slab = ET.SubElement(
            world,
            "body",
            name="slab",
            pos=vec((cfg.standoff + width / 2, cfg.shift, slab_z)),
            quat=vec((np.sqrt(0.5), 0, 0, np.sqrt(0.5))),
        )
        ET.SubElement(slab, "freejoint", name="slab_free")
        deformable = root.find("deformable")
        if deformable is None:
            deformable = ET.SubElement(root, "deformable")
        tendons = root.find("tendon")
        if tendons is None:
            tendons = ET.SubElement(root, "tendon")
        resolved["slab_model"] = _add_slab(slab, dims, deformable, tendons, slab_model)

        for geom in slab.findall(".//geom[@type='box']"):
            geom.set("rgba", "0.62 0.50 0.36 1")
            geom.set("group", "0")

    return scene, resolved


def _build_edge_readers(model, dims):
    """Build 13-section (section_0..section_12) outer long-edge body pairs for true max_edge_cm."""
    every = {model.body(b).name for b in range(model.nbody)}
    strip_half = (dims["inner_width"] - 0.004) / 6.0  # half of one outer lane (width / 3 / 2)
    full_half = (dims["inner_width"] - 0.004) / 2.0

    for pattern in ("section_{}_{}", "section_{}_side{}"):
        pairs = []
        ok = True
        for i in range(SEGMENTS):
            n0, n2 = pattern.format(i, 0), pattern.format(i, 2)
            if n0 in every and n2 in every:
                pairs.append((model.body(n0).id, model.body(n2).id))
            else:
                ok = False
                break
        if ok:
            return "split", pairs, strip_half

    center = SEGMENTS // 2
    bodies = []
    for i in range(SEGMENTS):
        name = "slab" if i == center and f"section_{i}" not in every else f"section_{i}"
        bodies.append(model.body(name).id)
    return "single", bodies, full_half


def measure_max_edge_cm(model, data, edge_reader, seated_z: float) -> tuple[float, float]:
    """Return (max_edge_cm, min_edge_cm) across both long edges of all 13 sections above seated_z."""
    mode, items, half_w = edge_reader
    zs = []
    if mode == "split":
        for bid0, bid2 in items:
            y0 = data.xmat[bid0].reshape(3, 3)[:, 1]
            y2 = data.xmat[bid2].reshape(3, 3)[:, 1]
            p0 = data.xpos[bid0] - half_w * y0
            p2 = data.xpos[bid2] + half_w * y2
            zs.append(float(p0[2]))
            zs.append(float(p2[2]))
    else:
        for bid in items:
            y_axis = data.xmat[bid].reshape(3, 3)[:, 1]
            p0 = data.xpos[bid] - half_w * y_axis
            p2 = data.xpos[bid] + half_w * y_axis
            zs.append(float(p0[2]))
            zs.append(float(p2[2]))
    max_cm = (max(zs) - seated_z) * 100.0
    min_cm = (min(zs) - seated_z) * 100.0
    return max_cm, min_cm


def run_curriculum_setting(
    group: CurriculumGroup,
    setting: CurriculumSetting,
    policy,
    cfg,
    directory,
    wrist,
    hand,
    plan_checker,
    layout,
    sweeps: int,
    press_passes: int = 2,
    press_force: float = 20.0,
    default_friction: float = SLAB_TRAY_FRICTION,
    slab_model: str = "mix",
    router=None,
    skills=None,
    max_length: float | None = 0.18,
    record_out: Path | None = None,
) -> dict:
    import g1_arms as g
    import press

    t0 = time.monotonic()
    effective_friction = setting.friction if setting.friction is not None else default_friction
    oh_cm = corner_overhang_cm(setting.along_cm, setting.across_cm, setting.yaw_deg)

    recorder = None
    if record_out is not None:
        from viz import mjrr

        record_out.parent.mkdir(parents=True, exist_ok=True)
        mjrr.start(application=f"singelarity_curriculum_{setting.setting_id}", out=record_out, spawn=False)
        recorder = mjrr.Recorder(fps=30).install()

    scene_fn, resolved = add_curriculum_scene(
        cfg, slab_model=slab_model, friction=effective_friction, filled_tray=setting.filled_tray
    )
    robot = g.SimRobot(directory, scene_fn, viewer=False, fingers=cfg.sim_fingers, face=cfg.face)
    robot.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    robot.model.opt.impratio = 10.0

    dims = json.loads((ASSETS / "dimensions.json").read_text())
    tray1_center = np.array([cfg.standoff + dims["outer_width"] / 2, cfg.shift])
    seated_z = cfg.rim_height - dims["cavity_depth"] / 2.0
    slab_id = robot.model.body("slab").id
    slab_q = robot.model.joint("slab_free").qposadr[0]
    edge_reader = _build_edge_readers(robot.model, dims)

    yaw_world = np.pi / 2 + np.radians(setting.yaw_deg)
    slab_xy = tray1_center + np.array([setting.across_cm / 100.0, -setting.along_cm / 100.0])
    robot.data.qpos[slab_q : slab_q + 7] = (
        *slab_xy,
        cfg.rim_height + dims["cavity_depth"] / 2 + 0.01,
        np.cos(yaw_world / 2),
        0.0,
        0.0,
        np.sin(yaw_world / 2),
    )
    mujoco.mj_forward(robot.model, robot.data)
    for _ in range(250):
        mujoco.mj_step(robot.model, robot.data)

    def read_pose():
        pos = robot.data.xpos[slab_id][:2] - tray1_center
        rot = robot.data.xmat[slab_id].reshape(3, 3)
        world_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        return float(-pos[1]), float(pos[0]), float(slab_policy.wrap(world_yaw - np.pi / 2))

    def edge_metrics():
        return measure_max_edge_cm(robot.model, robot.data, edge_reader, seated_z)

    player = g.Player(robot, wrist, speed=cfg.speed)
    rng = np.random.default_rng(0)
    aborts = 0
    sweeps_done = 0

    start_pose = read_pose()
    start_max_edge, _ = edge_metrics()
    print(
        f"\n=== [Group {group.group_id}/{group.tier_id}] {setting.setting_id} ({setting.code}) "
        f"start=({setting.along_cm:+.1f},{setting.across_cm:+.1f})cm yaw={setting.yaw_deg:+.1f}deg "
        f"overhang={oh_cm:+.1f}cm mu={effective_friction:.2f} filled_tray={setting.filled_tray} | "
        f"settled=({start_pose[0]*100:+.1f},{start_pose[1]*100:+.1f})cm yaw={np.degrees(start_pose[2]):+.1f}deg "
        f"max_edge={start_max_edge:+.1f}cm slab={resolved['slab_model']} ===",
        flush=True,
    )

    player.engage()
    try:
        player.move(layout["transit"], label="transit")
    except g.Abort as exc:
        aborts += 1
        print(f"  transit abort: {exc}", flush=True)
        player.release()
        if recorder is not None:
            recorder.finish()
        final_pose = read_pose()
        max_edge_cm, min_edge_cm = edge_metrics()
        return {
            "setting": setting.setting_id,
            "code": setting.code,
            "group": group.group_id,
            "tier": group.tier_id,
            "group_name": group.name,
            "start": [setting.along_cm, setting.across_cm, setting.yaw_deg],
            "overhang_cm": round(oh_cm, 2),
            "friction": effective_friction,
            "filled_tray": setting.filled_tray,
            "rig_setup": setting.rig_setup,
            "aligned": False,
            "seated": False,
            "passed": False,
            "max_edge_cm": round(max_edge_cm, 2),
            "min_edge_cm": round(min_edge_cm, 2),
            "sweeps": 0,
            "aborts": aborts,
            "final_pose": [
                round(final_pose[0] * 100.0, 2),
                round(final_pose[1] * 100.0, 2),
                round(float(np.degrees(final_pose[2])), 2),
            ],
            "elapsed_s": round(time.monotonic() - t0, 2),
            "slab_model": resolved["slab_model"],
        }

    prev_pose, last_act = None, np.zeros(4, dtype=np.float32)
    aligned = False
    consecutive_aborts = 0
    recent_sweeps: list[dict] = []

    for k in range(1, sweeps + 1):
        pose = read_pose()
        cur_max_edge, cur_min_edge = edge_metrics()
        if (
            -5.0 <= cur_max_edge <= SEATED_MAX_EDGE_CM
            and cur_min_edge > -10.0
            and abs(pose[0]) < 0.25
            and abs(pose[1]) < 0.25
        ):
            print(f"sweep {k}: slab already seated (max_edge={cur_max_edge:+.1f}cm)!", flush=True)
            aligned = True
            break

        is_ready = slab_policy.ready_to_press(pose[:2], pose[2])
        active_pol = policy
        use_sample = False
        skill_label = ""

        if router is not None and skills:
            state = {
                "along_cm": pose[0] * 100.0,
                "across_cm": pose[1] * 100.0,
                "yaw_deg": float(np.degrees(pose[2])),
                "ready_to_press": is_ready,
                "sweeps_used": k - 1,
                "max_sweeps": sweeps,
                "consecutive_aborts": consecutive_aborts,
                "adjacent_tray_filled": setting.filled_tray,
                "recent_sweeps": recent_sweeps[-3:],
            }
            dec = router.route(state)
            print(
                f"  [router:{dec.source}] skill={dec.skill} conf={dec.confidence:.2f} "
                f"qual={dec.alignment_quality} sample={dec.use_stochastic_sample}",
                flush=True,
            )
            if dec.skill == "finish_press" and is_ready:
                print(f"sweep {k}: router -> finish_press!", flush=True)
                aligned = True
                break
            if dec.skill == "abort":
                print(f"sweep {k}: router -> abort ({dec.reason})", flush=True)
                break
            if dec.skill == "recover_hover":
                try:
                    player.target = player.robot.state()[0].copy()
                    player.move([layout["transit"][-1]], label="recover")
                except g.Abort:
                    aborts += 1
                    consecutive_aborts += 1
                continue

            dep_dir = str(REPO / "deployment")
            if dep_dir not in sys.path:
                sys.path.insert(0, dep_dir)
            from policies.router import PRIMITIVE_SKILLS

            if dec.skill in PRIMITIVE_SKILLS:
                from sim.motion_primitives import execute_primitive

                print(f"sweep {k}: [primitive:{dec.skill}] executing physical G1 primitive...", flush=True)
                sweeps_done += 1
                try:
                    pres = execute_primitive(dec.skill, player, hand, plan_checker, cfg, layout, pose, rng=rng)
                    after = read_pose()
                    consecutive_aborts = 0
                    recent_sweeps.append(
                        {
                            "skill": dec.skill,
                            "delta_along_cm": round((after[0] - pose[0]) * 100.0, 2),
                            "delta_across_cm": round((after[1] - pose[1]) * 100.0, 2),
                            "delta_yaw_deg": round(float(np.degrees(after[2] - pose[2])), 2),
                            "covered_cm": float(pres.get("covered_cm", 0.0)),
                            "stopped": pres.get("stopped"),
                        }
                    )
                    print(
                        f"  primitive {dec.skill} done -> pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm "
                        f"yaw={np.degrees(after[2]):+.1f}deg",
                        flush=True,
                    )
                except g.Abort as exc:
                    aborts += 1
                    consecutive_aborts += 1
                    recent_sweeps.append(
                        {"skill": dec.skill, "delta_along_cm": 0.0, "delta_across_cm": 0.0, "stopped": str(exc)}
                    )
                    print(f"  primitive abort: {exc}", flush=True)
                    try:
                        player.target = player.robot.state()[0].copy()
                        player.move([layout["transit"][-1]], label="recover")
                    except g.Abort:
                        pass
                prev_pose, last_act = pose, np.zeros(4, dtype=np.float32)
                continue

            active_pol = skills.get(dec.skill, policy)
            use_sample = dec.use_stochastic_sample
            skill_label = f"[{dec.skill}] "
        elif is_ready:
            print(f"sweep {k}: slab aligned -> ready_to_press!", flush=True)
            aligned = True
            break

        hist = (
            (np.zeros(4), np.zeros(2), 0.0)
            if prev_pose is None
            else (last_act, np.array(pose[:2]) - np.array(prev_pose[:2]), pose[2] - prev_pose[2])
        )
        choice = slab_policy.decide(
            active_pol,
            *pose,
            sweeps_left=1.0 - (k - 1) / float(max(sweeps, 1)),
            sample=use_sample,
            history=hist,
            max_length=max_length,
        )
        if "x" in choice:
            sweep = (choice["x"], choice["y"], choice["height_above_rim"], choice["heading"], choice["length"])
            use_bimanual = bool(choice.get("bimanual", False))
            on_top = bool(choice.get("on_top", False))
        else:
            best = max(choice["sweeps"], key=lambda s: float(s.get("length", 0.0)))
            sweep = (best["x"], best["y"], best["height_above_rim"], best["heading"], best["length"])
            use_bimanual = False
            on_top = bool(best.get("on_top", False))

        kind = ("two-hand " if use_bimanual else "") + ("drag" if on_top else "push")
        print(
            f"sweep {k}: {skill_label}{kind} start=({sweep[0]:+.2f},{sweep[1]:+.2f}) len={sweep[4]*100:.1f}cm",
            flush=True,
        )
        sweeps_done += 1
        try:
            planner = press.plan_bimanual_sweep if use_bimanual else press.plan_sweep
            planned = planner(hand, plan_checker, cfg, layout, sweep, rng)
            res = press.run_sweep(player, hand, cfg, planned)
            after = read_pose()
            consecutive_aborts = 0
            recent_sweeps.append(
                {
                    "skill": skill_label.strip("[] ") or "default",
                    "delta_along_cm": round((after[0] - pose[0]) * 100.0, 2),
                    "delta_across_cm": round((after[1] - pose[1]) * 100.0, 2),
                    "delta_yaw_deg": round(float(np.degrees(after[2] - pose[2])), 2),
                    "covered_cm": res["covered_cm"],
                    "stopped": res["stopped"],
                }
            )
            print(
                f"  G1 {res['side']} covered={res['covered_cm']}cm stopped={res['stopped']} -> "
                f"pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg",
                flush=True,
            )
        except g.Abort as exc:
            aborts += 1
            consecutive_aborts += 1
            recent_sweeps.append(
                {
                    "skill": skill_label.strip("[] ") or "default",
                    "delta_along_cm": 0.0,
                    "delta_across_cm": 0.0,
                    "stopped": str(exc),
                }
            )
            print(f"  planner abort: {exc}", flush=True)
            try:
                player.target = player.robot.state()[0].copy()
                player.move([layout["transit"][-1]], label="recover")
            except g.Abort:
                pass
        prev_pose, last_act = pose, np.asarray(choice["action"][:4], dtype=np.float32)

    if not aligned:
        pose = read_pose()
        aligned = slab_policy.ready_to_press(pose[:2], pose[2])

    cur_max_edge, cur_min_edge = edge_metrics()
    already_seated = -5.0 <= cur_max_edge <= SEATED_MAX_EDGE_CM and cur_min_edge > -10.0

    if aligned and not already_seated and press_passes > 0:
        print(f"Running {press_passes}x G1 finishing press pass (force={press_force:.0f}N)...", flush=True)
        press_layout = {**layout, "transit": [layout["transit"][-1]]}
        for p_idx in range(press_passes):
            try:
                press_results = press.run_pass(
                    player, wrist, cfg, press_layout, pause=lambda _: None, limit=press_force, hold=cfg.hold
                )
                after = read_pose()
                after_edge, _ = edge_metrics()
                print(
                    f"  pass {p_idx + 1} done ({len(press_results)} pts) -> "
                    f"pose=({after[0]*100:+.1f},{after[1]*100:+.1f})cm yaw={np.degrees(after[2]):+.1f}deg "
                    f"max_edge={after_edge:+.1f}cm",
                    flush=True,
                )
                if after_edge <= group.max_edge_pass_cm:
                    break
            except g.Abort as exc:
                aborts += 1
                print(f"  finishing press abort: {exc}", flush=True)
                break

    # Brief settle after final action so edge measurement reflects static rest.
    for _ in range(150):
        mujoco.mj_step(robot.model, robot.data)

    player.release()
    if recorder is not None:
        recorder.finish()
        print(f"Recorded curriculum episode -> {record_out}", flush=True)

    final_pose = read_pose()
    max_edge_cm, min_edge_cm = edge_metrics()
    in_cavity_xy = abs(final_pose[0]) < 0.25 and abs(final_pose[1]) < 0.25
    seated = bool(in_cavity_xy and -5.0 <= max_edge_cm <= SEATED_MAX_EDGE_CM and min_edge_cm > -10.0)
    passed = bool(
        in_cavity_xy
        and -5.0 <= max_edge_cm <= group.max_edge_pass_cm
        and min_edge_cm > -10.0
        and (not group.require_zero_aborts or aborts == 0)
    )

    return {
        "setting": setting.setting_id,
        "code": setting.code,
        "group": group.group_id,
        "tier": group.tier_id,
        "group_name": group.name,
        "start": [setting.along_cm, setting.across_cm, setting.yaw_deg],
        "overhang_cm": round(oh_cm, 2),
        "friction": effective_friction,
        "filled_tray": setting.filled_tray,
        "rig_setup": setting.rig_setup,
        "aligned": bool(aligned or seated),
        "seated": seated,
        "passed": passed,
        "max_edge_cm": round(max_edge_cm, 2),
        "min_edge_cm": round(min_edge_cm, 2),
        "sweeps": sweeps_done,
        "aborts": aborts,
        "final_pose": [
            round(final_pose[0] * 100.0, 2),
            round(final_pose[1] * 100.0, 2),
            round(float(np.degrees(final_pose[2])), 2),
        ],
        "elapsed_s": round(time.monotonic() - t0, 2),
        "slab_model": resolved["slab_model"],
    }


def all_settings() -> list[tuple[CurriculumGroup, CurriculumSetting]]:
    return [(grp, s) for grp in CURRICULUM_GROUPS for s in grp.settings]


def select_cases(tiers_spec: str, settings_spec: str | None) -> list[tuple[CurriculumGroup, CurriculumSetting]]:
    pairs = all_settings()
    if settings_spec:
        by_id = {s.setting_id.upper(): (g, s) for g, s in pairs}
        by_code = {s.code.upper(): (g, s) for g, s in pairs}
        ordered_ids = [s.setting_id.upper() for _, s in pairs]
        selected: list[tuple[CurriculumGroup, CurriculumSetting]] = []
        seen: set[str] = set()
        for raw_tok in settings_spec.split(","):
            tok = raw_tok.strip().upper()
            if not tok:
                continue
            if "-" in tok and tok.split("-", 1)[0].strip() in by_id:
                lo, hi = [p.strip() for p in tok.split("-", 1)]
                if lo not in by_id or hi not in by_id:
                    raise ValueError(f"Unknown setting range '{tok}'. Valid IDs: S01..S20")
                i0, i1 = ordered_ids.index(lo), ordered_ids.index(hi)
                if i0 > i1:
                    raise ValueError(f"Inverted setting range '{tok}'")
                for sid in ordered_ids[i0 : i1 + 1]:
                    if sid not in seen:
                        seen.add(sid)
                        selected.append(by_id[sid])
            else:
                pair = by_id.get(tok) or by_code.get(tok)
                if pair is None:
                    raise ValueError(f"Unknown setting '{tok}'. Valid IDs: {', '.join(ordered_ids)}")
                sid = pair[1].setting_id.upper()
                if sid not in seen:
                    seen.add(sid)
                    selected.append(pair)
        return selected

    if not tiers_spec or tiers_spec.strip().lower() == "all":
        return pairs

    by_group = {}
    for g in CURRICULUM_GROUPS:
        by_group[g.group_id.upper()] = g
        by_group[g.tier_id.upper()] = g
        by_group[g.name.upper()] = g
        for alias in g.aliases:
            by_group[alias.upper()] = g

    selected_groups: list[CurriculumGroup] = []
    for raw_tok in tiers_spec.split(","):
        tok = raw_tok.strip().upper()
        if not tok:
            continue
        if tok not in by_group:
            valid = ", ".join(f"{g.group_id}/{g.tier_id}" for g in CURRICULUM_GROUPS)
            raise ValueError(f"Unknown tier/group '{tok}'. Valid: {valid}, all")
        grp = by_group[tok]
        if grp not in selected_groups:
            selected_groups.append(grp)
    return [(g, s) for g in selected_groups for s in g.settings]


def format_rig_card_markdown(default_friction: float = SLAB_TRAY_FRICTION) -> str:
    """Print the physical tape-mark placement guide for testing all 20 settings on the real Unitree G1."""
    lines = [
        "### Unitree G1 Real-Rig Tape-Mark Placement Card (`S01`–`S20`)",
        "",
        "- **Standoff**: `20 cm` pelvis-to-outer-near-rail (`STAND_CLEAR <= 10.0 cm` verified for all 20 settings)",
        "- **Sign convention** (standing at outer long side facing tray): `+along` = robot's right, `+across` = away from robot, `+yaw` = CCW from above",
        "",
        "| Setting | Group | Name | Start `(along, across, yaw)` | Overhang | `mu` | Tray 2 | Physical Tape-Mark Setup |",
        "| --- | :---: | --- | --- | ---: | ---: | :---: | --- |",
    ]
    for grp, s in all_settings():
        mu = s.friction if s.friction is not None else default_friction
        oh = corner_overhang_cm(s.along_cm, s.across_cm, s.yaw_deg)
        start = f"({s.along_cm:+.1f} cm, {s.across_cm:+.1f} cm, {s.yaw_deg:+.1f}°)"
        t2 = "filled" if s.filled_tray else "empty"
        lines.append(
            f"| `{s.setting_id}` | `{grp.group_id}` (`{grp.tier_id}`) | `{s.code}` | {start} | "
            f"{oh:+.1f} cm | {mu:.2f} | {t2} | {s.rig_setup} |"
        )
    return "\n".join(lines)


def format_markdown_scorecard(
    results: list[dict],
    selected_pairs: list[tuple[CurriculumGroup, CurriculumSetting]],
    meta: dict,
) -> str:
    lines = [
        "### Full-G1 20-Setting Evaluation Curriculum Scorecard",
        "",
        f"- **Policy**: `{meta['policy']}` | **Router**: `{meta['router']}`"
        + (" (+primitives)" if meta["with_primitives"] else ""),
        f"- **Contact**: `face={meta['face']}`, `sweep_contact={meta['sweep_contact']:+.2f} m`, "
        f"`press_force={meta['press_force']:.1f} N`, `max_length={meta['max_length']:.2f} m`, "
        f"`slab_model={meta['slab_model']}`",
        "",
        "| Setting | Group | Aligned | Seated | `max_edge_cm` | Sweeps | Aborts | Final Pose `(along, across, yaw)` |",
        "| --- | :---: | :---: | :---: | ---: | ---: | ---: | --- |",
    ]
    for r in results:
        fp = r["final_pose"]
        pose_str = f"({fp[0]:+.1f} cm, {fp[1]:+.1f} cm, {fp[2]:+.1f}°)"
        aligned_str = "PASS" if r["aligned"] else "FAIL"
        seated_str = "PASS" if r["seated"] else "FAIL"
        setting_str = f"`{r['setting']}` (`{r['code']}`)"
        group_str = f"`{r['group']}`/`{r['tier']}`"
        lines.append(
            f"| {setting_str} | {group_str} | {aligned_str} | {seated_str} | "
            f"{r['max_edge_cm']:+.2f} | {r['sweeps']} | {r['aborts']} | {pose_str} |"
        )

    lines.extend(["", "**Per-Group Pass Summary**", ""])
    groups_present: list[CurriculumGroup] = []
    for g, _ in selected_pairs:
        if g not in groups_present:
            groups_present.append(g)

    total_passed = 0
    total_cases = 0
    for grp in groups_present:
        g_res = [r for r in results if r["group"] == grp.group_id]
        n_pass = sum(1 for r in g_res if r["passed"])
        n_seated = sum(1 for r in g_res if r["seated"])
        n_aligned = sum(1 for r in g_res if r["aligned"])
        total_passed += n_pass
        total_cases += len(g_res)
        rule = f"max_edge <= {grp.max_edge_pass_cm:.1f} cm" + (", 0 aborts" if grp.require_zero_aborts else "")
        lines.append(
            f"- **{grp.name}** (`{grp.tier_id}`): **{n_pass}/{len(g_res)}** passed "
            f"(aligned {n_aligned}/{len(g_res)}, seated {n_seated}/{len(g_res)}; rule: {rule})"
        )

    pct = (100.0 * total_passed / total_cases) if total_cases else 0.0
    lines.append(f"- **Overall**: **{total_passed}/{total_cases}** ({pct:.0f}%)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="20-Setting Graduated Full-G1 Evaluation Curriculum (S01-S20)")
    parser.add_argument(
        "--rig-card",
        "--list",
        dest="rig_card",
        action="store_true",
        help="Print the 20-setting physical tape-mark placement guide for the real Unitree G1 and exit",
    )
    parser.add_argument("--policy", type=Path, default=None, help="Trained .npz or .zip policy (defaults to deployment/slab.json)")
    parser.add_argument("--max-length", type=float, default=0.18, help="Sweep length cap (m)")
    parser.add_argument("--router", choices=("none", "heuristic", "decisions"), default="heuristic", help="Skill router mode")
    parser.add_argument("--with-primitives", action="store_true", help="Enable G1 motion primitives in the router")
    parser.add_argument("--face", choices=("back", "palm"), default="back", help="Hand contact face (default: back)")
    parser.add_argument("--sweep-contact", type=float, default=-0.02, help="Sweep contact offset along hand (m)")
    parser.add_argument("--press-force", type=float, default=20.0, help="Finishing press force limit (N)")
    parser.add_argument("--tiers", type=str, default="all", help="Comma-separated groups/tiers (e.g. A,B,C or L1,L2,L3) or 'all'")
    parser.add_argument("--settings", type=str, default=None, help="Comma-separated setting IDs or ranges (e.g. S01,S02,S04,S07,S11)")
    parser.add_argument("--sweeps", type=int, default=12, help="Max alignment sweeps per setting")
    parser.add_argument("--out-json", type=Path, default=REPO / "runs/curriculum_scorecard.json", help="Output JSON scorecard path")
    parser.add_argument("--record-dir", type=Path, default=None, help="Optional directory to save per-setting .rrd recordings")
    parser.add_argument("--model-dir", default=".build/palm-upload/inspire-hand-dfq", help="G1 + Inspire hand model directory")
    parser.add_argument("--press-passes", type=int, default=2, help="Max finishing press passes when aligned")
    parser.add_argument("--overpress", type=float, default=0.02, help="Finishing press depth below rim (m)")
    parser.add_argument("--inward", type=float, default=0.06, help="Finishing press inward distance from near inner face (m)")
    parser.add_argument("--friction", type=float, default=SLAB_TRAY_FRICTION, help="Default tray timber friction mu")
    parser.add_argument("--sim-fingers", type=float, default=None, help="Simulated finger curl (default: 1.4 for back, 0.35 for palm)")
    parser.add_argument("--slab-model", type=str, default="mix", help="Deformable slab model ('mix' or 'biaxial-firm')")
    args = parser.parse_args(argv)

    if args.rig_card:
        print(format_rig_card_markdown(default_friction=args.friction))
        return 0

    import g1_arms as g
    import press

    slab_cfg_path = REPO / "deployment/slab.json"
    slab_cfg = json.loads(slab_cfg_path.read_text()) if slab_cfg_path.is_file() else {}
    policy_path = args.policy or (REPO / slab_cfg["policy"] if "policy" in slab_cfg else None)
    if policy_path is None:
        parser.error("pass --policy or define 'policy' in deployment/slab.json")
    if not policy_path.is_absolute():
        policy_path = REPO / policy_path

    selected_pairs = select_cases(args.tiers, args.settings)
    sim_fingers = args.sim_fingers if args.sim_fingers is not None else (1.4 if args.face == "back" else 0.35)
    fingers_up = ("0", "15") if args.face == "back" else ("-15", "5")

    cfg = press.parse(
        [
            "sweep",
            "--face",
            args.face,
            "--sweep-contact",
            str(args.sweep_contact),
            "--fingers-up-deg",
            fingers_up[0],
            fingers_up[1],
            "--sim-fingers",
            str(sim_fingers),
            "--model-dir",
            args.model_dir,
            "--overpress",
            str(args.overpress),
            "--inward",
            str(args.inward),
            "--force",
            str(args.press_force),
        ]
    )
    directory = g.model_directory(cfg.model_dir)
    wrist = g.Body(directory, cfg.face)
    hand = g.Body(directory, cfg.face, along=cfg.sweep_contact)

    plan_checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    layout = press.plan(wrist, plan_checker, cfg)
    if layout is None:
        raise SystemExit("no clear transit layout")

    policy = slab_policy.load_policy(str(policy_path))
    router = None
    skills = None
    if args.router != "none":
        dep_dir = str(REPO / "deployment")
        if dep_dir not in sys.path:
            sys.path.insert(0, dep_dir)
        from policies.router import PRIMITIVE_SKILLS, build_router

        skills = {
            name: slab_policy.load_policy(str(REPO / path))
            for name, path in slab_cfg.get("skills", {}).items()
            if (REPO / path).is_file()
        }
        avail = list(skills.keys()) + (list(PRIMITIVE_SKILLS) if args.with_primitives else [])
        router = build_router({"router": {"mode": args.router, "timeout_s": 3.0}}, avail)

    results: list[dict] = []
    for grp, setting in selected_pairs:
        rec_path = (
            (args.record_dir / f"{grp.group_id}_{setting.setting_id}_{setting.code}.rrd")
            if args.record_dir is not None
            else None
        )
        res = run_curriculum_setting(
            group=grp,
            setting=setting,
            policy=policy,
            cfg=cfg,
            directory=directory,
            wrist=wrist,
            hand=hand,
            plan_checker=plan_checker,
            layout=layout,
            sweeps=args.sweeps,
            press_passes=args.press_passes,
            press_force=args.press_force,
            default_friction=args.friction,
            slab_model=args.slab_model,
            router=router,
            skills=skills,
            max_length=args.max_length,
            record_out=rec_path,
        )
        results.append(res)

    resolved_model = results[0]["slab_model"] if results else args.slab_model
    meta = {
        "policy": str(policy_path.relative_to(REPO)) if policy_path.is_relative_to(REPO) else str(policy_path),
        "router": args.router,
        "with_primitives": bool(args.with_primitives),
        "face": args.face,
        "sweep_contact": args.sweep_contact,
        "press_force": args.press_force,
        "max_length": args.max_length,
        "sweeps": args.sweeps,
        "slab_model": resolved_model,
        "settings": [s.setting_id for _, s in selected_pairs],
    }

    scorecard_md = format_markdown_scorecard(results, selected_pairs, meta)
    print("\n" + scorecard_md + "\n", flush=True)

    out_json = args.out_json if args.out_json.is_absolute() else (REPO / args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    groups_present: list[CurriculumGroup] = []
    for g, _ in selected_pairs:
        if g not in groups_present:
            groups_present.append(g)

    group_summary = {}
    for grp in groups_present:
        g_res = [r for r in results if r["group"] == grp.group_id]
        group_summary[grp.group_id] = {
            "tier": grp.tier_id,
            "name": grp.name,
            "passed": sum(1 for r in g_res if r["passed"]),
            "seated": sum(1 for r in g_res if r["seated"]),
            "aligned": sum(1 for r in g_res if r["aligned"]),
            "total": len(g_res),
        }
    payload = {
        "meta": meta,
        "group_summary": group_summary,
        "overall": {
            "passed": sum(1 for r in results if r["passed"]),
            "seated": sum(1 for r in results if r["seated"]),
            "aligned": sum(1 for r in results if r["aligned"]),
            "total": len(results),
        },
        "results": results,
        "markdown": scorecard_md,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote curriculum scorecard JSON -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
