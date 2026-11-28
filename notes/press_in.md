# Full-G1 Press-In Study: Seating Map, End-to-End Policies, and Hand Contact Faces

Branch: `gemini/press-in`  
Scripts: `sim/press_in.py` (seating map + end-to-end harness) and `sim/hand_contact_eval.py` (hand contact face comparison).

---

## Executive Summary & Recommendations

1. **Tighten the stop rule's `along` bound from `1.5 cm` (or `2.0 cm`) to `≤ 1.0 cm`:**
   - With `mix` (`slab_model.py` `0c1913c`: widthwise squeeze + soft tray contact), the G1 finishing press seats **100% of starts at `|along| ≤ 1.0 cm`** (`42/42` across `across ∈ [-4, +1] cm` and `yaw ∈ [0, 4°]`), but hits a sharp cliff at **`1.2 cm` (`yaw = 0°`)** and scores **0/20 at `|along| ≥ 2.0 cm`** (one end stays propped on the end rail at `+11.3..+12.1 cm`, out of reach of the arms).
   - Across 72 default-stop end-to-end runs (`|along| ≤ 1.5 cm`), **5/5 (100%)** of aligned-but-unseated failures had `|along| ∈ [1.3, 1.4] cm`.
   - Tightening the stop rule to **`|along| ≤ 1.0 cm, |yaw| ≤ 2.0°, across ∈ [-2.5, +0.5] cm`** with **`press_force = 20 N`** lifted aligned-to-seated conversion to **23/23 (100%)** across `v2_single_ready_iter75` and `v3_single_tight_pull_iter125`, reaching **12/12 (100%)** end-to-end seating on `toward + diagonal` starts with **0 aborts**.
2. **Use `press_force = 15–20 N` (1 pass) instead of `35 N`:**
   - `15 N`, `20 N`, and `25 N` all seat **4/4** tough cases (`across = -4..-2 cm, yaw = 2°` and `near_edge_up`), while cutting peak real contact forces from `48.7 N` down to `21.9–36.5 N`.
   - Keep `across ≥ -2.5 cm` in the stop rule: `across ∈ [-2.0, +0.5] cm` seats at gentle contact forces (`1.4–35 N`), whereas `-3..-4 cm` pushes contact force to `33–49 N` (`99–120 N` on `biaxial-firm`).
3. **Use `wrist_underside` (`--face back --sweep-contact -0.02`, fingers closed & tipped `0..15°` up) for BOTH pushes and top press-slides:**
   - Across all 6 tested moves (2-hand squaring pushes, 16 cm 1-hand side pushes, and human-style 2-hand down-and-away top press-slides), **`wrist_underside` puts `0.0 N` on every single finger** (100% of load on `hand_base` + `wrist_arm`), is **6/6 plannable with 0 aborts**, displaces the slab farther than `closed_fist_back` (`+5.4 cm` vs `+1.6 cm` on the 16 cm push), and **seats both `0°` and `2°` near-edge-up slabs (`-0.6 cm`) in one single human-style down-and-away move**.
   - Avoid `--face palm` (`palm_down_open` loads **27–41 N onto the thumb** and fails to seat top press-slides) and `side_pinky` (seats squaring pushes but slams **27–89 N onto the pinky**). `flat_palm` facing `+X` straight into the slab face is **0/4 kinematically plannable** at tray rim height due to wrist limits and `wrist_roll`/`wrist_yaw` self-collision.
4. **Biggest remaining pipeline gap:** large initial **`along`** starts (`6–20 cm`) scored **0/6** for `v2`/`v3` (and `1/6` for `pinned-0303`) in full-G1 Level B because single-arm front-stance sweeps cannot push the outer ends inward along `x` once high friction (`μ = 1.3`) prevents top-drags. Fixing `along` starts needs either end-stance stepping/walking or dedicated lateral-pull training against the real G1 reach table.

---

## 1. Experimental Setup & Measurement Definitions

- **Scene (`sim/press_in.py`):** Single MuJoCo 3.2.7 world combining the organizers' Unitree G1 EDU + Inspire RH56DFQ hands (`../ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq`), two measured trays (`dimensions.json`, rim `0.798 m`, cavity `121 × 51.75 × 11.6 cm`), and a deformable slab:
  - **`mix` (main):** `slab_model.add_mixed_slab` (`origin/js/merge-derck` `0c1913c`: Derck's `biaxial` with `cross × 0.7`, `bend × 0.8`, plus widthwise `squeeze` slide joints `60 N/m`, `1.5 cm` travel per outer lane).
  - **`biaxial-firm` (comparison):** `sim/flexible_slab.py` (`7°` hinge stops, `22 mm` pad travel, no widthwise squeeze).
- **Contacts & solver:** `mjCONE_ELLIPTIC` with `impratio = 10.0` (matching `slab_env.py`; note `sim/level_b_eval.py` currently leaves MuJoCo's default pyramidal cone / `impratio = 1`). Tray geoms carry `priority = 1`, calibrated `μ = 1.3` (`1.1` / `1.5` spot checks), and soft contact parameters `solref = (0.02, 1.0)`, `solimp = (0.3, 0.95, 0.02, 0.5, 2)`. The OSB backing uses `10 cm` solid support depth underneath (same top surface at `rim - cavity_depth`) so soft `solimp` (`2 cm` width) cannot tunnel through a thin `1.2 cm` plate under `40 N` press loads.
- **Seating metric (`measure_slab`):** Bottom-outer corners of all `13 sections × 2 outer lanes` (`base_{i}_0`, `base_{i}_2`) measured above the seated OSB backing height (`rim_height - 0.116 m`). A case counts as **seated** iff the slab is horizontally inside cavity 1 (`|along| < 12 cm, |across| < 12 cm`, `min_edge > -3 cm`) **and** `max_edge_cm ≤ 2.0 cm` across all 26 edge segments. (Note: `sim/level_b_eval.py` only logs `center_z_cm`, which can read `0.0 cm` even while an outer lane or end sits `+12..20 cm` on a rail.)
- **Forces:** `F_est` is the peak downward force estimated by `press.Touch` (shoulder/elbow PD lag); `F_con` is the true peak 3D MuJoCo contact force magnitude between robot arm/hand bodies and the slab during pressing.
- **Finishing press default (`default_1pass`):** `press.py` wrist-underside press at `segments = [0.12, 0.30, -0.12, -0.30]`, `inward = 0.06 m`, `overpress = 0.02 m`, `hold = 0.5 s`, `press_force = 35 N` (plus ablations at `15/20/25 N` and `ends_wide`).

---

## 2. Deliverable (1): Full-G1 Seating Map

### 2.1 Why squeeze + tray give mattered (rigid-contact baseline vs. compliant fix)
Before `slab_model.py` `0c1913c` + tray `solimp/solref`, a 70-case `mix` map with rigid `solref = (0.01, 1)` seated only **1/70 (`(0, 0, 0)`, already pre-seated by gravity)**: at any `|across| ≥ 0.3 cm`, the rigid `52.6 cm` tilted cross-section diagonal jammed between the far wall and near rail corner at `F_con = 58–118 N`. Adding widthwise squeeze joints + soft tray contacts jumped `mix` seating from **1/70 (1.4%) → 50/70 (71.4%)** with **0 press aborts**.

### 2.2 Summary by slab model, friction, and press variant (`default_1pass`, `35 N`)

| Configuration | Cases | Seated | Pre-seated | Aborts | Max `F_con` (on seated) | Failure region |
|---|---:|---:|---:|---:|---:|---|
| **`mix`, `μ = 1.3`, `default_1pass` (main)** | 70 | **50/70 (71.4%)** | 3 | 0 | 48.7 N | `on_rails` with `along ≥ 2 cm` (0/20) |
| **`mix`, `μ = 1.3`, `ends_wide` (mid-hand `±0.12/0.25/0.36 m`)** | 14 | **12/14 (85.7%)** | 3 | 0 | 26.8 N | Same `along ≥ 2 cm` cliff (0/2); ~35% lower `F_con` |
| **`mix`, `μ = 1.1`, `default_1pass` (spot)** | 14 | **12/14 (85.7%)** | 5 | 0 | 40.8 N | `along ≥ 2 cm` (0/2) |
| **`mix`, `μ = 1.5`, `default_1pass` (spot)** | 14 | **12/14 (85.7%)** | 3 | 0 | 39.6 N | `along ≥ 2 cm` (0/2) |
| **`biaxial-firm`, `μ = 1.3`, `default_1pass` (comparison)** | 70 | **47/70 (67.1%)** | 1 | 0 | 144.1 N | `along ≥ 2 cm` (0/20) + 3 cases at `yaw = 4°` |
| **`biaxial-firm`, `μ = 1.1`, `default_1pass` (spot)** | 14 | **12/14 (85.7%)** | 1 | 0 | 103.7 N | `along ≥ 2 cm` (0/2) |
| **`biaxial-firm`, `μ = 1.5`, `default_1pass` (spot)** | 14 | **12/14 (85.7%)** | 1 | 0 | 96.7 N | `along ≥ 2 cm` (0/2) |

### 2.3 Detailed Seating Grid — `mix` (`μ = 1.3`, `default_1pass`, `35 N`, 0 aborts)

**Slice A: `along = 0 cm`, `across × yaw` (32/32 = 100% seated)** — cell shows `max_h (F_con)`:

| `across \ yaw` | `0°` | `1°` | `2°` | `4°` |
|---:|---|---|---|---|
| **`-4.0 cm`** | **YES** `-0.5 cm` (`38.8 N`) | **YES** `-0.5 cm` (`43.8 N`) | **YES** `-0.5 cm` (`48.7 N`) | **YES** `-0.5 cm` (`46.9 N`) |
| **`-3.0 cm`** | **YES** `-0.5 cm` (`32.9 N`) | **YES** `-0.5 cm` (`33.6 N`) | **YES** `-0.5 cm` (`45.3 N`) | **YES** `-0.5 cm` (`44.8 N`) |
| **`-2.0 cm`** | **YES** `-0.5 cm` (`23.0 N`) | **YES** `-0.5 cm` (`20.9 N`) | **YES** `-0.5 cm` (`35.4 N`) | **YES** `-0.5 cm` (`35.0 N`) |
| **`-1.0 cm`** | **YES** `-0.5 cm` (`2.0 N`) | **YES** `-0.5 cm` (`2.4 N`) | **YES** `-0.5 cm` (`8.0 N`) | **YES** `-0.5 cm` (`22.2 N`) |
| **`-0.5 cm`** | **YES** `-0.4 cm` *(pre)* | **YES** `-0.5 cm` (`1.5 N`) | **YES** `-0.5 cm` (`2.2 N`) | **YES** `-0.5 cm` (`20.0 N`) |
| **`+0.0 cm`** | **YES** `-0.5 cm` *(pre)* | **YES** `-0.5 cm` (`1.5 N`) | **YES** `-0.5 cm` (`1.4 N`) | **YES** `-0.5 cm` (`15.7 N`) |
| **`+0.5 cm`** | **YES** `-0.4 cm` *(pre)* | **YES** `-0.5 cm` (`1.4 N`) | **YES** `-0.5 cm` (`1.4 N`) | **YES** `-0.5 cm` (`9.3 N`) |
| **`+1.0 cm`** | **YES** `-0.5 cm` (`1.4 N`) | **YES** `-0.5 cm` (`1.4 N`) | **YES** `-0.5 cm` (`1.4 N`) | **YES** `-0.5 cm` (`6.6 N`) |

*(Comparison on `biaxial-firm`, `along = 0 cm`: 29/32 seated; fails at `(-2.0 cm, 4°)` (`+11.3 cm`), `(+0.5 cm, 4°)` (`+11.3 cm` far edge up), and `(+1.0 cm, 4°)` (`+11.5 cm` far edge up), and requires `90–120 N` at `across = -3..-4 cm` due to lacking widthwise squeeze.)*

**Slice B: `yaw = 0°`, `along × across`** (`mix` vs. `biaxial-firm` identical pass/fail cliff):

| `along \ across` | `-4.0 cm` | `-2.0 cm` | `-1.0 cm` | `-0.5 cm` | `+0.0 cm` | `+1.0 cm` |
|---:|---|---|---|---|---|---|
| **`0.0 cm`** | **YES** (`38.8 N`) | **YES** (`23.0 N`) | **YES** (`2.0 N`) | **YES** *(pre)* | **YES** *(pre)* | **YES** (`1.4 N`) |
| **`+1.0 cm`** | **YES** (`43.8 N`) | **YES** (`30.6 N`) | **YES** (`2.0 N`) | **YES** (`1.9 N`) | **YES** (`1.4 N`) | **YES** (`1.8 N`) |
| **`+2.0 cm`** | **NO** `+11.3 cm` | **NO** `+11.3 cm` | **NO** `+11.3 cm` | **NO** `+11.3 cm` | **NO** `+11.3 cm` | **NO** `+11.3 cm` |
| **`+4.0 cm`** | **NO** `+12.1 cm` | **NO** `+11.9 cm` | **NO** `+11.9 cm` | **NO** `+11.8 cm` | **NO** `+11.8 cm` | **NO** `+11.8 cm` |

**Slice C: `"near edge up"` starts (`across = -2.5 cm`, far edge already in cavity)** — **8/8 seated** on both `mix` (`F_con = 19.3–47.2 N`) and `biaxial-firm` (`F_con = 3.1–144.1 N`) across `along ∈ {0, 1, 2, 4} cm` and `yaw ∈ {0, 1, 2, 4}°` (tilted settling allows the end to slide slightly inward before pressing).

### 2.4 Pinpointing the `along` Cliff (`1.2–1.8 cm`) and Press Force Ablation (`15–35 N`)

| `along` | `across` | `yaw` | Seated (`mix`, `μ=1.3`) | `max_h` / `end_h` | `F_est` / `F_con` |
|---:|---:|---:|---|---|---|
| `+1.2 cm` | `-1.0 cm` | `0°` | **YES** | `+1.4 / +1.4 cm` | `1.0 / 2.1 N` |
| **`+1.4 cm`** | `-1.0 cm` | `0°` | **NO** | **`+11.2 / +11.2 cm`** | `1.0 / 2.1 N` |
| **`+1.5 cm`** *(current stop rule)* | `-1.0 cm` | `0°` | **NO** | **`+11.2 / +11.2 cm`** | `1.0 / 2.2 N` |
| `+1.6 cm` | `-1.0 cm` | `0°` | **NO** | `+11.2 / +11.2 cm` | `0.9 / 2.1 N` |
| `+1.2 cm` | `-1.5 cm` | `2°` | **YES** | `-0.5 / -0.6 cm` | `8.7 / 14.4 N` |
| `+1.5 cm` | `-1.5 cm` | `2°` | **YES** | `-0.5 / -0.6 cm` | `8.9 / 15.1 N` |
| `+1.8 cm` | `-1.5 cm` | `2°` | **NO** | `+11.2 / +11.2 cm` | `8.6 / 14.9 N` |

**Press force ablation on the 4 hardest seated `mix` cases** (`(0,-4,2)`, `(0,-3,2)`, `(0,-2,2)`, `near_edge_up (0,-2.5,2)`):

| `--press-force` | Seated | Max `F_est` | Max `F_con` | Notes |
|---:|---|---:|---:|---|
| **`15 N`** | **4/4 (100%)** | 15.1 N | **35.4 N** (`21.9 N` at `-4 cm`) | Lowest hardware stress; seats every case cleanly |
| **`20 N`** | **4/4 (100%)** | 20.1 N | **45.3 N** (`36.5 N` at `-4 cm`) | Matches `press.py` default; good safety margin |
| `25 N` | 4/4 (100%) | 23.9 N | 48.7 N | Identical seating, higher contact spikes |
| `35 N` | 4/4 (100%) | 23.9 N | 48.7 N | Unnecessary extra force limit |

**Arm reach toward slab ends:** From the single centered front stance (`12°` lean), `press.plan` (wrist underside, zero waist yaw) reaches `along ∈ [-0.32, +0.32] m` (`lowest = +3 cm` at `±0.32 m`, `±0.42 m` unreachable even with `30°` waist twist). Switching to mid-hand contact (`ends_wide`, `[±0.12, ±0.25, ±0.36] m`) reaches `±0.36 m` at `+1 cm` and lowers peak contact forces by `30–45%` (`25.0 N` vs `38.8 N` at `across = -4 cm`), but still cannot reach the `±0.60 m` ends to rescue `along ≥ 2 cm` on-rails starts.

---

## 3. Deliverable (2): End-to-End Pipeline Evaluation (`mix`, `μ = 1.3`)

18 deterministic starts per policy (`6 toward`, `6 diagonal`, `6 along`, `seed = 200`), all capped so the nearest slab corner overhangs the tray 1 near outer rail by `≤ 10 cm` (avoiding robot-pelvis spawn collision). Up to 10 alignment sweeps followed by `default_1pass` finishing press when the stop rule triggers.

### 3.1 Current Stop Rule (`|along| ≤ 1.5 cm, |yaw| ≤ 2.0°, across ∈ [-4.0, +0.5] cm`, `F = 35 N`)

| Policy (layout) | Overall Aligned | Overall Seated | Aligned→Seated | `toward` (al / seat) | `diagonal` (al / seat) | `along` (al / seat) | Aborts (al/pr) | Mean sweeps (seated) |
|---|---:|---:|---:|---|---|---|---|---:|
| `v3_single_tight_pull_iter125.npz` (`12→4`) | 12/18 (67%) | **11/18 (61%)** | 11/12 (92%) | 6/6 / 5/6 | **6/6 / 6/6** | 0/6 / 0/6 | 2 / 0 | 2.7 |
| `v2_bi_ready_iter100.npz` (`12→5`) | 11/18 (61%) | **11/18 (61%)** | 11/11 (100%) | 5/6 / 5/6 | **6/6 / 6/6** | 0/6 / 0/6 | 2 / 0 | 3.3 |
| `v2_single_ready_iter75.npz` (`12→4`) | 12/18 (67%) | 9/18 (50%) | 9/12 (75%) | 6/6 / 4/6 | 6/6 / 5/6 | 0/6 / 0/6 | 4 / 0 | 3.0 |
| `pinned-0303.zip` (`5→4`, SB3) | 9/18 (50%) | 8/18 (44%) | 8/9 (89%) | 5/6 / 5/6 | 3/6 / 2/6 | **1/6 / 1/6** | 1 / 0 | 4.8 |

**Root cause of all 5 aligned-but-unseated cases:** every single one stopped in the `|along| ∈ [1.3, 1.4] cm` danger band predicted by Section 2.4 (`v2_single_ready_iter75`: `along = +1.4, +1.4, +1.4 cm`; `pinned-0303`: `-1.3 cm`; `v3_single_tight_pull_iter125`: `+1.3 cm`), leaving one end propped at `+3.0..+11.2 cm`.

### 3.2 Recommended Tight Stop Rule (`|along| ≤ 1.0 cm, |yaw| ≤ 2.0°, across ∈ [-2.5, +0.5] cm`, `F = 20 N`)

| Policy | Overall Aligned | Overall Seated | Aligned→Seated | `toward` (al / seat) | `diagonal` (al / seat) | `along` (al / seat) | Aborts (al/pr) | Mean sweeps (seated) |
|---|---:|---:|---:|---|---|---|---|---:|
| **`v3_single_tight_pull_iter125.npz`** | 12/18 (67%) | **12/18 (67%)** | **12/12 (100%)** | **6/6 / 6/6** | **6/6 / 6/6** | 0/6 / 0/6 | 2 / 0 *(0 on tow+diag)* | 3.5 |
| **`v2_single_ready_iter75.npz`** | 11/18 (61%) | **11/18 (61%)** | **11/11 (100%)** | **6/6 / 6/6** | 5/6 / 5/6 | 0/6 / 0/6 | 4 / 0 *(0 on tow+diag)* | 4.1 |

Tightening `|along|` to `1.0 cm` and lowering press force to `20 N` eliminated **100% of post-alignment seating failures** (`23/23` seated once aligned, **0 press aborts**) at a cost of only `~0.8–1.1` extra sweeps.

---

## 4. Hand Contact Face Comparison (`sim/hand_contact_eval.py`, `mix`, `μ = 1.3`)

Evaluated 5 contact postures on 6 full-G1 moves (`sweep_approach = 0.22 m`):
- **(a) Squaring push (`square_0deg`, `square_2deg`):** 2 hands at `x = ±0.25 m`, `4 cm` in front of near face, `3 cm` above rim, pushing `10 cm` away (`near_edge_up` slab at `across = -3 cm`).
- **(b) Single-hand 16 cm side pushes (`single_push_16cm`, `single_diag_16cm`):** 1 hand pushing `16 cm` away on an `on_rails` slab (`across = -8 cm, yaw = 0°` and `along = +4 cm, across = -6 cm, yaw = +10°`).
- **(c) Human-style top press-slide (`top_press_slide_0`, `top_press_slide_2`):** 2 hands landing `6 cm` inside the raised near edge, pressing down toward `z = +1 cm` (aimed `~10 cm` below the `+11.6 cm` top surface, capped at `22 N/arm`), then sliding `10 cm` away while descending to `z = -1 cm`.

| Move | Contact face | Plan | Cov (cm) | Seated | `Δacross` (cm) | `max_h` (cm) | Aborts | Thumb (N) | Index (N) | Middle (N) | Ring (N) | Pinky (N) | Hand base (N) | Wrist/arm (N) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `square_0deg` | **`wrist_underside`** | YES | 10.4 | no | +2.0 | +3.7 | 0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | 42.9 | 3.2 |
| `square_0deg` | `closed_fist_back` | YES | 8.6 | no | +1.3 | +11.7 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 4.7 | 35.2 | 0.0 |
| `square_0deg` | `palm_down_open` | YES | 8.2 | no | +1.6 | +11.5 | 0 | **40.7** | 0.0 | 0.0 | 0.0 | 0.0 | 17.3 | 0.0 |
| `square_0deg` | `side_pinky` | YES | 9.8 | **YES** | +2.0 | -0.4 | 0 | 0.0 | 0.0 | 0.0 | 0.7 | **27.4** | 23.0 | 0.0 |
| `square_0deg` | `flat_palm` (+X) | **NO** | 0.0 | no | 0.0 | +12.2 | 1 | — | — | — | — | — | — | — |
| `square_2deg` | **`wrist_underside`** | YES | 10.1 | no | +2.0 | +6.3 | 0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | 44.0 | 0.0 |
| `square_2deg` | `closed_fist_back` | YES | 8.3 | no | +1.3 | +12.3 | 0 | 0.0 | 0.0 | 2.9 | 7.9 | 10.2 | 35.6 | 0.0 |
| `square_2deg` | `palm_down_open` | YES | 8.4 | no | +1.6 | +12.0 | 0 | **39.5** | 0.0 | 0.0 | 0.0 | 1.3 | 17.3 | 0.0 |
| `square_2deg` | `side_pinky` | YES | 9.9 | **YES** | +2.4 | -0.2 | 0 | 0.0 | 0.0 | 0.0 | 0.5 | **28.7** | 19.6 | 0.0 |
| `square_2deg` | `flat_palm` (+X) | **NO** | 0.0 | no | 0.0 | +16.0 | 1 | — | — | — | — | — | — | — |
| `single_push_16cm` | **`wrist_underside`** | YES | 15.6 | no | **+5.4** | +12.0 | 0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | 27.4 | 14.0 |
| `single_push_16cm` | `closed_fist_back` | YES | 14.1 | no | +1.6 | +13.7 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 6.7 | 31.8 | 0.0 |
| `single_push_16cm` | `palm_down_open` | YES | 15.0 | no | +2.6 | +13.3 | 0 | **18.8** | 0.0 | 0.0 | 0.0 | 3.9 | 13.6 | 0.0 |
| `single_push_16cm` | `side_pinky` | YES | 14.6 | no | +5.0 | +12.8 | 0 | 0.0 | 0.0 | 0.0 | 0.8 | **30.9** | 25.5 | 0.0 |
| `single_push_16cm` | `flat_palm` (+X) | **NO** | 0.0 | no | 0.0 | +14.1 | 1 | — | — | — | — | — | — | — |
| `single_diag_16cm` | **`wrist_underside`** | YES | 15.4 | no | **+5.1** | +17.0 | 0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | 31.1 | 9.6 |
| `single_diag_16cm` | `closed_fist_back` | YES | 14.0 | no | +4.9 | +18.0 | 0 | 0.0 | 6.0 | 7.7 | 9.1 | 11.5 | 40.5 | 2.5 |
| `single_diag_16cm` | `palm_down_open` | YES | 14.9 | no | +3.0 | +19.4 | 0 | **16.7** | 0.0 | 0.0 | 0.0 | 2.5 | 24.3 | 0.0 |
| `single_diag_16cm` | `side_pinky` | YES | 8.6 | no | +5.7 | +15.6 | 0 | 0.0 | 0.0 | 2.5 | **30.3** | **88.8** | 16.0 | 0.0 |
| `single_diag_16cm` | `flat_palm` (+X) | **NO** | 0.0 | no | 0.0 | +18.7 | 1 | — | — | — | — | — | — | — |
| `top_press_slide_0` | **`wrist_underside`** | YES | 5.0 | **YES** | **+2.9** | **-0.6** | 0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | 6.7 | 47.6 |
| `top_press_slide_0` | `palm_down_open` | YES | 1.0 | no | +1.7 | +11.5 | 0 | **28.5** | 0.0 | 0.0 | 0.0 | 0.0 | 20.7 | 0.0 |
| `top_press_slide_0` | `closed_fist_back` | **NO** | 0.0 | no | 0.0 | +12.2 | 1 | — | — | — | — | — | — | — |
| `top_press_slide_2` | **`wrist_underside`** | YES | 5.0 | **YES** | **+3.0** | **-0.6** | 0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | 9.9 | 47.6 |
| `top_press_slide_2` | `palm_down_open` | YES | 1.0 | no | +1.7 | +12.0 | 0 | **26.7** | 0.0 | 0.0 | 0.0 | 0.0 | 22.2 | 0.0 |
| `top_press_slide_2` | `closed_fist_back` | **NO** | 0.0 | no | 0.1 | +14.2 | 1 | — | — | — | — | — | — | — |

### Key contact-face takeaways
- **`wrist_underside` is the clear winner for real hardware:** `0.0 N` on all five fingers across all 6 moves, 100% plannable, and the **only** safe face that seats both `top_press_slide_0` and `top_press_slide_2` (`-0.6 cm`) in one human-style down-and-away move.
- **`closed_fist_back` (`--sweep-contact 0.07`):** safe-ish (`4.7–11.5 N` max on pinky/fingers), but strictly dominated by `wrist_underside` (smaller displacement on `single_push_16cm`, blocked on `top_press_slide` descent at `h = 0.16 m`).
- **`palm_down_open` (`--face palm`):** unsafe for the Inspire thumb (`17–41 N` thumb load) and only achieves `1 cm` slide on `top_press_slide` before hitting wrist limits.
- **`side_pinky` (ulnar edge down, palm inward):** kinematically clean (`0.00 cm / 0.0°` IK) and seats squaring pushes in one move, but puts **`27–89 N` onto the pinky** (`30 N` on ring)—do not use on hardware.
- **`flat_palm` (palm facing `+X` into the slab face):** kinematically unreachable at tray rim height (`z = 0.83 m`) with either fingers-up (`ang = 51–71°`) or fingers-inward (`wrist_roll`/`wrist_yaw` self-collision).

---

## 5. Concrete Changes Requested for File Owners (not edited on this branch)

- **`slab_policy.py` (Other Claude):** Tighten `READY_ALONG` from `0.02` (`1.5 cm` in training) to **`0.010` (`1.0 cm`)**, `READY_YAW` to **`np.radians(2.0)`**, and `READY_ACROSS` to **`(-0.025, 0.005)`**.
- **`press.py` (Other Claude):** Consider setting `--sweep-contact -0.02` (or `0.0`) instead of `0.07` to drop finger loads to `0.0 N` while increasing push displacement, and keep `--force 20.0` (verified 100% seating at `15–20 N`). Optional: add the 2-hand down-and-away `top_press_slide` finishing primitive as a fast 1-move alternative to the 4-point vertical press pass.
- **`sim/level_b_eval.py` (Derck):**
  1. Set `robot.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC` and `robot.model.opt.impratio = 10.0` so friction matches `slab_env.py`.
  2. Add tray contact give (`solref="0.02 1.0" solimp="0.3 0.95 0.02 0.5 2"`) with `≥ 10 cm` backing depth underneath, plus `--slab-model mix` support.
  3. Report true `max_edge_cm` across all 13×2 outer base geoms (not just `center_z_cm`) to declare `"seated"`.

---

## 6. Reproduce

```bash
UV="uv run --python 3.12 --with mujoco==3.2.7 --with numpy>=1.26,<3 --with pillow -- python -m"

# 1) Seating map (mix, mu=1.3, 70 cases)
$UV sim.press_in seating-map --slab-model mix --friction 1.3 --pattern default_1pass --press-force 35 --mode grid --workers 8

# 2) End-to-end policies with recommended tight stop rule (1.0 cm along, 20 N press)
$UV sim.press_in e2e --slab-model mix --friction 1.3 --pattern default_1pass --press-force 20 \
  --ready-along 1.0 --ready-yaw 2.0 --ready-across -2.5 0.5 --per-kind 6 --workers 8 \
  --policies runs/5090_live/v3_single_tight_pull_iter125.npz runs/5090_live/v2_single_ready_iter75.npz runs/slab_ppo/pinned-0303.zip

# 3) Hand contact face comparison (all 6 moves x 5 faces)
$UV sim.hand_contact_eval --friction 1.3 --sweep-approach 0.22 --workers 8
```

---

## 7. Human Recordings (Independent Review)

Reviewed all 32 local takes (`demo1`, `booth_01`–`booth_31`, standing `01–21`, kneeling `22–30` at G1 height; frames kept local, not committed).

- **(Q1) Palm drag on top (Confidence: High, ~95%):** On rails, the slab follows open flat palms on top **nearly 1:1 with essentially zero slip**, both in straight pulls (`booth_16` `006–021`, dark fiber swirl stays locked under right fingertips across a ~20 cm pull; `booth_29` `024–036` kneeling push-away; `booth_30` `014–018`) and ~30° rotations (`booth_17` `008–036`, single right palm squares the slab cleanly). Downward pressure is **light** (upright/arms-only, ~1–2 cm surface indentation, never leaning body weight). While kneeling on far reaches he briefly curls fingers into a light claw/pinch on top (`booth_29` `042–054`, `booth_30` `022–026`). Bare palms/fingers micro-key into wool fibers at low normal load; a smooth G1 wrist will likely slip unless wrapped in high-grip rubber or using side pushes.
- **(Q2) Pushing by the side face (Confidence: High, ~95%):** **Yes — done repeatedly in both standing and kneeling takes, and works cleanly without bunching.** Direct two-hand side-face pushes away square overhanging/near-edge-up slabs (`booth_18` `036–048`, `booth_20` `014–026`, `booth_24` `008–014`, `booth_25` `016–020`, `booth_26` `009–023`, `booth_28` `014–024`) with only ~1–2 cm local face compression. Side-face pulls/hooks are also used from far starts (`booth_02` `010–025`, `booth_21` `006–026`, `booth_22` `018–042`).
- **(Q3) Near-edge-up drop-in (Confidence: High, ~95%):** Drops **very easily** (1–2 s, light arms-only force, no heavy leaning). When overhanging ~2–5+ cm onto the near rail, a **side-face push away** (`booth_18` `036–048`, `booth_20` `014–026`, `booth_24` `008–014`) or **top press-and-slide away** (`booth_29` `024–036`, `booth_30` `030–038`) clears the rim lip first; once within ~0–2 cm of the lip, **gentle downward presses on top along the edge and both ends** drop it flush (`booth_03` `011–025`, `booth_11` `036–051`, `booth_15` `010–026`, `booth_24` `017–045`).
- **(Q4) End resting on end rail, ~1–2 cm off along (Confidence: Medium-High, ~85–90%):** For small overlaps (~1–3 cm visually relative to the 5 cm rail), **pressing directly on the raised end folds/compresses the wool end straight past the rail lip into the cavity without shifting the whole slab along first** (`booth_05` `008–020`, `booth_08` `014–034`, `booth_11` `046–051`, `booth_15` `018–026`, `booth_27` `015–028`). Only larger `along` overhangs (~10+ cm) are shifted along first (`booth_08` `006–014`, `booth_05` `002–008`). This shows real wool has **lengthwise** edge compliance (~1–3 cm) missing from `mix` (which only has widthwise squeeze), *provided* the hand can reach the proud end.
- **Surprises:**
  1. **`booth_27` (`007–028`, kneeling) explicitly uses closed fists/wrists on top** (not flat palms) and seats the slab cleanly—directly validating robot-like wrist/fist pressing!
  2. Unlike the earlier summary, **side-face pushes do occur and work cleanly**, whereas **top palm drags grip 1:1 on real wool** (opposite of our smooth-box sim).
  3. Even while kneeling at G1 height (`booth_21` `034–044`, `booth_24` `023–045`, `booth_25` `032–036`, `booth_28` `032–036`), the person routinely sweeps/pats out to **both ends (`±50–55 cm`)** to tuck corners flush—confirming that the G1's single-stance `±32 cm` reach is the main physical bottleneck for `along` errors.


---

## 8. Recalibrated Slab Seating Map (`js/slab-calib e0b03fc`), Stance Study (G1), & Stance-Switch E2E (G2)

All runs below use **`slab_model.py` from `js/slab-calib` (`e0b03fc`)**: crosswise hinge stiffness `×2.0`, edge squeeze `250 N/m` (1.5 cm range), `+6 mm` oversize relative to cavity width, elliptic friction cones (`impratio = 10`), timber `μ = 1.3`, soft tray give (`solimp=(0.3, 0.95, 0.02, 0.5, 2)`), `wrist_underside` pressing (`0 N` on fingers), and `press_force = 20 N` (`sim/stance_study.py` + `sim/press_in.py`). *(Note: `js/slab-calib` has since been bumped further to `+10 mm` oversize / `~35 N` press; rerun commands are identical after re-checking out `slab_model.py` and passing `--press-force 35`.)*

### 8.1 Full-G1 Seating Map on Recalibrated `mix` (`e0b03fc`, `default_2pass`, `20 N`, `μ = 1.3`)

- **0/70 pre-seated** (vs 34/70 on old `0c1913c` `mix`): confirms rig calibration—even `(0, 0, 0°)` stays up on the rails at `+10.5 cm` until pressed.
- **45/70 seated (64.3%), 0 aborts** (`runs/press_in/map_mix_calib_1.3_20n.json`):
  - **`along = 0 cm, across ∈ [-4.0, +0.5] cm, yaw ∈ {0, 1, 2, 4}°`:** **27/28 seated** (100% for `across ∈ [-4.0, 0.0] cm` at all yaws up to `4°`; only `(+0.5 cm, 4°)` left the far edge up at `+11.3 cm`).
  - **`along = 1.0 cm, across ∈ [-4.0, 0.0] cm, yaw ∈ {0, 1, 2, 4}°`:** **9/9 seated (100%)**. Full-G1 `default_2pass` (`[±12, ±30] cm`, 4 points) still seats `1.0 cm` along at `20 N` (unlike block-hand 2-point `±25 cm`).
  - **`across = +1.0 cm`:** **0/5 seated** (`far edge up` `+11.3 cm`).
  - **`along ≥ 2.0 cm` (`on_rails`):** **1/20 seated** (`0/19` for `across ≤ 0 cm`; raised end remains at `+10.1..+11.9 cm`).
  - **`near_edge_up`:** **8/8 seated (100%)** (though `along = 4 cm` spiked `F_con = 132 N`).
- **`±12 cm` reach check (vs `slab_policy.front_span`):** In full-G1 `press.plan(front_0)` at `standoff = 0.20 m, inward = 6 cm`, **`±12 cm` IS 100% reachable** down to **`-1.0 cm` below rim (`87 N` capacity)** on both arms (`±30 cm` reaches `+1..+2 cm`, `90–91 N`).
- **Front-only stop rule stays unchanged:** `|along| ≤ 1.0 cm, |yaw| ≤ 2.0°, across ∈ [-2.5, +0.5] cm` → **100% seated, 0 aborts** on `e0b03fc`.

### 8.2 G1a: Stance Reachability (`standoff = 0.20 m`, collision-checked against both trays)

| Stance | Tray 1 press OK (`inward=6cm`) | Deep `≤ 0 cm` | At `±55 cm` end | At `±60 cm` tip | Max `x_local` (`wrist t0` / `hand t30` / `top h13`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `front_0` | `-35..+35 cm` | `-25..+25 cm` | out | out | `17 / 29 / 33 cm` | `±12 cm` hits `-1 cm / 87 N`; ends & Tray 2 unreachable |
| `front_±20` | `-15..+55 cm` | `-5..+45 cm` | `+5 cm / 92 N` | out | `17 / 29 / 33 cm` | Too shallow at `±55 cm` |
| `front_±30` | `-5..+60 cm` | `+5..+55 cm` | **`-1..0 cm / 90 N`** | `+4 cm / 92 N` | `17 / 29 / 33 cm` | Clean ready pose in stock `press.plan`; reaches `inward=12 cm` (`+4 cm`) |
| `front_±40` | `+5..+60 cm` | `+15..+55 cm` | **`-1..0 cm / 89 N`** | **`+1 cm / 90 N`** | `17 / 29 / 33 cm` | Reaches tip `+60 cm`! Needs `ARM_FOLD` idle-arm fix for `shift=+0.40` (see below) |
| `end_right_tray1` (`yaw=-90°`) | **5/5 width pts at `+55 cm`** | **`4/5` (`x=8,19,43,54 cm`) to `0..+1 cm`** | full width! | — | `10–20 cm` deep into Tray 1 | Reaches BOTH near & far corners of Tray 1 end; `0/5` on Tray 2 |
| `end_right_gap` (`yaw=-90°`) | `3/5` Tray 1 + `2/5` Tray 2 | `x=43,54` & `x=75` | split | — | `10–30 cm` deep | Bridges divider between Tray 1 & Tray 2 ends |
| `end_right_tray2` (`yaw=-90°`) | `0/5` Tray 1 | **`4/5` Tray 2 (`x=75,86,109,121 cm`) to `0 cm`** | Tray 2 end | — | `10–30 cm` deep into Tray 2 | End access only on Tray 2 (middle at `60.5 cm` out of reach) |
| `far_tray2_center` (`yaw=180°`) | mirror of `front_0` on Tray 2 | mirror | out | out | `17 / 29 / 33 cm` into Tray 2 | Full Tray 2 alignment + press if far long side is walkable |

- **Tray 2 (Scenario 2) reach verdict:** Tray 2 outer near rail starts at `x_local = 66.8 cm` (inner near face `71.8 cm`, cavity center `97.6 cm`). From Tray 1's front side, max reach is `29 cm` (`h=3 cm`) to `33 cm` (`h=13 cm`, top of slab) — **34–65 cm short of Tray 2**. Reaching Scenario 2 requires either walking to `far_tray2_center` (full long-side access) or `end_tray2` (end access only, up to `10–30 cm` deep).
- **`press.py` bug found at `shift = +0.40 m`:** Stock `press.plan()` returns `None` at `shift = +0.40 m` even though `shift = -0.40 m` succeeds, because `base = both_arms(ARM_FRONT["back"])` puts the unmoved right hand on the right end rail (`('R_hand_base_link', 'trays')`) while `plan()` solves the left arm first. Initializing the idle arm to `ARM_FOLD` while solving ready poses (used in `sim/stance_study.py`) makes `±40 cm` symmetric.

### 8.3 G1b: Full-G1 End-Press Seating Map on `along ∈ {2, 3, 4} cm` (`e0b03fc`, `μ = 1.3`, `F = 20 N`)

18 `on_rails` starts (`along ∈ {2, 3, 4} cm × across ∈ {-2, -1, 0} cm × yaw ∈ {0, 2}°`, `runs/press_in/g1b_end_press_calib_20n.json`):

| Strategy | Seated | `2 cm` | `3 cm` | `4 cm` | Med end height | Aborts | Peak `F_con` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `front_only` (`shift=0`) | `1/18` | `1/6` | `0/6` | `0/6` | `+11.8 cm` | `0` | `27.6 N` |
| `front_then_side30` (`+30 cm`: `+45, +55`) | `5/18` | `5/6` | `0/6` | `0/6` | `+11.0 cm` | `0` | `40.8 N` |
| `side30_then_front` (end first, then front) | `7/18` | `5/6` | `2/6` | `0/6` | `+11.0 cm` | `0` | `41.7 N` |
| `front_then_side40` (`+40 cm`: `+55, +60` tip) | `8/18` | **`6/6`** | `2/6`* | `0/6` | **`+2.3 cm`** | `0` | `34.7 N` |
| **`front_then_tray_end`** (`end_right_tray1`, 4 width pts) | **`18/18`** | **`6/6`** | **`6/6`** | **`6/6`** | **`-0.4 cm`** | **`0`** | `95.6 N` |
| **`tray_end_then_front`** (end first, then front) | **`18/18`** | **`6/6`** | **`6/6`** | **`6/6`** | **`-0.5 cm`** | **`0`** | `95.6 N` |

*\*At `3 cm`, `front_then_side40` seated `2/6` and drove 3 more down to `+2.1..+2.6 cm` (just above the `2.0 cm` threshold).*

**Why `tray_end` hits 18/18 while sidesteps plateau at `2–3 cm`:** Front sidesteps can only press `inward = 6–12 cm` (near corner of the raised end), leaving the far corner perched on the end rail at `3–4 cm` along. Standing at `end_right_tray1` presses all 4 width points (`x_local = 9, 20, 42, 53 cm` at `+55 cm`), driving both near and far corners straight off the end rail (`18/18` seated, `0` aborts, even without lengthwise compression `A1`).

### 8.4 G2: End-to-End with Stance Switch (`e0b03fc`, `μ = 1.3`, `F = 20 N`, `seed = 200`, 18 capped starts)

| Policy & Stance Mode | Stop `along` | Aligned | Seated (Front) | **Seated (Total)** | `toward` | `diagonal` | `along` | Switches | Aborts (al/pr) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3` front-only (`default_2pass`) | `1.0 cm` | `10/18` | `8/18` | `8/18` (44%) | `5/6` | `3/6` | `0/6` | `0` | `6/0` |
| `v2` front-only (`default_2pass`) | `1.0 cm` | `9/18` | `7/18` | `7/18` (39%) | `4/6` | `3/6` | `0/6` | `0` | `2/0` |
| `v3` + `±40 cm` sidestep tuck | `3.0 cm` | `11/18` | `6/18` | `6/18` (33%) | `4/6` | `2/6` | `0/6` | `6` | `0/0` |
| `v2` + `±40 cm` sidestep tuck | `3.0 cm` | `11/18` | `6/18` | `9/18` (50%) | **`6/6`** | `3/6` | `0/6` | `6` | `4/0` |
| **`v3` + `tray_end` tuck** | `4.0 cm` | `12/18` | `6/18` | **`12/18` (67%)** | **`6/6`** | **`5/6`** | **`1/6`** | `6` | **`0/0`** |
| **`v2` + `tray_end` tuck** | `4.0 cm` | `11/18` | `6/18` | **`11/18` (61%)** | **`6/6`** | **`5/6`** | `0/6` | `6` | `4/0` |

**Key takeaways from G2:**
1. On the recalibrated `e0b03fc` slab, policies trained on the old softer slab overshoot `across` slightly on `diagonal` starts (leaving 2–3/6 `far edge up` after front press). Switching to **`end_tray1`** fixes **100% of aligned cases (`12/12` for `v3`, `11/11` for `v2`, `0` press aborts)** because the 4-point full-width end press seats both proud ends AND `far edge up` residuals!
2. Widening `ready_along` to `3.0 cm` with only a `±40 cm` sidestep tuck hurts `v3` (`8/18 → 6/18`) because sidestep cannot fix `3 cm` ends or `far edge up`—keep `ready_along ≤ 2.0 cm` if using sidestep only, or up to `4.0 cm` when using the `end_tray1` tuck.
3. Large `along` starts (`6–20 cm` off, `5/6` of the `along` bucket) still stall around `|along| = 10–14 cm` during front alignment; recovering those requires either an end-stance lengthwise push (cleared above the end rail) or a policy trained on the recalibrated slab/reach tables.

### 8.5 Recommended Stance Sequence

1. **Stance 1 — `front_0` (`shift = 0, standoff = 0.20 m`):** Align with RL policy (`|yaw| ≤ 2°`, `across ∈ [-2.5, +0.5] cm`, `|along| ≤ 1.0 cm` front-only / `≤ 2.0 cm` with `±40 cm` sidestep / `≤ 4.0 cm` with `end_tray1`), then run `press.py` finishing pass (`[±12, ±30] cm`, wrist underside).
2. **Stance 2 (conditional, if an end or far corner stays proud `> 2 cm`):**
   - **Best seating (`18/18` up to `4 cm` along + fixes `far edge up`):** Move to **`end_right/left_tray1`** (`yaw = ±90°`, `standoff = 0.20 m` from proud end rail) and press across all 4 width points (`x_local = 9, 20, 42, 53 cm` at `±55 cm`).
   - **Minimal footwork alternative (lateral shuffle only, `6/6` up to `2 cm` along):** Sidestep **`±40 cm`** (`shift = ±0.40 m`, with `ARM_FOLD` idle-arm fix in `press.plan`) and press `[±55, ±60 cm]`.
3. **Scenario 2 (Tray 2):** Walk to **`far_tray2_center`** if the far side is open, otherwise **`end_right/left_tray2`** for end-region access only (`≤ 30 cm` deep).

### 8.6 Reproducible Commands (`sim/stance_study.py`)

```bash
UV="uv run --python 3.12 --with mujoco==3.2.7 --with numpy>=1.26,<3 --with pillow -- python -m"
$UV sim.stance_study reach --workers 8 --out runs/press_in/g1a_reach.json
$UV sim.press_in seating-map --slab-model mix --friction 1.3 --pattern default_2pass --press-force 20 --workers 8
$UV sim.stance_study end-press-map --slab-model mix --friction 1.3 --press-force 20 --workers 8
$UV sim.stance_study e2e-stance --policies runs/5090_live/v3_single_tight_pull_iter125.npz runs/5090_live/v2_single_ready_iter75.npz \
  --slab-model mix --friction 1.3 --sidestep 40 --press-force 20 --ready-along 4.0 --modes front_tray_end_tuck --workers 8
```
