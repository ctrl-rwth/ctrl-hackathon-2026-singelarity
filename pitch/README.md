# Pitch deck: An LLM harness for insulation

Final pitch for the Ctrl hackathon (29 Nov 2026), saved so another person or agent can read it and rebuild the slides
without the original chat. The live version is a claude.ai Slides artifact
(https://claude.ai/artifact/Q3TxWnjQd3wrVepUhjunCU); this folder is the clean, self-contained copy.

## Files

| File | What it is |
|---|---|
| `slides.json` | The deck as data: order, eyebrow, title, video + poster per slide, speaker notes. Start here. |
| `deck.html` | The same deck as one standalone HTML page. Open it in a browser; arrow keys or click to move, `f` for fullscreen, `n` toggles notes. |
| `loop/` | The animated loop slide: `loop.html` (slide section), `deck-css-addition.css` (its styles), `loop-preview.gif`. |
| `media/NN_*.mp4` | One looping video per slide, numbered in slide order. `.jpg` next to each is its poster frame. |

Media is 38 MB; every video is H.264, muted, made to loop.

## The story (8 slides)

1. **Cover**: "An LLM harness for insulation". Work in progress, said out loud.
2. **Environment perception**: everything the robot senses, fused (real robot).
3. **Localization**: tags + lidar + odometry in an EKF; the robot knows where it and the tray are (real robot).
4. **Slab perception**: `perceive_slab()`: RANSAC planes, box fit, Kalman filter; returns a few numbers to Claude (real robot).
5. **The loop**: animated diagram: sensors at their real rates → fused world model → Claude asks via perception tools, acts via primitive tools; three turns play (9 cm too far → pull → press → seated). Files in `loop/` (from branch `slides/loop-animation`).
6. **Claude is the reasoner**: the harness loop as a video: trace left, matching clip right, look → approach → grasp → pull → press (sim, real slab fit).
7. **Learn it: RL in an enhanced sim**: untrained → early → trained press policy, same start (sim).
8. **On the real robot**: 12 s closer: perceive, approach, grasp, pull with the tool call popping up on each clip.

## Design rules (keep these)

- One idea per slide: short title (or just an eyebrow) and one big video. No bullet lists on slides; text goes in notes.
- Not overconfident: say what is real and what is sim; label speed-ups on the video.
- Palette: ground `#16241E` (dark timber green), text `#F4EFE4`, muted `#B9CDBF`, accent `#E0B25A` (wool), rust `#B4571E`.
- Type: Space Grotesk (titles), Inter (text), JetBrains Mono (tool calls).

## Honesty notes (read before presenting)

- Decision times in both harness videos are real measurements from three Claude runs in sim (median about 3 s); the
  thoughts and result texts are our wording, not log output.
- Slide 6's grasp/pull/press run in MuJoCo with test settings (full batt, low tray/wool friction, high hand friction,
  slab 1.5 cm narrower). The scripted press does not look realistic; slide 7 is the answer to that.
- Slide 8 is a real run but the robot clips are sped up 1.5-3x (badged), and there is no press in it.
- The booth demo recordings are partner data; they are not in this folder.

## Where things come from (to regenerate)

| Media | Source |
|---|---|
| 02 | `assets/previews/rerun_recordings/jakob_dashboard.mp4` on `derck/visualizations`, re-encoded |
| 03 | release `walk03-video` (`walk03_video.mp4`), 300-511 s at 4x |
| 04 | first 3 s of 02's world view, cropped |
| 05 | `make_live_v2.py storyboard_v4.json` (harness video script, see `sim/slab_lab/README.md` for the sim clips) |
| 06 | `assets/previews/rl_visualizations/13_RL_learning_progression_1x3.mp4` on `derck/visualizations` |
| 07 | WhatsApp video of the real run (29 Nov 12:44), cuts above, `make_real.py storyboard_real.json` |

Sim clips: `sim/slab_lab/tray_pull.py` (command in `sim/slab_lab/README.md`).
