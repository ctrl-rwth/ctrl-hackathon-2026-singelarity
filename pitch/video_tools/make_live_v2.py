"""harness_live_v2: left = Claude's trace, right = live sim view. Data-driven from storyboard_v2.json.

Usage:  python make_live_v2.py [storyboard.json] [--still t1 t2 ...] [--no-gif]
"""
import subprocess, sys, os, json, math, random
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:]]
cfg_path = args[0] if args and args[0].endswith(".json") else os.path.join(HERE, "storyboard_v2.json")
CFG = json.load(open(cfg_path))
REPO = CFG["repo"]
def rp(p): return p if os.path.isabs(p) else os.path.join(REPO, p)

W, H, FPS = 1920, 1080, 30
FF = "/opt/homebrew/bin/ffmpeg"
BG = (0x16, 0x24, 0x1E); CREAM = (0xF4, 0xEF, 0xE4); CARD = (0xFB, 0xF8, 0xF1)
WOOL = (0xE0, 0xB2, 0x5A); RUST = (0xB4, 0x57, 0x1E); MUTED = (0xB9, 0xCD, 0xBF)
INK = (0x16, 0x24, 0x1E); PERC = (0x8F, 0xB8, 0xA0); DIM = (0x2A, 0x3E, 0x34)
PANEL = (0x1C, 0x2E, 0x26); TIMBER = (0xA8, 0x7A, 0x45)

SF = "/System/Library/Fonts/SFNS.ttf"; MENLO = "/System/Library/Fonts/Menlo.ttc"
_fc = {}
def F(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fc:
        if mono:
            _fc[k] = ImageFont.truetype(MENLO, size, index=1 if bold else 0)
        else:
            f = ImageFont.truetype(SF, size); f.set_variation_by_name("Bold" if bold else "Regular"); _fc[k] = f
    return _fc[k]
def ease(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)
def mix(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))
_m = ImageDraw.Draw(Image.new("RGB", (8, 8)))
def tw(s, f): return _m.textlength(s, font=f)
def wrap(text, f, maxw):
    lines, cur = [], ""
    for w_ in text.split():
        tr = (cur + " " + w_).strip()
        if tw(tr, f) <= maxw: cur = tr
        else: lines.append(cur); cur = w_
    lines.append(cur); return lines

# ------------------------------------------------------------------ layout
LX0, LX1 = 70, 710                    # left trace column
TR_TOP, TR_BOT = 250, 1040
VX0, VY0, VW, VH = 770, 250, 1090, 613  # right live view
VX1, VY1 = VX0 + VW, VY0 + VH
MASK = Image.new("L", (VW, VH), 0)
ImageDraw.Draw(MASK).rounded_rectangle((0, 0, VW - 1, VH - 1), 20, fill=255)

# ------------------------------------------------------------------ timeline
SPEED = CFG["speed"]
STEPS = CFG["steps"]
t = 0.0
for s in STEPS:
    sp = CFG.get("think_speed", 1.0) if CFG.get("think_speed") else (1.0 if s.get("key") else SPEED)
    s["think_d"] = s["decision_s"] / sp; s["think_sp"] = sp
    if s["vis"] == "clip":
        c = s["clip"]; real = (c["out"] - c["in"])
        s["exec_d"] = real / c.get("speed", SPEED)
    else:
        s["exec_d"] = s["exec_s"] if s["vis"] == "hold" else max(s["exec_s"] / SPEED, s.get("min_show_s", 0.0))
    s["t0"] = t; s["td"] = t + s["think_d"]; s["t1"] = s["td"] + s["exec_d"]
    t = s["t1"]
STORY_D = t
XF = 0.6
TITLE_D, END_D = CFG.get("title_s", 1.8), CFG.get("end_s", 2.4)
TOTAL = (TITLE_D + XF / 2 if TITLE_D > 0 else 0) + STORY_D + END_D

# ------------------------------------------------------------------ clips
def load_clip(c):
    speed = c.get("speed", SPEED)
    vf = (c["crop"] + "," if c.get("crop") else "") + \
         f"setpts=PTS/{speed},fps={FPS},scale={VW}:{VH}:force_original_aspect_ratio=increase:flags=lanczos,crop={VW}:{VH}"
    cmd = [FF, "-loglevel", "error", "-ss", str(c["in"]), "-t", str(c["out"] - c["in"]), "-i", rp(c["path"]),
           "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (VW * VH * 3)
    if n == 0:
        raise SystemExit(f"no frames decoded from {c['path']}")
    return [Image.frombytes("RGB", (VW, VH), raw[i * VW * VH * 3:(i + 1) * VW * VH * 3]) for i in range(n)]

# ------------------------------------------------------------------ stylised views
random.seed(4)
PTS = [(random.uniform(-.5, .5), random.uniform(-.5, .5), random.gauss(0, .012), random.gauss(0, .012), random.random())
       for _ in range(380)]
SLAB = dict(cx=0.0, cy=0.60, w=0.60, h=0.24, yaw=-5.0)
def m2px(x, y):
    sc = 640.0
    return VW / 2 + x * sc, VH - 20 - y * sc
def rot(u, v, yaw):
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); return u * c - v * s_, u * s_ + v * c
def slab_poly(scale=1.0, yaw=-5.0):
    out = []
    for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)):
        x, y = rot(u * SLAB["w"] * scale, v * SLAB["h"] * scale, yaw)
        out.append(m2px(SLAB["cx"] + x, SLAB["cy"] + y))
    return out

def view_map(lt, mode, dur):
    img = Image.new("RGB", (VW, VH), PANEL); d = ImageDraw.Draw(img)
    x0, y0 = m2px(-0.36, 0.18); x1, y1 = m2px(0.36, 0.44)
    d.rectangle((x0, y1, x1, y0), outline=TIMBER, width=6)
    d.text((x0 + 12, y0 - 36), "tray", font=F(24), fill=TIMBER)
    ap = ease(lt / (0.45 * dur)) if mode == "localize" else 1.0
    if mode == "localize" or mode == "approach":
        for u, v, nx, ny, r in PTS:
            if r > ap: continue
            x, y = rot(u * SLAB["w"], v * SLAB["h"], SLAB["yaw"])
            px, py = m2px(SLAB["cx"] + x + nx, SLAB["cy"] + y + ny)
            d.ellipse((px - 2.5, py - 2.5, px + 2.5, py + 2.5), fill=WOOL)
    fa = ease((lt - 0.45 * dur) / (0.4 * dur)) if mode == "localize" else 1.0
    if fa > 0:
        poly = slab_poly(1.25 - 0.25 * fa, SLAB["yaw"] + (1 - fa) * 12)
        d.line(poly + [poly[0]], fill=mix(PANEL, CREAM, fa), width=4, joint="curve")
        px, py = poly[2]
        d.text((px + 14, py - 8), "box fit", font=F(26, bold=True), fill=mix(PANEL, CREAM, fa))
    ry = -0.40 if mode == "localize" else -0.40 + 0.47 * ease(lt / max(0.1, dur - 0.1))
    rx, rpy = m2px(0, ry)
    if rpy < VH + 40:
        d.ellipse((rx - 32, rpy - 32, rx + 32, rpy + 32), fill=RUST)
        d.polygon([(rx, rpy - 56), (rx - 15, rpy - 34), (rx + 15, rpy - 34)], fill=RUST)
        d.text((rx + 46, rpy - 16), "G1", font=F(28, bold=True), fill=CREAM)
    tag = "perception: point cloud → box" if mode == "localize" else "stylised top-down view"
    d.text((24, VH - 44), tag, font=F(22), fill=MUTED)
    return img

def view_measure(lt, step):
    img = Image.new("RGB", (VW, VH), CARD); d = ImageDraw.Draw(img)
    # side view: tray wall + slab top vs rim
    gx, gy, gw = 300, 200, 440
    d.line((gx - 60, gy, gx + gw + 60, gy), fill=RUST, width=4)
    d.text((gx + gw + 70, gy - 16), "rim", font=F(26, bold=True), fill=RUST)
    off = -0.3 + 1.8 * (1 - ease(lt / 0.5))          # settles from +1.5 to -0.3 cm (illustrative)
    top = gy - off * 26
    d.rectangle((gx + 14, top, gx + gw - 14, gy + 230), fill=WOOL)
    d.rectangle((gx, gy, gx + gw, gy + 240), outline=TIMBER, width=8)
    a = ease((lt - 0.3) / 0.3)
    s = step["result"]
    f = F(46, bold=True)
    d.text(((VW - tw(s, f)) / 2, 480), s, font=f, fill=mix(CARD, INK, a))
    d.text((24, 22), "side view (stylised)", font=F(22), fill=(0x7C, 0x8A, 0x80))
    return img

CLIPS = {}
def view_for(i, lt):
    """Right-side image for step i, lt seconds into its exec phase."""
    s = STEPS[i]
    v = s["vis"]
    if v in ("localize", "approach"):
        return view_map(lt, v, s["exec_d"])
    if v == "measure":
        return view_measure(lt, s)
    if v == "clip":
        fr = CLIPS[i]; return fr[min(len(fr) - 1, int(lt * FPS))]
    if v == "blank":                      # no clip yet: leave the live view empty (no stand-in)
        return Image.new("RGB", (VW, VH), PANEL)
    if v == "hold":
        j = i - 1
        while j >= 0 and STEPS[j]["vis"] == "hold": j -= 1
        return view_for(j, 1e9) if j >= 0 else Image.new("RGB", (VW, VH), PANEL)
    raise ValueError(v)

def idle_view(i):
    """What the live view shows while Claude is deciding step i: last frame of the previous action."""
    if i == 0 and STEPS[0]["vis"] == "clip":
        return view_for(0, 0.0)
    if i == 0:
        return view_map(0.0, "localize", 1.0)
    return view_for(i - 1, 1e9)

# ------------------------------------------------------------------ trace column
TH_F = F(36, bold=True); TH_KF = F(40, bold=True); CALL_F = F(30, mono=True); RES_F = F(29); TIME_F = F(26, mono=True)
TXT_W = LX1 - LX0 - 150
for s in STEPS:
    s["th_lines"] = wrap(s["thought"], TH_KF if s.get("key") else TH_F, TXT_W)
    lh = (TH_KF if s.get("key") else TH_F).size + 10
    s["h"] = len(s["th_lines"]) * lh + 14 + 44 + 42 + 34      # thought + call + result + gap
offs = []
acc = 0
for s in STEPS:
    s["y"] = acc; acc += s["h"]

def trace_scroll(st):
    # target: bottom of newest visible entry at TR_BOT; ease over 0.35 s when a new entry starts
    def target(k):
        bottom = STEPS[k]["y"] + STEPS[k]["h"]
        return max(0, bottom - (TR_BOT - TR_TOP))
    k = 0
    for j, s in enumerate(STEPS):
        if st >= s["t0"]: k = j
    if k == 0: return target(0)
    a = ease((st - STEPS[k]["t0"]) / 0.35)
    return target(k - 1) + (target(k) - target(k - 1)) * a

def draw_trace(img, st):
    layer = Image.new("RGB", (LX1 - LX0 + 20, TR_BOT - TR_TOP), BG)
    d = ImageDraw.Draw(layer)
    off = trace_scroll(st)
    cur = max(j for j, s in enumerate(STEPS) if st >= s["t0"])
    for j, s in enumerate(STEPS):
        if st < s["t0"]: break
        y = s["y"] - off
        if y > TR_BOT - TR_TOP or y + s["h"] < 0: continue
        old = j < cur
        dimt = 0.0
        if old:
            dimt = 0.62 * ease((st - STEPS[cur]["t0"]) / 0.4) if j == cur - 1 else 0.62
        def C(c): return mix(c, BG, dimt)
        appear = ease((st - s["t0"]) / 0.25)
        key = s.get("key")
        x = 26
        # state dot / bar
        if st < s["td"]: col = WOOL
        elif st < s["t1"]: col = PERC if s["kind"] == "perc" else RUST
        else: col = MUTED
        if key and not old:
            d.rounded_rectangle((0, y - 8, LX1 - LX0 + 10, y + s["h"] - 26), 14, fill=(0x2B, 0x33, 0x22))
        d.ellipse((x - 18, y + 12, x - 6, y + 24), fill=mix(BG, C(col), appear))
        ft = TH_KF if key else TH_F
        lh = ft.size + 10
        yy = y
        for ln in s["th_lines"]:
            d.text((x + 6, yy + (1 - appear) * 8), ln, font=ft, fill=mix(BG, C(WOOL if key else CREAM), appear))
            yy += lh
        # decision time (live while thinking)
        real_el = min(s["decision_s"], (st - s["t0"]) * s["think_sp"])
        ts = f"{real_el:.1f} s"
        d.text((LX1 - LX0 - tw(ts, TIME_F) - 4, y + 6), ts, font=TIME_F,
               fill=mix(BG, C(WOOL if st < s["td"] else MUTED), appear))
        yy += 14
        if st >= s["td"]:
            n = int(len(s["call"]) * ease((st - s["td"]) / 0.25))
            d.text((x + 6, yy), s["call"][:n], font=CALL_F, fill=C(WOOL if s["kind"] == "exec" else PERC))
        yy += 44
        if st >= s["t1"] - 1e-6 or (j < len(STEPS) - 1 and st >= STEPS[j + 1]["t0"]):
            ra = ease((st - s["t1"]) / 0.2)
            d.text((x + 6, yy), "→ " + s["result"], font=RES_F, fill=mix(BG, C(MUTED), ra))
    # soft fade at the top edge
    fade = 60
    grad = Image.linear_gradient("L").resize((layer.width, fade)).transpose(Image.FLIP_TOP_BOTTOM)
    layer.paste(Image.new("RGB", (layer.width, fade), BG), (0, 0), grad)
    img.paste(layer, (LX0 - 10, TR_TOP))

# ------------------------------------------------------------------ chrome
CHIPS = [("perc", "Perceive", PERC), ("think", "Claude decides", WOOL), ("exec", "Robot executes", RUST)]
def draw_chrome(img, st):
    d = ImageDraw.Draw(img)
    d.text((LX0, 186), "CLAUDE", font=F(26, bold=True), fill=MUTED)
    d.text((VX0, 186), "LIVE VIEW", font=F(26, bold=True), fill=MUTED)
    j = max(k for k, s in enumerate(STEPS) if st >= s["t0"])
    s = STEPS[j]
    phase = "think" if st < s["td"] else s["kind"]
    pstart = s["t0"] if phase == "think" else s["td"]
    a = ease((st - pstart) / 0.2)
    prev = None
    if phase == "think" and j > 0: prev = STEPS[j - 1]["kind"]
    elif phase != "think": prev = "think"
    f = F(30, bold=True)
    ws = []
    CH = [] if not CFG.get("chips") else CHIPS
    ws = [tw(n, f) + 56 for _, n, _ in CH]
    gap = 56
    x = VX0 + (VW - (sum(ws) + 2 * gap)) / 2
    y = VY1 + 44
    for i, ((k, n, c), w_) in enumerate(zip(CH, ws)):
        act = a if k == phase else ((1 - a) if k == prev else 0.0)
        d.rounded_rectangle((x, y, x + w_, y + 58), 29, fill=mix(DIM, c, act))
        d.text((x + 28, y + 11), n, font=f, fill=mix(MUTED, CREAM if k == "exec" else INK, act))
        if i < 2: d.text((x + w_ + 12, y + 8), "→", font=F(32, bold=True), fill=MUTED)
        x += w_ + gap
    if CH: d.text((x - gap + 14, y + 6), "↺", font=F(36, bold=True), fill=MUTED)
    key = bool(CFG.get("key_badge")) and s.get("key") and st < s["td"]
    badge = CFG["key_badge"] if key else CFG["badge"]
    fb = F(26, bold=True)
    bw = tw(badge, fb) + 36
    d.rounded_rectangle((VX1 - bw, VY1 + 34, VX1, VY1 + 76), 21, fill=RUST if key else DIM)
    d.text((VX1 - bw + 18, VY1 + 39), badge, font=fb, fill=CREAM if key else MUTED)

def draw_view(img, st):
    j = max(k for k, s in enumerate(STEPS) if st >= s["t0"])
    s = STEPS[j]
    if st < s["td"]:
        v = idle_view(j).copy()
        v = Image.blend(v, Image.new("RGB", (VW, VH), BG), 0.45)
        d = ImageDraw.Draw(v)
        lab = "robot idle · Claude deciding"
        f = F(30, bold=True)
        w_ = tw(lab, f) + 48
        d.rounded_rectangle(((VW - w_) / 2, VH - 96, (VW + w_) / 2, VH - 32), 32, fill=WOOL)
        d.text(((VW - w_) / 2 + 24, VH - 84), lab, font=f, fill=INK)
        # fade in the dim over 0.2 s
        a = ease((st - s["t0"]) / 0.2)
        if j > 0 or st > 0.2:
            base = idle_view(j)
            v = Image.blend(base, v, a) if j > 0 else v
    else:
        lt = st - s["td"]
        v = view_for(j, lt).copy()
        if lt < 0.2:
            v = Image.blend(Image.blend(idle_view(j), Image.new("RGB", (VW, VH), BG), 0.45), v, ease(lt / 0.2))
        d = ImageDraw.Draw(v)
        name = s["call"].split("(")[0]
        f = F(26, bold=True, mono=True)
        w_ = tw("▶ " + name, f) + 36
        d.rounded_rectangle((18, 18, 18 + w_, 62), 22, fill=PERC if s["kind"] == "perc" else RUST)
        d.text((36, 25), "▶ " + name, font=f, fill=INK if s["kind"] == "perc" else CREAM)
        if s.get("view_label"):
            fl = F(24, bold=True); lw = tw(s["view_label"], fl) + 32
            d.rounded_rectangle((VW - 18 - lw, 18, VW - 18, 58), 20, fill=(0x16, 0x24, 0x1E))
            d.text((VW - 18 - lw + 16, 24), s["view_label"], font=fl, fill=CREAM)
    img.paste(v, (VX0, VY0), MASK)

def story_frame(st):
    st = max(0.0, min(STORY_D - 1e-6, st))
    img = Image.new("RGB", (W, H), BG)
    draw_trace(img, st)
    draw_view(img, st)
    draw_chrome(img, st)
    return img

def title_frame(lt):
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    a = ease(lt / 0.6); f = F(96, bold=True); s = CFG["title"]
    d.text(((W - tw(s, f)) / 2, 440 + (1 - a) * 16), s, font=f, fill=mix(BG, CREAM, a))
    a2 = ease((lt - 0.3) / 0.6); s2 = CFG["subtitle"]
    d.text(((W - tw(s2, F(40))) / 2, 580), s2, font=F(40), fill=mix(BG, MUTED, a2))
    return img

def end_frame(lt):
    img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
    a = ease(lt / 0.6); f = F(110, bold=True); s = CFG["end_line"]
    d.text(((W - tw(s, f)) / 2, 450 + (1 - a) * 16), s, font=f, fill=mix(BG, CREAM, a))
    bw = 180 * ease((lt - 0.3) / 0.6)
    d.rectangle(((W - bw) / 2, 610, (W + bw) / 2, 617), fill=WOOL)
    return img

def dip(a_img, b_img, a):
    bg = Image.new("RGB", (W, H), BG)
    return Image.blend(a_img, bg, ease(a * 2)) if a < 0.5 else Image.blend(bg, b_img, ease(a * 2 - 1))

def frame(tt):
    s0 = TITLE_D + XF / 2 if TITLE_D > 0 else 0.0; b2 = s0 + STORY_D
    if TITLE_D <= 0 and tt < XF / 2:
        return Image.blend(Image.new("RGB", (W, H), BG), story_frame(0.0), ease(tt / (XF / 2)))
    if tt < TITLE_D - XF / 2: return title_frame(tt)
    if tt < s0: return dip(title_frame(tt), story_frame(0.0), (tt - (TITLE_D - XF / 2)) / XF)
    if tt < b2: return story_frame(tt - s0)
    if tt < b2 + XF: return dip(story_frame(STORY_D), end_frame(0.0), (tt - b2) / XF)
    return end_frame(tt - b2 - XF / 2)

def encode(out, frames):
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n = 0
    for im in frames:
        p.stdin.write(im.tobytes()); n += 1
    p.stdin.close(); p.wait()
    print("wrote", out, n, "frames")

def main():
    for i, s in enumerate(STEPS):
        if s["vis"] == "clip":
            if not os.path.exists(rp(s["clip"]["path"])) or os.path.getsize(rp(s["clip"]["path"])) < 1000:
                print(f"step {i}: clip missing -> blank panel"); s["vis"] = "blank"; continue
            CLIPS[i] = load_clip(s["clip"])
    print(f"story {STORY_D:.2f}s, video {TOTAL:.2f}s")
    for s in STEPS:
        print(f"  {s['t0']:6.2f} think {s['think_d']:.2f} (real {s['decision_s']}) | {s['td']:6.2f} {s['call']:28s} {s['exec_d']:.2f}s"
              + (f"  clip {s['clip']['path']} {s['clip']['in']}-{s['clip']['out']}" if s['vis'] == 'clip' else f"  [{s['vis']}]"))
    if "--still" in args:
        for tt in map(float, args[args.index("--still") + 1:]):
            frame(tt).save(os.path.join(HERE, f"live_{tt:05.2f}.png"))
        return
    if "--step" in args:
        # render one step only (its think phase + its tool phase) as a piece for review
        k = int(args[args.index("--step") + 1])
        s = STEPS[k]
        out = os.path.join(HERE, f"piece_step{k}_{s['call'].split('(')[0]}.mp4")
        times = [s["t0"] + i / FPS for i in range(int(round((s["t1"] - s["t0"]) * FPS)))]
        encode(out, (story_frame(tt) for tt in times))
        return
    out = rp(CFG["output"])
    encode(out, (frame(i / FPS) for i in range(int(round(TOTAL * FPS)))))
    if "--no-gif" not in args and CFG.get("gif"):
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", out, "-vf",
                        "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                        rp(CFG["gif"])], check=True)
        print("wrote", rp(CFG["gif"]))

if __name__ == "__main__":
    main()
