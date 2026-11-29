"""Real-robot closer: full-frame clips back to back, tool-call chip on top. Data-driven from storyboard_real.json."""
import subprocess, sys, os, json
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
CFG = json.load(open(args[0] if args and args[0].endswith(".json") else os.path.join(HERE, "storyboard_real.json")))
REPO = CFG["repo"]
def rp(p): return p if os.path.isabs(p) else os.path.join(REPO, p)

W, H, FPS = 1920, 1080, 30
FF = "/opt/homebrew/bin/ffmpeg"
BG = (0x16, 0x24, 0x1E); CREAM = (0xF4, 0xEF, 0xE4); WOOL = (0xE0, 0xB2, 0x5A)
MUTED = (0xB9, 0xCD, 0xBF); INK = (0x16, 0x24, 0x1E)
SF = "/System/Library/Fonts/SFNS.ttf"; MENLO = "/System/Library/Fonts/Menlo.ttc"
_fc = {}
def F(size, bold=False, mono=False):
    k = (size, bold, mono)
    if k not in _fc:
        if mono: _fc[k] = ImageFont.truetype(MENLO, size, index=1 if bold else 0)
        else:
            f = ImageFont.truetype(SF, size); f.set_variation_by_name("Bold" if bold else "Regular"); _fc[k] = f
    return _fc[k]
def ease(x):
    x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)
_m = ImageDraw.Draw(Image.new("RGB", (8, 8)))
def tw(s, f): return _m.textlength(s, font=f)

STEPS = [s for s in CFG["steps"] if s.get("enabled", True)]
XF = CFG.get("crossfade_s", 0.25)
RES = CFG.get("result_s", 1.1)

def dur(p):
    out = subprocess.run(["/opt/homebrew/bin/ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", p], capture_output=True, text=True, check=True).stdout
    return float(out.strip())

def load(s):
    src = rp(s["clip"])
    if not os.path.exists(src) or os.path.getsize(src) < 1000:
        raise SystemExit(f"missing clip {src} (no stand-ins)")
    d = dur(src)
    sp = d / s["target_s"]
    s["speed"] = sp; s["total_x"] = sp * s.get("already_x", 1.0)
    vf = f"setpts=PTS/{sp},fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}"
    raw = subprocess.run([FF, "-loglevel", "error", "-i", src, "-an", "-vf", vf, "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (W * H * 3)
    s["frames"] = [Image.frombytes("RGB", (W, H), raw[i * W * H * 3:(i + 1) * W * H * 3]) for i in range(n)]
    s["d"] = n / FPS

def overlay(img, s, lt):
    base = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    # tool-call chip (top-left)
    a = ease((lt - 0.05) / 0.25)
    if a > 0:
        fc = F(44, mono=True); fs = F(26)
        sub = f"Claude decided in {s['decision_s']:.1f} s"
        w_ = max(tw(s["call"], fc), tw(sub, fs)) + 64
        x0, y0 = 56, 56 - (1 - a) * 12
        d.rounded_rectangle((x0, y0, x0 + w_, y0 + 124), 20, fill=BG + (int(225 * a),))
        d.text((x0 + 32, y0 + 18), s["call"], font=fc, fill=CREAM + (int(255 * a),))
        d.text((x0 + 32, y0 + 78), sub, font=fs, fill=MUTED + (int(255 * a),))
    # result chip, appears before the cut
    ra = ease((lt - (s["d"] - RES)) / 0.2)
    if ra > 0:
        fr = F(38, bold=True)
        txt = "→ " + s["result"]
        w_ = tw(txt, fr) + 56
        x0, y0 = 56, 196 + (1 - ra) * 12
        d.rounded_rectangle((x0, y0, x0 + w_, y0 + 72), 20, fill=WOOL + (int(240 * ra),))
        d.text((x0 + 28, y0 + 12), txt, font=fr, fill=INK + (int(255 * ra),))
    # badge
    fb = F(26, bold=True); b = CFG["badge"]; bw = tw(b, fb) + 40
    d.rounded_rectangle((W - 56 - bw, H - 56 - 46, W - 56, H - 56), 23, fill=BG + (215,))
    d.text((W - 56 - bw + 20, H - 56 - 40), b, font=fb, fill=CREAM)
    return Image.alpha_composite(base, ov).convert("RGB")

def clip_frame(s, lt):
    return s["frames"][max(0, min(len(s["frames"]) - 1, int(lt * FPS)))]

def frame(tt):
    t = 0.0
    for i, s in enumerate(STEPS):
        if tt < t + s["d"] or i == len(STEPS) - 1:
            lt = tt - t
            img = overlay(clip_frame(s, lt), s, lt)
            if i == 0 and lt < 0.3:   # fade in from dark
                img = Image.blend(Image.new("RGB", (W, H), BG), img, ease(lt / 0.3))
            nxt = STEPS[i + 1] if i + 1 < len(STEPS) else None
            if nxt and lt > s["d"] - XF:      # crossfade into next clip (next overlay not yet shown)
                a = ease((lt - (s["d"] - XF)) / XF)
                img = Image.blend(img, overlay(clip_frame(nxt, 0), nxt, -1), a)
            return img
        t += s["d"]

def main():
    for s in STEPS: load(s)
    total = sum(s["d"] for s in STEPS)
    for s in STEPS:
        print(f"  {s['call']:28s} {s['d']:.2f}s on screen  (cut already {s.get('already_x',1)}x, extra {s['speed']:.2f}x, total {s['total_x']:.2f}x real)")
    print(f"total {total:.2f}s")
    if "--still" in args:
        for tt in map(float, args[args.index("--still") + 1:]):
            frame(tt).save(os.path.join(HERE, f"real_{tt:05.2f}.png"))
        return
    out = rp(CFG["output"]); n = int(round(total * FPS))
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for i in range(n): p.stdin.write(frame(i / FPS).tobytes())
    p.stdin.close(); p.wait(); print("wrote", out, n, "frames")
    if CFG.get("gif"):
        subprocess.run([FF, "-y", "-loglevel", "error", "-i", out, "-vf",
                        "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                        rp(CFG["gif"])], check=True)
        print("wrote", rp(CFG["gif"]))

if __name__ == "__main__":
    main()
