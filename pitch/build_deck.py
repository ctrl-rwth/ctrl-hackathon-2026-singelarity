"""Build pitch/deck.html from the deck source in pitch/deck/ (exported from the live claude.ai Slides deck).

The live deck stores media as /_blob/<id>; MEDIA maps each id to the local file in pitch/media/.
Usage: python3 pitch/build_deck.py
"""
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECK = HERE / "deck"

MEDIA = {
    "8cb7736ba9776afdcaf057d3905d985f": "media/02_perception.jpg",
    "98d16dd97f27424977191db4898fbc33": "media/02_perception.mp4",
    "9264261ba942601b0b414ed0e132a38c": "media/03_localization.jpg",
    "a41a2919c66a0285921d884ac313a482": "media/03_localization.mp4",
    "67aa6843b9778544849fb6d960655a63": "media/04_slab_perception.jpg",
    "af099291e61c6f5e2ff320b6a03940ad": "media/04_slab_perception.mp4",
    "d873bf11bd57bcf6b841c061db38fe44": "media/05_harness_sim.jpg",
    "4b4c9d30ed8c95cfc07c76ab8a142d15": "media/05_harness_sim.mp4",
    "08cdb53ea641bc8be34bf56c41f163d8": "media/06_rl_progression.jpg",
    "ff1ecb5347a6b200734c80ad929b34a4": "media/06_rl_progression.mp4",
    "d629c31750f9443efd4ee6d85ac33f95": "media/07_harness_real.jpg",
    "55758436af8026d12160bd8ea6a355a4": "media/07_harness_real.mp4",
    "e59f3a8dfe8a34500476158c58b556c9": "media/08_rl_fleet.jpg",
    "b8572e76623a977ec45b770e39daddcc": "media/08_rl_fleet.mp4",
}


def blob(m):
    bid = m.group(1)
    if bid not in MEDIA:
        raise SystemExit(f"no local file for /_blob/{bid}: add it to MEDIA")
    return MEDIA[bid]


def to_video(m):
    """<img ... data-video=...> -> looping muted <video> with the image as poster."""
    attrs = m.group(1)
    src = re.search(r'src="([^"]*)"', attrs).group(1)
    vid = re.search(r'data-video="([^"]*)"', attrs).group(1)
    rest = re.sub(r'\s(src|data-video|alt)="[^"]*"', "", attrs)
    return f'<video{rest} src="{vid}" poster="{src}" autoplay muted loop playsinline></video>'


def main():
    index = json.loads((DECK / "deck.json").read_text())
    css = (DECK / "deck.css").read_text()
    slides, notes = [], []
    for sid in index["order"]:
        s = (DECK / "slides" / f"{sid}.html").read_text()
        s = re.sub(r"/_blob/([0-9a-f]{32})", blob, s)
        s = re.sub(r"<img(\s[^>]*data-video=[^>]*)>", to_video, s)
        note = re.search(r"<aside>(.*?)</aside>", s, re.S)
        notes.append(note.group(1).strip() if note else "")
        slides.append(re.sub(r"<aside>.*?</aside>", "", s, flags=re.S))
    fonts = sorted({f["href"] for f in index["faces"].values() if "href" in f})
    links = "\n".join(f'<link rel="stylesheet" href="{html.escape(h)}">' for h in fonts)
    out = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(index["title"])}</title>
{links}
<style>
html, body {{ margin: 0; height: 100%; background: #111; overflow: hidden; }}
#stage {{ position: absolute; left: 50%; top: 50%; width: 1920px; height: 1080px; transform-origin: 0 0; }}
#stage > section {{ position: absolute; inset: 0; box-sizing: border-box; display: none; overflow: hidden; }}
#stage > section.on {{ display: flex; }}
section p, section h1, section h2, section h3 {{ margin: 0; }}
#notes {{ position: fixed; left: 0; right: 0; bottom: 0; max-height: 30vh; overflow: auto; background: rgba(0,0,0,.85);
  color: #eee; font: 16px/1.4 Inter, Arial, sans-serif; padding: 12px 20px; display: none; }}
#num {{ position: fixed; right: 12px; bottom: 8px; color: #888; font: 13px Inter, Arial, sans-serif; }}
{css}
</style></head><body>
<div id="stage">
{chr(10).join(slides)}
</div>
<div id="notes"></div><div id="num"></div>
<script>
const S = [...document.querySelectorAll('#stage > section')];
const N = {json.dumps(notes)};
let i = Math.max(0, S.findIndex(s => '#' + s.id === location.hash));
function fit() {{
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  document.getElementById('stage').style.transform = `scale(${{k}}) translate(-50%, -50%)`;
}}
function show(n) {{
  i = Math.min(S.length - 1, Math.max(0, n));
  S.forEach((s, j) => s.classList.toggle('on', j === i));
  S[i].querySelectorAll('video').forEach(v => {{ v.currentTime = 0; v.play().catch(() => {{}}); }});
  document.getElementById('notes').textContent = N[i];
  document.getElementById('num').textContent = (i + 1) + ' / ' + S.length;
  history.replaceState(null, '', '#' + S[i].id);
}}
addEventListener('keydown', e => {{
  if (['ArrowRight', 'PageDown', ' '].includes(e.key)) show(i + 1);
  if (['ArrowLeft', 'PageUp'].includes(e.key)) show(i - 1);
  if (e.key === 'f') document.documentElement.requestFullscreen?.();
  if (e.key === 'n') {{ const n = document.getElementById('notes'); n.style.display = n.style.display === 'block' ? 'none' : 'block'; }}
}});
addEventListener('click', e => show(i + (e.clientX < innerWidth / 3 ? -1 : 1)));
addEventListener('resize', fit);
addEventListener('hashchange', () => show(S.findIndex(s => '#' + s.id === location.hash)));
fit(); show(i);
</script>
</body></html>
"""
    (HERE / "deck.html").write_text(out)
    print(f"wrote {HERE / 'deck.html'} ({len(slides)} slides)")


if __name__ == "__main__":
    main()
