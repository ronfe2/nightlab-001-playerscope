"""Post-hoc report for a product run dir: contact sheet + summary."""
import json, sys, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import importlib.util

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import pipeline as p
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"

run = pathlib.Path(sys.argv[1])
res = json.loads((run / "result.json").read_text())
meta = res["meta"]
frames, fps = p.decode_video(meta["video"])
clean = np.load(run / "masks_clean.npz")["masks"]
trk = meta["tracking"]
size, n = 220, 8
picks = [trk[int(i * (len(trk) - 1) / (n - 1))] for i in range(n)]
tiles = []
for m in picks:
    f = m["frame"]; bb = m["clean"]["bbox"] or m["raw"]["bbox"]
    vis = p.overlay_mask(frames[f], clean[f], bb)
    im = Image.fromarray(vis)
    if bb:
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    else:
        cx, cy = im.width / 2, im.height / 2
    x0 = int(min(max(0, cx - size / 2), max(0, im.width - size)))
    y0 = int(min(max(0, cy - size / 2), max(0, im.height - size)))
    tiles.append((im.crop((x0, y0, x0 + size, y0 + size)).resize((size, size)),
                  f"f{f} {f/fps:.1f}s {m['state']}"))
sheet = Image.new("RGB", (size * len(tiles), size + 16), (18, 18, 20))
d = ImageDraw.Draw(sheet); f12 = ImageFont.truetype(FONT, 11)
for i, (im, txt) in enumerate(tiles):
    sheet.paste(im, (i * size, 16)); d.text((i * size + 3, 2), txt, fill=(255, 235, 120), font=f12)
sheet.save(run / "contact_sheet.png")
print(json.dumps({k: meta[k] for k in ("guard_summary", "evidence_guard", "preview")}, ensure_ascii=False))
print("cards:", len(res["events"]), "|", run / "contact_sheet.png")
