"""Build a contact sheet of tracked crops (proof that the same object is followed)."""
import json, sys, pathlib
import av
from PIL import Image, ImageDraw

run = pathlib.Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
size = 220
d = json.load(open(run / "tracks.json"))
rows = d["tracks"]
picks = [rows[int(i * (len(rows) - 1) / (n - 1))] for i in range(n)]
vid = run / "highlighted.mp4"
want = {r["frame"]: i for i, r in enumerate(picks)}
crops = {}
with av.open(str(vid)) as c:
    s = c.streams.video[0]; idx = 0
    for fr in c.decode(s):
        if idx in want:
            im = fr.to_image()
            bb = picks[want[idx]]["bbox_xyxy"]
            if bb:
                cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                box = (max(0, cx - size / 2), max(0, cy - size / 2), min(im.width, cx + size / 2), min(im.height, cy + size / 2))
                r0 = [x for x in picks if x["frame"] == idx][0]
                crops[idx] = (im.crop(box).resize((size, size)), idx, f"f{idx} s={r0['score']:.2f}")
        idx += 1
sheet = Image.new("RGB", (size * n, size + 16), (20, 20, 20))
dr = ImageDraw.Draw(sheet)
for i, r in enumerate(picks):
    item = crops.get(r["frame"])
    if not item: continue
    im, f, txt = item
    sheet.paste(im, (i * size, 16)); dr.text((i * size + 4, 2), txt, fill=(255, 255, 0))
out = run / "contact_sheet.png"; sheet.save(out); print(out)
