"""Contact sheet using TrackGuard clean masks (renders from the source video)."""
import argparse, importlib.util, json, pathlib
import av, numpy as np
from PIL import Image, ImageDraw

spec = importlib.util.spec_from_file_location("r", pathlib.Path(__file__).with_name("run_nl001.py"))
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("-n", type=int, default=6)
a = ap.parse_args(); run = pathlib.Path(a.run)
g = json.loads((run / "guard.json").read_text())
tracks = json.loads((run / "tracks.json").read_text())
video = tracks["meta"]["video"]
clean = np.load(run / "guard_masks.npz")["masks"]
frames, fps = r.decode(pathlib.Path(video), None)
n = len(g["frames"]); picks = [g["frames"][int(i * (n - 1) / (a.n - 1))] for i in range(a.n)]
size, tiles = 220, []
for rec in picks:
    f = rec["frame"]; bb = rec["clean"]["bbox"] or rec["raw"]["bbox"]
    vis = r.render(frames[f], clean[f], "")
    im = Image.fromarray(vis)
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    box = (max(0, cx - size / 2), max(0, cy - size / 2), min(im.width, cx + size / 2), min(im.height, cy + size / 2))
    tiles.append((im.crop(box).resize((size, size)), f"f{f} {rec['state']}"))
sheet = Image.new("RGB", (size * len(tiles), size + 16), (18, 18, 20)); d = ImageDraw.Draw(sheet)
for i, (im, txt) in enumerate(tiles):
    sheet.paste(im, (i * size, 16)); d.text((i * size + 4, 2), txt, fill=(255, 255, 0))
out = run / "contact_sheet_clean.png"; sheet.save(out); print(out)
