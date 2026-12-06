"""Render raw-vs-clean mask comparisons for flagged frame windows (TrackGuard evidence)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
CW, CH = 300, 220


def font(sz: int):
    return ImageFont.truetype(FONT, sz)


def load_frames(video: str) -> list[np.ndarray]:
    out = []
    with av.open(video) as c:
        for fr in c.decode(c.streams.video[0]):
            out.append(fr.to_ndarray(format="rgb24"))
    return out


def tint(img: np.ndarray, mask: np.ndarray, rgb, alpha=0.55) -> np.ndarray:
    out = img.astype(np.float32)
    sel = mask.astype(bool)
    if sel.any():
        col = np.zeros_like(out)
        col[..., 0], col[..., 1], col[..., 2] = rgb
        out[sel] = (1 - alpha) * out[sel] + alpha * col[sel]
    return out.astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--windows", required=True, help="e.g. 37-46,74-89")
    ap.add_argument("--video", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    g = json.loads((run / "guard.json").read_text())
    frames_meta = {r["frame"]: r for r in g["frames"]}
    raw = np.load(run / "masks.npz")["masks"]
    clean = np.load(run / "guard_masks.npz")["masks"]
    video = load_frames(args.video)

    picks: list[int] = []
    for spec in args.windows.split(","):
        a, b = spec.split("-")
        picks += list(range(int(a), int(b) + 1))
    tiles = []
    for f in picks:
        rec = frames_meta[f]
        img = video[f]
        raw_m, clean_m = raw[f].astype(bool), clean[f].astype(bool)
        polluted = raw_m & ~clean_m
        vis = tint(img, clean_m, (0, 255, 90), 0.45)
        vis = tint(vis, polluted, (255, 60, 60), 0.75)
        bb = rec["clean"]["bbox"] or rec["raw"]["bbox"]
        if bb:
            cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        else:
            cx, cy = img.shape[1] / 2, img.shape[0] / 2
        x0 = int(max(0, min(img.shape[1] - CW, cx - CW / 2)))
        y0 = int(max(0, min(img.shape[0] - CH, cy - CH / 2)))
        crop = vis[y0:y0 + CH, x0:x0 + CW]
        im = Image.fromarray(crop).resize((CW * 2, CH * 2), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        # raw bbox (yellow dashed-ish) vs clean bbox (green)
        def rect(b, col, w=2):
            if not b:
                return
            d.rectangle([(b[0] - x0) * 2, (b[1] - y0) * 2, (b[2] - x0) * 2, (b[3] - y0) * 2], outline=col, width=w)
        rect(rec["raw"]["bbox"], (255, 220, 0), 1)
        rect(rec["clean"]["bbox"], (0, 255, 120), 3)
        head = f"f{f} {rec['state']} raw w={rec['raw']['bbox'][2]-rec['raw']['bbox'][0]+1 if rec['raw']['bbox'] else 0}"
        d.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
        d.text((4, 3), head, font=font(12), fill=(255, 255, 255))
        tail = "flags: " + (", ".join(rec["flags"]) or "-")
        d.rectangle([0, im.height - 18, im.width, im.height], fill=(0, 0, 0))
        d.text((4, im.height - 16), tail, font=font(11), fill=(255, 200, 120))
        tiles.append(im)

    cols = min(5, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * CW * 2, rows * CH * 2 + 26), (12, 12, 14))
    dr = ImageDraw.Draw(sheet)
    dr.text((6, 6), f"{run.name} · raw(红=污染成分, 黄框) vs clean(绿=主目标, 绿框) · TrackGuard",
            font=font(13), fill=(180, 240, 200))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * CW * 2, 26 + (i // cols) * CH * 2))
    out = run / f"guard_compare_{args.windows.replace(',', '_')}.png"
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
