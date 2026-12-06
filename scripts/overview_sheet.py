"""Build the NL-001 review sheet: first frame + tracking strip per sample, with CJK labels."""
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"

def font(sz):
    return ImageFont.truetype(FONT, sz)

SAMPLES = [
    dict(key="A", name="A · 单人踩单车", first="samples/A_single/A_single__first_frame.png",
         strip="runs/A_single_box_10fps/contact_sheet.png", tracks="runs/A_single_box_10fps/tracks.json",
         note="源片 640×480（4:3 带黑边，未裁切）/ 10 fps 抽帧 / box prompt", target="红衣踩单车球员"),
    dict(key="B", name="B · 转播广角跑位", first="samples/B_match/B_match__first_frame.png",
         strip="runs/B_match_box_10fps/contact_sheet.png", tracks="runs/B_match_box_10fps/tracks.json",
         note="1280×720 / 10 fps 抽帧 / box prompt", target="白衣持球球员（后转向边线）"),
    dict(key="C", name="C · 人群交错 / 遮挡", first="samples/C_occlusion/C_occlusion__first_frame.png",
         strip="runs/C_occlusion_box_10fps/contact_sheet.png", tracks="runs/C_occlusion_box_10fps/tracks.json",
         note="1280×720 / 10 fps 抽帧 / box prompt", target="绿队中场球员（穿越人群）"),
]

FH, SW, PAD, HEAD = 300, 700, 16, 34
W = 40 + FH * 1280 // 720 + PAD * 3 + SW + 10  # wide enough for the 16:9 first frame column


def main() -> None:
    cells = []
    for s in SAMPLES:
        first = Image.open(ROOT / s["first"]).convert("RGB")
        ph = int(FH)
        pw = int(first.width * ph / first.height)
        first = first.resize((pw, ph))
        strip = Image.open(ROOT / s["strip"]).convert("RGB")
        sh = int(SW * strip.height / strip.width)
        strip = strip.resize((SW, sh))
        d = json.loads((ROOT / s["tracks"]).read_text())
        m, t = d["meta"], d["tracks"]
        present = sum(1 for r in t if r["bbox_xyxy"])
        sc = [r["score"] for r in t if r["bbox_xyxy"]]
        s["stats"] = (f"帧数 {m['frames_tracked']} · 有掩码 {present} · "
                      f"score {min(sc):.2f}–{max(sc):.2f} · {m['timing_s']['avg_fps']:.2f} FPS · "
                      f"峰值内存 {m['peak_rss_mb']/1000:.1f} GB")
        cells.append((s, first, pw, strip, sh))

    colw = max(c[2] for c in cells)
    H = PAD + sum(HEAD + FH + PAD for _ in cells) + 8
    sheet = Image.new("RGB", (PAD + colw + PAD + SW + PAD, H), (16, 17, 20))
    dr = ImageDraw.Draw(sheet)
    f_title, f_body, f_small = font(19), font(14), font(12)

    dr.text((PAD, 6), "NL-001 PlayerScope · 三样例首帧与追踪证据", font=font(20), fill=(120, 230, 160))
    y = 40
    for s, first, pw, strip, sh in cells:
        dr.rectangle([PAD, y, PAD + colw + PAD + SW, y + HEAD - 8], fill=(20, 70, 50))
        dr.text((PAD + 8, y + 4), s["name"], font=f_title, fill=(240, 250, 240))
        dr.text((PAD + 8 + 210, y + 8), f"{s['note']}   |   目标：{s['target']}", font=f_small, fill=(180, 220, 200))
        y += HEAD
        sheet.paste(first, (PAD, y))
        dr.text((PAD + pw + 6, y + 2), "首帧", font=f_small, fill=(255, 235, 120))
        dr.text((PAD + pw + 6, y + 20), "↑ 供选目标", font=f_small, fill=(150, 170, 160))
        sx = PAD + colw + PAD
        dr.rectangle([sx - 2, y - 2, sx + SW + 2, y + sh + 2], outline=(0, 200, 120), width=2)
        sheet.paste(strip, (sx, y))
        dr.text((sx, y + sh + 6), "追踪缩略：同一目标跨帧裁剪（绿框=掩码外接框，红色=掩码叠加染色）",
                font=f_small, fill=(200, 220, 210))
        dr.text((sx, y + sh + 24), s["stats"], font=f_body, fill=(255, 235, 120))
        y += max(FH, sh) + PAD
    out = ROOT / "deliverables/NL-001-物料/00_总览_三样例首帧与追踪.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
