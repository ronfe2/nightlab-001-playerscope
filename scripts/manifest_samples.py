import av, json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent / "samples"
rows = []
for p in sorted(root.rglob("*.mp4")):
    if "raw" in p.parts: continue
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        dur = float(s.duration * s.time_base) if s.duration else None
        rows.append(dict(path=str(p.relative_to(root.parent)), w=s.codec_context.width, h=s.codec_context.height,
                         fps=round(float(s.average_rate), 2) if s.average_rate else None,
                         frames=s.frames, dur=round(dur, 2) if dur else None,
                         mb=round(p.stat().st_size/1e6, 2)))
print(json.dumps(rows, ensure_ascii=False, indent=1))
