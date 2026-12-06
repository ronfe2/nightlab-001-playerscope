"""P2: VLM-only comparison on cached SAM masks (no new SAM pass).
Variants: T1@8 (baseline), T1@16 (dense sampling), T2@8 (local crop, fixed indexing)."""
import json, sys, pathlib
import numpy as np
sys.path.insert(0, "app")
import pipeline as pl

RUN = pathlib.Path("runs/A_single_box_10fps")
res = json.loads((RUN / "tracks.json").read_text())
rows = res["tracks"]
mf = RUN / "masks_raw.npz"
if not mf.exists():
    mf = RUN / "masks.npz"
raw = np.load(mf)["masks"]
guard = pl.track_guard(raw, rows)
clean = guard["clean_masks"]
metas = [{"frame": r["frame"], "score": r["score"], "raw": g["raw"], "clean": g["clean"],
          "state": g["state"], "flags": g["flags"]} for r, g in zip(rows, guard["frames"])]
frames, fps = pl.decode_video(res["meta"]["video"])

out = {"guard": guard["summary"], "variants": []}
for name, n, style in [("T1_8", 8, "t1"), ("T1_16", 16, "t1"), ("T2_8", 8, "t2")]:
    idx = [int(round(i * (len(frames) - 1) / (n - 1))) for i in range(n)]
    times = [round(f / fps, 2) for f in idx]
    t1, t2 = pl.build_crops(frames, clean, metas, idx, RUN / "p2" / name, style)
    imgs = t2 if style == "t2" else t1
    v = pl.run_vlm(imgs, times)
    eg = pl.evidence_guard(v["events"], metas, times, fps)
    rec = {"variant": name, "n_frames": n, "style": style, "prompt_tokens": v["prompt_tokens"],
           "generation_tokens": v["generation_tokens"], "latency_s": v["latency_s"],
           "events": eg["events"], "summary": eg["summary"], "raw_text": v["text"][:1500],
           "sample_times": times}
    out["variants"].append(rec)
    print(f"[{name}] {v['latency_s']}s tok={v['prompt_tokens']}/{v['generation_tokens']} "
          f"events={len(eg['events'])} ok={eg['summary']['ok']} unc={eg['summary']['uncertain']}")
    for e in eg["events"][:4]:
        print("   ", e.get("start_s"), "-", e.get("end_s"), "|", str(e.get("observed_action"))[:70],
              "| ball:", e.get("ball_state"), "|", e.get("guard_verdict"), e.get("guard_flags"))
(RUN / "p2" / "variants.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("saved", RUN / "p2/variants.json")
