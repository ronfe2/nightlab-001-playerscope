"""NL-001 TrackGuard: post-process SAM 3.1 masks with connected components.

Does NOT touch SAM's internal memory. For each frame it splits the raw mask into
connected components, picks the one that best continues the previous reliable
object (IoU + centroid distance + area ratio), and reports clean geometry plus a
valid / suspect / lost verdict. Raw results are preserved alongside.

Usage: .venv/bin/python scripts/trackguard.py runs/<tag> [--window 39-44,76-87]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PAD = 0.45          # allowed area deviation before flagging
JUMP_K = 4.0        # centroid jump tolerance, in units of sqrt(area)
MIN_FILL = 0.25     # component fill ratio (area / bbox area)
MIN_AREA_ABS = 25   # ignore speckle


def component_candidates(mask: np.ndarray) -> list[dict]:
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA_ABS:
            continue
        out.append({"label": i, "bbox": [int(x), int(y), int(x + w - 1), int(y + h - 1)],
                    "area": int(area), "centroid": (float(cents[i][0]), float(cents[i][1])),
                    "fill": float(area) / float(max(1, w * h))})
    return out


def pick(cands: list[dict], prev: dict | None) -> tuple[dict | None, dict]:
    """Choose the component that continues `prev`; return (choice, diagnostics)."""
    if not cands:
        return None, {"reason": "no_component"}
    if prev is None:
        best = max(cands, key=lambda c: c["area"])
        return best, {"reason": "first_frame_largest", "n_candidates": len(cands)}
    px, py = prev["centroid"]
    scale = max(4.0, np.sqrt(prev["area"]))
    scored = []
    for c in cands:
        d = float(np.hypot(c["centroid"][0] - px, c["centroid"][1] - py))
        area_ratio = c["area"] / max(1.0, prev["area"])
        iou = bbox_iou(c["bbox"], prev["bbox"])
        # lower is better; position dominates, area continuity breaks ties
        score = d / scale + 1.2 * abs(np.log(max(area_ratio, 1e-3))) - 0.8 * iou
        scored.append((score, d, area_ratio, iou, c))
    scored.sort(key=lambda t: t[0])
    best_score, d, ratio, iou, best = scored[0]
    return best, {"reason": "continuity", "n_candidates": len(cands), "dist_px": round(d, 1),
                  "area_ratio": round(float(ratio), 3), "bbox_iou_prev": round(float(iou), 3),
                  "score": round(float(best_score), 3),
                  "runner_up_dist": round(scored[1][1], 1) if len(scored) > 1 else None}


def bbox_iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 < x0 or y1 < y0:
        return 0.0
    inter = (x1 - x0 + 1) * (y1 - y0 + 1)
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    ub = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return inter / float(ua + ub - inter)


def run(run_dir: Path) -> dict:
    tracks = json.loads((run_dir / "tracks.json").read_text())
    meta, rows = tracks["meta"], tracks["tracks"]
    raw = np.load(run_dir / "masks.npz")["masks"]
    prev, out, clean_masks = None, [], []
    widths = []
    for i, (row, mask) in enumerate(zip(rows, raw)):
        cands = component_candidates(mask)
        choice, diag = pick(cands, prev)
        rb = row["bbox_xyxy"]
        rec = {
            "frame": i,
            "raw": {"bbox": [round(v) for v in rb] if rb else None, "area": row["area_px"],
                    "fill": round(row["area_px"] / max(1.0, (rb[2] - rb[0] + 1) * (rb[3] - rb[1] + 1)), 3) if rb else 0.0,
                    "score": round(row["score"], 3)},
            "n_components": len(cands),
            "flags": [],
        }
        if choice is None:
            rec.update(state="lost", clean={"bbox": None, "area": 0, "fill": 0.0}, pick=diag)
            clean_masks.append(np.zeros_like(mask))
            out.append(rec)
            continue
        cb = choice["bbox"]
        cw, ch = cb[2] - cb[0] + 1, cb[3] - cb[1] + 1
        widths.append(cw)
        med = float(np.median(widths[-15:])) if widths else cw
        rec["clean"] = {"bbox": cb, "area": choice["area"], "fill": round(choice["fill"], 3),
                        "w": cw, "h": ch, "centroid": [round(v, 1) for v in choice["centroid"]]}
        if prev is not None:
            r = choice["area"] / max(1.0, prev["area"])
            jump = float(np.hypot(choice["centroid"][0] - prev["centroid"][0],
                                  choice["centroid"][1] - prev["centroid"][1]))
            if r < 1 - PAD or r > 1 + PAD:
                rec["flags"].append(f"area_{'drop' if r < 1 else 'jump'}")
            if jump > JUMP_K * max(4.0, np.sqrt(prev["area"])):
                rec["flags"].append("pos_jump")
        if choice["fill"] < MIN_FILL:
            rec["flags"].append("low_fill")
        if cw > 3 * med:
            rec["flags"].append("width_anomaly")
        if rb and rb[2] - rb[0] + 1 > 2.5 * cw:
            rec["flags"].append("raw_multi_component")
        rec["state"] = "suspect" if rec["flags"] else "valid"
        rec["pick"] = diag
        prev = choice
        clean_masks.append((np.asarray(mask) & (cv2.connectedComponents(mask.astype(np.uint8), 8)[1] == choice["label"])))
        out.append(rec)

    states = [r["state"] for r in out]
    summary = {
        "run": run_dir.name,
        "frames": len(out),
        "valid": states.count("valid"), "suspect": states.count("suspect"), "lost": states.count("lost"),
        "raw_frames_with_wide_bbox": sum(1 for r in out if r["raw"]["bbox"] and
                                         r["raw"]["bbox"][2] - r["raw"]["bbox"][0] + 1 > 3 * 18),
        "raw_median_width": float(np.median([r["raw"]["bbox"][2] - r["raw"]["bbox"][0] + 1
                                             for r in out if r["raw"]["bbox"]])),
        "clean_median_width": float(np.median([r["clean"]["bbox"][2] - r["clean"]["bbox"][0] + 1
                                               for r in out if r["clean"]["bbox"]])),
        "raw_min_fill": round(min(r["raw"]["fill"] for r in out), 3),
        "clean_min_fill": round(min(r["clean"]["fill"] for r in out), 3),
        "clean_median_fill": round(float(np.median([r["clean"]["fill"] for r in out])), 3),
        "raw_median_fill": round(float(np.median([r["raw"]["fill"] for r in out])), 3),
        "source": meta.get("tag", ""),
        "model_fps": meta["timing_s"]["avg_fps"],
    }
    (run_dir / "guard.json").write_text(json.dumps({"summary": summary, "frames": out}, indent=1))
    np.savez_compressed(run_dir / "guard_masks.npz", masks=np.stack(clean_masks).astype(np.bool_))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    for r in args.runs:
        print(json.dumps(run(Path(r)), indent=1))


if __name__ == "__main__":
    main()
