#!/usr/bin/env python3
"""NL-001 PlayerScope: single-object prompt -> SAM 3.1 (MLX) video tracking.

Pipeline: decode frames (PyAV) -> SAM3VideoSession -> point/box prompt on frame 0
-> propagate_in_video (stateful Object Multiplex memory) -> mask export + JSON
per-frame geometry + highlighted MP4.

Example:
  .venv/bin/python scripts/run_nl001.py \
    --video samples/A_single/A_single_640x480_10fps.mp4 \
    --box 210,300,320,430 --out runs/A_box
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "models" / "appautomaton-sam3.1-multiplex"


def peak_rss_mb() -> float:
    # macOS ru_maxrss is bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def decode(path: Path, max_frames: int | None, stride: int = 1) -> tuple[list[np.ndarray], float]:
    frames: list[np.ndarray] = []
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        for i, frame in enumerate(c.decode(stream)):
            if i % stride:
                continue
            frames.append(frame.to_ndarray(format="rgb24"))
            if max_frames and len(frames) >= max_frames:
                break
    return frames, fps / stride


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def render(frame: np.ndarray, mask: np.ndarray | None, text: str) -> np.ndarray:
    out = frame.copy()
    if mask is not None and mask.any():
        tint = np.zeros_like(out)
        tint[..., 0] = 255
        sel = mask.astype(bool)
        out[sel] = (0.45 * out[sel] + 0.55 * tint[sel]).astype(np.uint8)
        bb = mask_bbox(sel)
        if bb:
            x0, y0, x1, y1 = (int(v) for v in bb)
            out[max(0, y0 - 2):y0 + 2, x0:x1 + 1] = (0, 255, 0)
            out[y1 - 1:y1 + 2, x0:x1 + 1] = (0, 255, 0)
            out[y0:y1 + 1, max(0, x0 - 2):x0 + 2] = (0, 255, 0)
            out[y0:y1 + 1, x1 - 1:x1 + 2] = (0, 255, 0)
    # tiny 5x7 bitmap text is overkill; draw a progress bar instead of text
    h, w = out.shape[:2]
    out[0:2, 0:w] = (0, 0, 0)
    return out


def encode(frames: list[np.ndarray], path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=max(1, int(round(fps))))
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": "20", "preset": "veryfast"}
        for arr in frames:
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", help="x0,y0,x1,y1 in pixels (frame 0)")
    ap.add_argument("--point", help="x,y in pixels (frame 0)")
    ap.add_argument("--prompt-frame", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--object-id", type=int, default=0,
        help="public object id; use 0 for the first object (mlx-cv 0.0.4 maps mux assignments to 0-based ids)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()

    from mlx_cv.models.sam3 import SAM3VideoSession

    session_api = SAM3VideoSession.from_pretrained(str(CKPT))
    t_model = time.perf_counter() - t_load0

    frames, fps = decode(Path(args.video), args.max_frames or None, args.stride)
    t_pre0 = time.perf_counter()
    state = session_api.start_session(frames=frames)
    sid = state.session_id
    t_pre = time.perf_counter() - t_pre0

    if args.box:
        vals = [float(v) for v in args.box.split(",")]
        object_id = session_api.add_prompt(sid, frame_index=args.prompt_frame, object_id=args.object_id, box=[vals])
        prompt = {"type": "box", "coords": vals}
    elif args.point:
        vals = [float(v) for v in args.point.split(",")]
        object_id = session_api.add_prompt(
            sid, frame_index=args.prompt_frame, object_id=args.object_id,
            points=[vals], labels=[1]
        )
        prompt = {"type": "point", "coords": vals}
    else:
        raise SystemExit("provide --box or --point")

    t0 = time.perf_counter()
    result = session_api.propagate_in_video(sid, start_frame_index=args.prompt_frame)
    t_prop = time.perf_counter() - t0

    rows, masks, rendered = [], [], []
    obj_idx = list(result.frames[0].tracks.ids).index(object_id)
    for res in result.frames:
        m = res.masks.data[obj_idx] if res.masks is not None else None
        score = float(res.tracks.scores[obj_idx]) if res.tracks.scores is not None else None
        rows.append(
            {
                "frame": int(res.tracks.frame_index),
                "object_id": int(object_id),
                "score": score,
                "bbox_xyxy": mask_bbox(m) if m is not None else None,
                "area_px": int(m.sum()) if m is not None else 0,
            }
        )
        if m is not None:
            masks.append(m)
        if not args.no_video:
            rendered.append(render(frames[int(res.tracks.frame_index)], m, ""))

    meta = {
        "video": str(Path(args.video).resolve()),
        "script": str(Path(__file__).resolve()),
        "checkpoint": str(CKPT),
        "model": "appautomaton/sam3.1-multiplex-bf16-mlx",
        "framework": "mlx-cv 0.0.4 (SAM3VideoSession, Object Multiplex tracker)",
        "prompt": prompt,
        "prompt_frame": args.prompt_frame,
        "seed_object_id": int(object_id),
        "frames_tracked": len(result.frames),
        "source_fps": round(fps, 3),
        "stride": args.stride,
        "timing_s": {
            "model_load": round(t_model, 2),
            "preprocess": round(t_pre, 2),
            "propagate_total": round(t_prop, 2),
            "per_frame_ms": round(1000 * t_prop / max(1, len(result.frames)), 1),
            "avg_fps": round(len(result.frames) / t_prop, 3) if t_prop else None,
        },
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "tracking_mechanism": "stateful multiplex memory (7-memory temporal attention), propagate_in_video",
        "tag": args.tag,
    }

    (out / "tracks.json").write_text(json.dumps({"meta": meta, "tracks": rows}, indent=1))
    if masks:
        np.savez_compressed(out / "masks.npz", masks=np.stack(masks).astype(np.bool_),
                            frame_indices=np.array([r["frame"] for r in rows]))
    if rendered:
        encode(rendered, out / "highlighted.mp4", fps)
    print(json.dumps(meta, indent=1))
    print(f"out: {out}")


if __name__ == "__main__":
    main()
