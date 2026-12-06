"""NL-001 PlayerScope — core pipeline (v2, two-stage + cache + partial recovery).

Stage 1 `track()`      : video -> prompt -> SAM 3.1 (MLX) -> TrackGuard -> masks / highlighted.mp4 /
                         quality_timeline.png / track.json (with a cache key)
Stage 2 `understand()` : track.json -> sample N frames -> local Qwen3-VL -> EvidenceGuard -> result.json

Stage 2 can be re-run alone (never re-runs SAM) when the VLM output is truncated or fails.
All inference is local; no paid APIs.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAM_CKPT = ROOT / "models" / "appautomaton-sam3.1-multiplex"
VLM_PATH = ROOT / "models" / "qwen3vl-8b-4bit"
SAM_MODEL_ID = "appautomaton/sam3.1-multiplex-bf16-mlx@c087cfe"
VLM_MODEL_ID = "mlx-community/Qwen3-VL-8B-Instruct-4bit@defcdea"

SEC_PER_FRAME = 1.75        # measured on M3 Max, used for ETA only
DEFAULT_MAX_TOKENS = 2048

# ---------------------------------------------------------------- media I/O


def decode_video(path: str | Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    frames: list[np.ndarray] = []
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 10.0
        for fr in c.decode(stream):
            frames.append(fr.to_ndarray(format="rgb24"))
            if max_frames and len(frames) >= max_frames:
                break
    return frames, fps


def write_video(frames: list[np.ndarray], path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=max(1, int(round(fps))))
        s.width, s.height, s.pix_fmt = w - (w % 2), h - (h % 2), "yuv420p"
        s.options = {"crf": "20", "preset": "veryfast"}
        for arr in frames:
            if (arr.shape[1], arr.shape[0]) != (s.width, s.height):
                arr = cv2.resize(arr, (s.width, s.height))
            for pkt in s.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def overlay_mask(frame: np.ndarray, mask: np.ndarray | None, bbox=None, color=(0, 255, 90)) -> np.ndarray:
    out = frame.copy()
    if mask is not None and mask.any():
        sel = mask.astype(bool)
        out[sel] = (0.5 * out[sel] + 0.5 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2, lineType=cv2.LINE_AA)
    if bbox:
        x0, y0, x1, y1 = (int(v) for v in bbox)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
    return out


def plan_tracking(n_frames: int, src_fps: float, track_fps: str | float) -> dict[str, Any]:
    """Map the user's tracking-fps choice onto concrete source-frame indices."""
    if track_fps in ("native", None):
        step = 1.0
        label = f"native ({src_fps:.2f} fps)"
    else:
        want = float(track_fps)
        step = max(1.0, src_fps / want)
        label = f"{want:g} fps"
    idx = []
    k = 0
    while True:
        f = int(round(k * step))
        if f >= n_frames:
            break
        idx.append(f)
        k += 1
    eff_fps = src_fps / step
    return {"indices": idx, "effective_fps": round(eff_fps, 3), "label": label, "step": step,
            "frames": len(idx), "est_seconds": round(len(idx) * SEC_PER_FRAME, 1)}


def cache_key(video: Path, kind: str, coords, track_fps: str | float) -> str:
    h = hashlib.sha256()
    with open(video, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    payload = json.dumps({"v": h.hexdigest()[:16], "prompt": [kind, [round(float(c), 2) for c in coords]],
                          "track_fps": track_fps, "sam": SAM_MODEL_ID}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- SAM


_SAM = None


def sam():
    global _SAM
    if _SAM is None:
        from mlx_cv.models.sam3 import SAM3VideoSession

        _SAM = SAM3VideoSession.from_pretrained(str(SAM_CKPT))
    return _SAM


def _prompt(sess, sid, kind: str, coords):
    if kind == "point":
        x, y = coords
        return sess.add_prompt(sid, frame_index=0, object_id=0, points=[[x, y]], labels=[1])
    x0, y0, x1, y1 = coords
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 - x0 < 4 or y1 - y0 < 4:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, y0, x1, y1 = cx - 6, cy - 6, cx + 6, cy + 6
    return sess.add_prompt(sid, frame_index=0, object_id=0, box=[x0, y0, x1, y1])


def preview_mask(frames: list[np.ndarray], kind: str, coords) -> dict[str, Any]:
    """Single-frame prompt check: does the mask actually cover what the user pointed at?"""
    sess = sam()
    st = sess.start_session(frames=[frames[0]])
    _prompt(sess, st.session_id, kind, coords)
    res = sess.propagate_in_video(st.session_id, max_frame_num_to_track=1)
    frame = res.frames[0]
    mask = frame.masks.data[0]
    ys, xs = np.nonzero(mask)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None
    area = int(mask.sum())
    h, w = mask.shape
    fill = area / max(1, (bbox[2] - bbox[0] + 1) * (bbox[3] - bbox[1] + 1)) if bbox else 0.0
    warnings = []
    if bbox is None or area < 40:
        warnings.append("掩码几乎为空：选点可能落在背景上")
    else:
        if kind == "point":
            inside = mask[int(coords[1]), int(coords[0])] if 0 <= int(coords[1]) < h and 0 <= int(coords[0]) < w else False
            if not inside:
                warnings.append("点选位置不在掩码内：可能抓错对象")
        if fill < 0.15:
            warnings.append(f"掩码填充率偏低({fill:.2f})：可能是细长/碎片目标")
        if bbox[2] - bbox[0] > 0.6 * w:
            warnings.append("掩码横向跨度过大：可能把多个对象一起圈进来了")
        if kind == "box":
            bx0, by0, bx1, by1 = (int(v) for v in coords)
            bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
            inside_ratio = area / float(bw * bh)
            if inside_ratio < 0.25:
                warnings.append(f"掩码只占框内面积的 {inside_ratio:.0%}：框可能压在草地上、没框住人")
            inter = max(0, min(bbox[2], bx1) - max(bbox[0], bx0)) * max(0, min(bbox[3], by1) - max(bbox[1], by0))
            if inter <= 0:
                warnings.append("掩码与框不重叠：框选位置可能有误")
        bx0, by0, bx1, by1 = (int(v) for v in coords) if kind == "box" else (bbox[0], bbox[1], bbox[2], bbox[3])
        edges = sum([bbox[0] <= bx0 + 1, bbox[1] <= by0 + 1, bbox[2] >= bx1 - 1, bbox[3] >= by1 - 1])
        if edges >= 3 and area < 0.25 * (bx1 - bx0 + 1) * (by1 - by0 + 1):
            warnings.append("掩码贴着框的三条以上边且面积很小：很像误抓地面/阴影")
    return {"mask": mask, "bbox": bbox, "area": area, "fill": round(float(fill), 3),
            "score": float(frame.tracks.scores[0]), "warnings": warnings,
            "overlay": overlay_mask(frames[0], mask, bbox)}


# ---------------------------------------------------------------- TrackGuard

PAD, JUMP_K, MIN_FILL, MIN_AREA_ABS = 0.45, 4.0, 0.25, 25


def _components(mask: np.ndarray) -> list[dict]:
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA_ABS:
            continue
        out.append({"label": i, "bbox": [int(x), int(y), int(x + w - 1), int(y + h - 1)], "area": int(area),
                    "centroid": (float(cents[i][0]), float(cents[i][1])),
                    "fill": float(area) / float(max(1, w * h))})
    return out


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 < x0 or y1 < y0:
        return 0.0
    inter = (x1 - x0 + 1) * (y1 - y0 + 1)
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    ub = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return inter / float(ua + ub - inter)


def track_guard(raw_masks: np.ndarray, rows: list[dict]) -> dict[str, Any]:
    prev, out, clean = None, [], []
    widths: list[int] = []
    for i, (row, mask) in enumerate(zip(rows, raw_masks)):
        cands = _components(mask)
        rb = row.get("bbox_xyxy")
        rec: dict[str, Any] = {"frame": i,
                               "raw": {"bbox": [round(v) for v in rb] if rb else None, "area": row["area_px"],
                                       "score": round(float(row["score"]), 3)},
                               "n_components": len(cands), "flags": []}
        if rb:
            rw, rh = rb[2] - rb[0] + 1, rb[3] - rb[1] + 1
            rec["raw"]["fill"] = round(row["area_px"] / max(1.0, rw * rh), 3)
            rec["raw"]["w"], rec["raw"]["h"] = int(rw), int(rh)
        if not cands:
            rec.update(state="lost", clean={"bbox": None, "area": 0, "fill": 0.0})
            clean.append(np.zeros_like(mask))
            out.append(rec)
            continue
        if prev is None:
            best = max(cands, key=lambda c: c["area"])
        else:
            scale = max(4.0, np.sqrt(prev["area"]))
            scored = []
            for c in cands:
                d = float(np.hypot(c["centroid"][0] - prev["centroid"][0], c["centroid"][1] - prev["centroid"][1]))
                ratio = c["area"] / max(1.0, prev["area"])
                scored.append((d / scale + 1.2 * abs(np.log(max(ratio, 1e-3))) - 0.8 * _iou(c["bbox"], prev["bbox"]), c))
            scored.sort(key=lambda t: t[0])
            best = scored[0][1]
        cb = best["bbox"]
        cw, ch = cb[2] - cb[0] + 1, cb[3] - cb[1] + 1
        widths.append(cw)
        med = float(np.median(widths[-15:]))
        rec["clean"] = {"bbox": cb, "area": best["area"], "fill": round(best["fill"], 3), "w": cw, "h": ch,
                        "centroid": [round(v, 1) for v in best["centroid"]]}
        if prev is not None:
            r = best["area"] / max(1.0, prev["area"])
            jump = float(np.hypot(best["centroid"][0] - prev["centroid"][0], best["centroid"][1] - prev["centroid"][1]))
            if r < 1 - PAD or r > 1 + PAD:
                rec["flags"].append("area_drop" if r < 1 else "area_jump")
            if jump > JUMP_K * max(4.0, np.sqrt(prev["area"])):
                rec["flags"].append("pos_jump")
        if best["fill"] < MIN_FILL:
            rec["flags"].append("low_fill")
        if cw > 3 * med:
            rec["flags"].append("width_anomaly")
        if rb and rec["raw"].get("w", 0) > 2.5 * cw:
            rec["flags"].append("raw_multi_component")
        rec["state"] = "suspect" if rec["flags"] else "valid"
        prev = best
        lab = cv2.connectedComponents(mask.astype(np.uint8), 8)[1]
        clean.append(np.asarray(mask).astype(bool) & (lab == best["label"]))
        out.append(rec)
    states = [r["state"] for r in out]
    summary = {"frames": len(out), "valid": states.count("valid"), "suspect": states.count("suspect"),
               "lost": states.count("lost"),
               "raw_median_width": float(np.median([r["raw"].get("w", 0) for r in out if r["raw"]["bbox"]])),
               "clean_median_width": float(np.median([r["clean"]["w"] for r in out if r["clean"]["bbox"]])),
               "raw_min_fill": min([r["raw"].get("fill", 0) for r in out if r["raw"]["bbox"]] or [0]),
               "clean_min_fill": min([r["clean"]["fill"] for r in out if r["clean"]["bbox"]] or [0])}
    return {"frames": out, "clean_masks": np.stack(clean), "summary": summary}


# ---------------------------------------------------------------- timeline


def quality_timeline(frames_meta: list[dict], path: Path, src_fps: float) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [m["frame"] / src_fps for m in frames_meta]
    score = [m["raw"]["score"] for m in frames_meta]
    fill = [m["clean"]["fill"] for m in frames_meta]
    area = [m["clean"]["area"] for m in frames_meta]
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=130)
    colors = {"valid": "#1f9d55", "suspect": "#d69e2e", "lost": "#c53030"}
    for m in frames_meta:
        ax.axvspan(m["frame"] / src_fps, (m["frame"] + 1) / src_fps, color=colors[m["state"]], alpha=0.18, lw=0)
    ax.plot(t, score, color="#2b6cb0", lw=1.4, label="SAM score")
    ax.plot(t, fill, color="#1f9d55", lw=1.2, label="mask fill ratio")
    ax2 = ax.twinx()
    ax2.plot(t, area, color="#805ad5", lw=1.0, alpha=0.7, label="clean area (px)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("source time (s)")
    ax.set_ylabel("score / fill")
    ax2.set_ylabel("area px", color="#805ad5")
    ax.set_title("tracking quality — green=valid, amber=suspect, red=lost", fontsize=9)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="lower left", ncol=3, framealpha=0.6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- stage 1


@dataclass
class TrackResult:
    workdir: Path
    track: dict[str, Any]

    @property
    def summary_line(self) -> str:
        g = self.track["guard_summary"]
        return (f"追踪完成：{self.track['tracked_frames']} 帧（{self.track['track_fps_label']}） · "
                f"{g['valid']} valid / {g['suspect']} suspect / {g['lost']} lost · "
                f"{self.track['elapsed_s']}s（{self.track['tracked_frames'] / max(1e-6, self.track['elapsed_s']):.2f} FPS）")


def track(video: str | Path, kind: str, coords, workdir: str | Path, *, track_fps: str | float = 10,
          force: bool = False, progress=None) -> TrackResult:
    """Stage 1: SAM + TrackGuard. Cached per (video, prompt, track fps, model)."""
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda *a, **k: None)
    vpath = Path(video)
    key = cache_key(vpath, kind, coords, track_fps)
    tfile = work / "track.json"
    if tfile.exists() and not force:
        cached = json.loads(tfile.read_text())
        if cached.get("cache_key") == key and (work / "highlighted.mp4").exists():
            say("命中缓存：跳过 SAM 追踪")
            return TrackResult(work, cached)

    say("解码视频…")
    frames, src_fps = decode_video(vpath)
    if not frames:
        raise RuntimeError("视频解码失败或为空")
    plan = plan_tracking(len(frames), src_fps, track_fps)
    say(f"原始 {len(frames)} 帧 @ {src_fps:.2f} fps → 追踪 {plan['frames']} 帧（{plan['label']}），"
        f"预计 {plan['est_seconds']:.0f}s")

    sub = [frames[i] for i in plan["indices"]]
    say("首帧掩码校验…")
    prev = preview_mask(sub, kind, coords)
    for w in prev["warnings"]:
        say(f"⚠ {w}")

    sess = sam()
    st = sess.start_session(frames=sub)
    _prompt(sess, st.session_id, kind, coords)
    t0 = time.perf_counter()
    rows, raw_masks = [], []
    for i in range(len(sub)):
        # per-frame call keeps the session's temporal memory (propagate_in_video clears it each call)
        r = sess._run_frame(st, i)
        m = r.masks.data[0]
        ys, xs = np.nonzero(m)
        rows.append({"frame": i, "score": float(r.tracks.scores[0]), "area_px": int(m.sum()),
                     "bbox_xyxy": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) else None})
        raw_masks.append(m)
        if i % 10 == 0 or i == len(sub) - 1:
            say(f"第 {i + 1}/{len(sub)} 帧 · {time.perf_counter() - t0:.0f}s")
    elapsed = time.perf_counter() - t0
    sess.sessions.pop(st.session_id, None)      # free the session's frame/memory buffers
    raw_arr = np.stack(raw_masks)
    np.savez_compressed(work / "masks_raw.npz", masks=raw_arr)

    say("TrackGuard 清洗…")
    guard = track_guard(raw_arr, rows)
    np.savez_compressed(work / "masks_clean.npz", masks=guard["clean_masks"])
    metas = [{"frame": r["frame"], "src_frame": plan["indices"][r["frame"]],
              "t": round(plan["indices"][r["frame"]] / src_fps, 2),
              "score": r["score"], "raw": g["raw"], "clean": g["clean"],
              "state": g["state"], "flags": g["flags"]} for r, g in zip(rows, guard["frames"])]

    say("渲染高亮视频 + 质量时间轴…")
    hl = [overlay_mask(sub[int(m["frame"])], guard["clean_masks"][int(m["frame"])],
                       m["clean"]["bbox"] or m["raw"]["bbox"]) for m in metas]
    # export at the tracking fps -> wall-clock duration matches the source, no interpolated frames
    write_video(hl, work / "highlighted.mp4", plan["effective_fps"])
    quality_timeline(metas, work / "quality_timeline.png", src_fps)

    track_meta = {
        "cache_key": key, "video": str(vpath.resolve()), "video_size": vpath.stat().st_size,
        "prompt": {"type": kind, "coords": [float(c) for c in coords]},
        "frames_total": len(frames), "src_fps": round(src_fps, 3),
        "track_fps": track_fps, "track_fps_label": plan["label"],
        "tracked_frames": plan["frames"], "tracked_indices": plan["indices"],
        "effective_fps": plan["effective_fps"], "elapsed_s": round(elapsed, 1),
        "sam": {"model": SAM_MODEL_ID, "checkpoint": str(SAM_CKPT)},
        "export": {"fps": round(plan["effective_fps"], 3), "frames": plan["frames"],
                   "interpolated": False,
                   "note": "每个输出帧对应一次真实 SAM 推理；按追踪帧率播放，时长与源视频一致"},
        "preview": {k: prev[k] for k in ("bbox", "area", "fill", "score", "warnings")},
        "guard_summary": guard["summary"], "tracking": metas,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tfile.write_text(json.dumps(track_meta, ensure_ascii=False, indent=1))
    say(TrackResult(work, track_meta).summary_line)
    return TrackResult(work, track_meta)


# ---------------------------------------------------------------- VLM

PROMPT = """这是一段足球短视频按时间顺序等间隔抽取的 {n} 帧图像，帧序号 0..{last}，对应时间 {times} 秒。
{direction_block}
第 1 张图上用框标出了要观察的目标球员；若其它帧也出现 TARGET 标注，那是同一个人。

请输出 **3–6 个事件**。
{segmentation}
- observed_action 必须写「变化了什么」，不要写「继续向前跑动」这类静态重复；同样姿态的连续帧可以合并，但合并不能以牺牲阶段划分为代价。
- uncertainty 只有在**确实看不清**时才填，并写明哪几帧、被什么挡住、看不出什么；画面清楚时留空字符串。
- uncertainty 必须**具体**：写清楚哪几帧、被什么挡住、看不出什么。不允许只写"看不清"。
- 只有画面直接支持时才写触球 / 传球 / 带球 / 战术意图；证据不足时写"无法判断"。
- ball_state: no_ball_visible 表示"画面里没看到球"，**不等于**该球员没有球；不得据此推断他无球或丢球。

输出格式（JSON 数组，不要解释文字、不要 markdown 代码块）：
{{"start_s": 数字, "end_s": 数字, "observed_action": "...", "evidence_frames": [帧序号...],
  "target_visibility": "clear|partial|occluded|off_frame",
  "ball_state": "at_feet|left_target|no_ball_visible|undeterminable",
  "interpretation": "没有依据就写空字符串", "uncertainty": "具体说明"}}

{direction_rules}
硬性规则：禁止虚构球员姓名、球衣号、球队名、速度数值、实际距离、触球次数、传球对象；时间只能用上面给出的帧时间，end_s 不超过最后一帧时间 + 0.5 秒。
evidence_frames 只能引用**落在本事件 start_s–end_s 区间内**的帧；区间外的帧不能作为该事件的证据。"""

DIRECTION_BLOCK = {
    "screen_left": "用户指定进攻方向=画面左（屏幕左≈进攻向前，屏幕右≈进攻向后）。",
    "screen_right": "用户指定进攻方向=画面右（屏幕右≈进攻向前，屏幕左≈进攻向后）。",
    "unknown": "用户未指定进攻方向：只写屏幕方向，禁用前插/回撤/压上等战术词。",
}

DIRECTION_RULES = """方向：区分①屏幕方向 ②身体朝向 ③球场移动方向（需方向先验）④战术方向。
禁止把像素位移当作实际跑动；方向未知时禁止战术词。"""

SEGMENTATION_RULES = """切分（优先保证信息量，不要压成一条）：
- 出现下列任一变化就**必须新开一条**：起停、屏幕方向改变（如由向右变向右上/向左）、被遮挡或出画、球出现/离开、与另一名球员交错。
- 8 帧里若有 ≥2 个可区分阶段，至少输出 2 条；只有整段确实同一状态时才允许 1 条，并写「无明显变化」并在 uncertainty 说明依据。
- 每条 event 只覆盖它自己那段时间，禁止用一条 0–12s 概括全片。"""

_VLM = None


def vlm():
    global _VLM
    if _VLM is None:
        from mlx_vlm import load

        _VLM = load(str(VLM_PATH))
    return _VLM


def build_crops(frames: list[np.ndarray], clean: np.ndarray, metas: list[dict], idx: list[int],
                outdir: Path, style: str = "t1") -> tuple[list[Path], list[Path]]:
    """Write T1 (frame + highlight, max width 896) and optionally T2 (T1 + local crop).

    `idx` contains positions inside the tracked frame list.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    t1, t2 = [], []
    for n, f in enumerate(idx):
        base = frames[f]
        bb = metas[f]["clean"]["bbox"] or metas[f]["raw"]["bbox"]
        hl = overlay_mask(base, None if clean is None else clean[f], bb)
        h, w = hl.shape[:2]
        scale = min(1.0, 896 / w)
        s1 = cv2.resize(hl, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        p1 = outdir / f"{n:02d}_f{f:03d}_t1.png"
        cv2.imwrite(str(p1), cv2.cvtColor(s1, cv2.COLOR_RGB2BGR))
        t1.append(p1)
        if style == "t2":
            if bb:
                cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                side = max(120.0, 3.0 * max(bb[2] - bb[0], bb[3] - bb[1]))
            else:
                cx, cy, side = w / 2, h / 2, 200.0
            side = min(side, w, h)
            x0 = int(min(max(0.0, cx - side / 2), max(0.0, w - side)))
            y0 = int(min(max(0.0, cy - side / 2), max(0.0, h - side)))
            x1, y1 = int(min(w, x0 + side)), int(min(h, y0 + side))
            crop = cv2.resize(hl[y0:y1, x0:x1], (340, 340), interpolation=cv2.INTER_LANCZOS4)
            panel = np.zeros((504, 1236, 3), np.uint8)
            sc = min(896 / w, 504 / h)
            fw, fh = max(1, int(w * sc)), max(1, int(h * sc))
            fit = cv2.resize(hl, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
            ox, oy = (896 - fw) // 2, (504 - fh) // 2
            panel[oy:oy + fh, ox:ox + fw] = fit
            panel[(504 - 340) // 2:(504 - 340) // 2 + 340, 896:1236] = crop
            p2 = outdir / f"{n:02d}_f{f:03d}_t2.png"
            cv2.imwrite(str(p2), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            t2.append(p2)
    return (t1, t2) if style == "t2" else (t1, [])


# ---------------------------------------------------------------- partial parse


def parse_vlm_output(text: str) -> dict[str, Any]:
    """Recover every complete JSON object from a possibly truncated array."""
    clean = text.strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```[a-zA-Z]*\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)
    # a single bare object (no array) is still a complete answer
    if clean.startswith("{"):
        try:
            obj = json.loads(clean)
            if isinstance(obj, dict) and "observed_action" in obj:
                return {"status": "complete", "events": [obj], "recovered": 1,
                        "invalid_objects": 0, "truncated_tail": False,
                        "note": "完整解析 1 条事件（模型返回单个对象而非数组）"}
        except Exception:
            pass
    start = clean.find("[")
    end = clean.rfind("]")
    if start >= 0 and end > start:
        blob = clean[start:end + 1]
        for cand in (blob, re.sub(r",\s*([}\]])", r"\1", blob)):
            try:
                data = json.loads(cand)
                if isinstance(data, list):
                    evs = [x for x in data if isinstance(x, dict) and "observed_action" in x]
                    if evs and len(evs) == len(data):
                        return {"status": "complete", "events": evs, "recovered": len(evs),
                                "invalid_objects": 0, "truncated_tail": False,
                                "note": f"完整解析 {len(evs)} 条事件"}
                    if not evs:
                        return {"status": "failed", "events": [], "recovered": 0,
                                "invalid_objects": len(data), "truncated_tail": False,
                                "note": "JSON 可解析但没有合法的动作事件（模型返回了空数组或非事件内容）"}
                    break
            except Exception:
                continue
    # partial recovery: scan top-level objects inside the array
    depth, in_str, esc = 0, False, False
    obj_start = None
    objects: list[str] = []
    for i, ch in enumerate(clean[start:] if start >= 0 else clean):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                objects.append(clean[start + obj_start:start + i + 1] if start >= 0 else clean[obj_start:i + 1])
                obj_start = None
    good, bad = [], 0
    for raw in objects:
        try:
            ev = json.loads(raw)
            if isinstance(ev, dict) and "observed_action" in ev:
                good.append(ev)
            else:
                bad += 1
        except Exception:
            bad += 1
    if good:
        return {"status": "partial", "events": good, "recovered": len(good), "invalid_objects": bad,
                "truncated_tail": True,
                "note": f"输出被截断：恢复 {len(good)} 条完整事件，丢弃 {bad + 1} 条不完整/非法事件（含末尾被切断的一条）"}
    return {"status": "failed", "events": [], "recovered": 0, "invalid_objects": bad, "truncated_tail": True,
            "note": "无法从输出中恢复任何合法事件（可能整体被截断或格式不符）"}


def run_vlm(images: list[Path], times: list[float], max_tokens: int = DEFAULT_MAX_TOKENS,
            attack_direction: str = "unknown") -> dict[str, Any]:
    from mlx_vlm import apply_chat_template, generate

    model, processor = vlm()
    prompt = PROMPT.format(n=len(images), last=len(images) - 1,
                           times=" / ".join(f"{t:.1f}" for t in times),
                           direction_block=DIRECTION_BLOCK.get(attack_direction, DIRECTION_BLOCK["unknown"]),
                           direction_rules=DIRECTION_RULES, segmentation=SEGMENTATION_RULES)
    formatted = apply_chat_template(processor, model.config, prompt, num_images=len(images))
    t0 = time.perf_counter()
    res = generate(model, processor, formatted, image=[str(p) for p in images],
                   max_tokens=max_tokens, temperature=0.0, verbose=False)
    dt = time.perf_counter() - t0
    parsed = parse_vlm_output(res.text)
    return {"attack_direction": attack_direction, "text": res.text, "latency_s": round(dt, 1),
            "prompt_tokens": res.prompt_tokens,
            "generation_tokens": res.generation_tokens, "peak_memory_gb": round(res.peak_memory, 2),
            "max_tokens": max_tokens, "hit_token_limit": res.generation_tokens >= max_tokens - 1,
            "prompt": prompt, **parsed}


# ---------------------------------------------------------------- EvidenceGuard

def _motion_ratio(metas: list[dict]) -> float:
    pts = [m["clean"]["centroid"] for m in metas if m.get("clean", {}).get("centroid")]
    widths = [m["clean"]["w"] for m in metas if m.get("clean", {}).get("w")]
    if len(pts) < 3 or not widths:
        return 0.0
    path = sum(float(np.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])) for i in range(1, len(pts)))
    return path / max(1.0, float(np.median(widths)))


POSSESSION_WORDS = ("带球", "控球", "持球", "触球", "传球", "射门", "停球", "分球", "回传", "盘带")
STATIC_WORDS = ("继续", "保持", "仍然", "依旧")


def evidence_guard(events: list[dict] | None, metas: list[dict], times: list[float]) -> dict[str, Any]:
    """Deterministic checks. Times are mapped through the actual sampled frame indices."""
    n = len(metas)
    gap = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    # tolerance only absorbs time-representation error; it must never bridge seconds
    tol = max(0.05, min(0.55 * gap, 0.40))
    suspect_frames = {m["frame"] for m in metas if m["state"] != "valid"}
    t_first, t_last = times[0], times[-1]
    checked = []
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        flags: list[str] = []
        try:
            s, e = float(ev.get("start_s")), float(ev.get("end_s"))
        except Exception:
            s = e = None
            flags.append("time_missing")
        ef_raw = ev.get("evidence_frames") or []
        # tolerate models that put TIMES (e.g. 8.6) into evidence_frames: map to nearest sampled index
        time_mode = bool(ef_raw) and all(isinstance(x, (int, float)) for x in ef_raw) and max(ef_raw) > n - 1
        if time_mode:
            ef = [int(np.argmin([abs(float(x) - t) for t in times])) for x in ef_raw]
        else:
            ef = [int(x) for x in ef_raw if isinstance(x, (int, float)) and 0 <= int(x) < n]
            if ef and len(ef) != len(ef_raw):
                flags.append("evidence_frame_out_of_range")
        ef = list(dict.fromkeys(ef))
        if not ef:
            flags.append("no_evidence_frames")
        # E3: every evidence timestamp is checked against the event interval
        direct, context = [], []
        if s is not None and e is not None and ef:
            for f in ef:
                t = metas[f]["t"]
                if s - tol <= t <= e + tol:
                    direct.append(t)
                else:
                    context.append(t)
            if not direct:
                flags.append("no_direct_evidence_in_interval")
            if context:
                flags.append("evidence_outside_interval")
                if max(abs(t - min(max(t, s), e)) for t in context) > 2.0:
                    flags.append("evidence_far_outside_interval")
            if not any(s - tol <= t <= e + tol for t in times):
                flags.append("no_sampled_frame_in_interval")
        if s is not None:
            if e is None or s > e:
                flags.append("time_reversed")
            if s < t_first - tol or e > t_last + tol:
                flags.append("time_out_of_range")
            if not any(abs(s - t) <= tol for t in times):
                flags.append("start_time_not_sampled")
        if any(metas[f]["state"] != "valid" for f in ef):
            flags.append("evidence_in_suspect_window")
        bs = ev.get("ball_state")
        if bs not in {"at_feet", "left_target", "no_ball_visible", "undeterminable"}:
            flags.append("ball_state_missing")
        action = str(ev.get("observed_action", ""))
        if any(w in action for w in POSSESSION_WORDS) and bs != "at_feet":
            flags.append("possession_claim_without_ball_state")
        if ev.get("target_visibility") not in {"clear", "partial", "occluded", "off_frame"}:
            flags.append("visibility_missing")
        unc = str(ev.get("uncertainty") or "").strip()
        if unc in {"看不清", "不确定", "无", "-"}:
            flags.append("uncertainty_generic")
        if "no_direct_evidence_in_interval" in flags:
            verdict = "reject"          # 区间内没有任何直接证据 -> 事件本身无支撑
        else:
            verdict = "ok" if not flags else ("uncertain" if len(flags) <= 2 else "reject")
        notes = []
        if "evidence_in_suspect_window" in flags:
            notes.append("证据帧落在追踪可疑区间，不能据此认定身份")
        if "possession_claim_without_ball_state" in flags:
            notes.append("动作描述含控球类断言，但 ball_state 不支持")
        if "start_time_not_sampled" in flags:
            notes.append("起止时间与采样帧对不齐")
        if "evidence_outside_interval" in flags:
            notes.append(f"证据时刻 {context} 落在本事件区间 {s}–{e}s 之外，只能算上下文证据")
        if "no_direct_evidence_in_interval" in flags:
            notes.append("区间内没有任何证据帧，事件本身缺乏直接支持")
        if "uncertainty_generic" in flags:
            notes.append("不确定性描述过于笼统（未说明看不清什么）")
        checked.append({**ev, "evidence_frame_ids": [metas[f]["src_frame"] for f in ef],
                        "evidence_times": [metas[f]["t"] for f in ef],
                        "direct_evidence_times": direct, "context_evidence_times": context,
                        "guard_flags": flags, "guard_verdict": verdict,
                        "guard_note": "；".join(notes) or (unc or "")})
    # under-segmentation: one event covering a moving clip is low-information, flag it
    if len(checked) == 1 and (t_last - t_first) > 3:
        ev = checked[0]
        dur = float(ev.get("end_s", 0)) - float(ev.get("start_s", 0))
        if dur > 0.6 * (t_last - t_first) and _motion_ratio(metas) > 3:
            ev["guard_flags"].append("under_segmented")
            if ev["guard_verdict"] == "ok":
                ev["guard_verdict"] = "uncertain"
            ev["guard_note"] = ((ev.get("guard_note") or "") + "；" if ev.get("guard_note") else "") + \
                "整段只给一条事件，但目标在画面里移动明显，事件切分过粗"
    summary = {"events": len(checked), "ok": sum(1 for c in checked if c["guard_verdict"] == "ok"),
               "uncertain": sum(1 for c in checked if c["guard_verdict"] == "uncertain"),
               "reject": sum(1 for c in checked if c["guard_verdict"] == "reject")}
    return {"events": checked, "summary": summary, "tolerance_s": round(tol, 3), "sampled_gap_s": round(gap, 3)}


# ---------------------------------------------------------------- stage 2


@dataclass
class UnderstandResult:
    workdir: Path
    result: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return self.result.get("status", "failed")

    @property
    def events(self) -> list[dict]:
        return self.result.get("events", [])

    @property
    def status_line(self) -> str:
        meta = self.result.get("meta", {})
        g = meta.get("evidence_guard", {})
        v = meta.get("vlm", {})
        st = {"complete": "✅ 完整", "partial": "⚠️ 部分（输出被截断）", "failed": "⛔ 失败"}[self.status]
        return (f"{st} · {len(self.events)} 事件（{g.get('ok', 0)} ok / {g.get('uncertain', 0)} unc / "
                f"{g.get('reject', 0)} rej）· VLM {v.get('latency_s', 0)}s / {v.get('n_images', 0)} 帧 / "
                f"{v.get('generation_tokens', 0)} tok")


def understand(workdir: str | Path, *, n_frames: int = 8, style: str = "t1",
               max_tokens: int = DEFAULT_MAX_TOKENS, attack_direction: str = "unknown",
               progress=None) -> UnderstandResult:
    """Stage 2: sample frames from the cached track and run the VLM. Never touches SAM."""
    work = Path(workdir)
    say = progress or (lambda *a, **k: None)
    track_meta = json.loads((work / "track.json").read_text())
    frames, src_fps = decode_video(track_meta["video"])
    mp = work / "masks_clean.npz"
    masks = np.load(mp)["masks"] if mp.exists() else None
    metas = track_meta["tracking"]
    n_tracked = len(metas)

    n = max(2, min(int(n_frames), n_tracked))
    idx = sorted({int(round(i * (n_tracked - 1) / (n - 1))) for i in range(n)})
    times = [metas[i]["t"] for i in idx]
    say(f"从 {n_tracked} 个追踪帧中采样 {len(idx)} 帧：{times}")
    t1, t2 = build_crops(frames, masks, metas, idx, work / "evidence", style)
    imgs = t2 if style == "t2" else t1

    say(f"VLM 分析（max_tokens={max_tokens}）…")
    v = run_vlm(imgs, times, max_tokens=max_tokens, attack_direction=attack_direction)

    say(f"EvidenceGuard 校验（状态={v['status']}）…")
    eg = evidence_guard(v["events"], [metas[i] for i in idx], times)

    result = {"status": v["status"], "status_note": v["note"],
              "recovered": v["recovered"], "invalid_objects": v["invalid_objects"],
              "truncated_tail": v["truncated_tail"],
              "meta": {**{k: track_meta[k] for k in ("video", "prompt", "frames_total", "src_fps",
                                                     "track_fps", "track_fps_label", "tracked_frames",
                                                     "effective_fps", "elapsed_s", "sam", "export",
                                                     "guard_summary", "created_at", "cache_key")},
                       "tracking": metas,
                       "vlm": {"model": VLM_MODEL_ID, "attack_direction": attack_direction,
                               "n_images": len(imgs), "input_style": style,
                               "sample_index": idx, "sample_frames": [metas[i]["src_frame"] for i in idx],
                               "sample_times": times, "prompt_tokens": v["prompt_tokens"],
                               "generation_tokens": v["generation_tokens"], "max_tokens": v["max_tokens"],
                               "hit_token_limit": v["hit_token_limit"], "latency_s": v["latency_s"],
                               "peak_memory_gb": v["peak_memory_gb"], "raw_text": v["text"],
                               "parse_status": v["status"]},
                       "evidence_guard": {**eg["summary"], "tolerance_s": eg["tolerance_s"],
                                          "sampled_gap_s": eg["sampled_gap_s"]},
                       "understood_at": time.strftime("%Y-%m-%d %H:%M:%S")},
              "events": eg["events"]}
    (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    res = UnderstandResult(work, result)
    say(res.status_line)
    return res


def analyze(video: str | Path, kind: str, coords, workdir: str | Path, *, n_frames: int = 8,
            style: str = "t1", track_fps: str | float = 10, max_tokens: int = DEFAULT_MAX_TOKENS,
            progress=None) -> UnderstandResult:
    """Convenience: stage 1 + stage 2 in one call (UI offers the two stages separately)."""
    tr = track(video, kind, coords, workdir, track_fps=track_fps, progress=progress)
    return understand(tr.workdir, n_frames=n_frames, style=style, max_tokens=max_tokens, progress=progress)


WINDOW_TASK = """这是一个专项复查任务：只看 {t0}–{t1}s 之间的 {n} 帧（时间 {times} 秒，按时间顺序）。
目标球员在每帧用绿色框标出。请只依据这些帧回答四个问题，并给证据帧：

1) 足球是否可见？若可见，写它在画面里的相对位置（目标的左侧 / 右侧 / 脚下 / 其他），以及哪几帧看得到。
2) 足球与目标球员的相对位置是否发生变化？写清从哪帧到哪帧、怎么变。
3) 是否存在接球、控球或球离开目标的证据？分别写支持与反对的帧。
4) 是否能够确认触球或主动传球？不能确认就明确写原因（距离太远 / 帧太少 / 被挡住 / 球太小看不清）。

{direction_block}

只输出 JSON 数组，每个元素：
{{"start_s": 数字, "end_s": 数字, "observed_action": "上面四个问题的结论，用一句话概括",
  "evidence_frames": [帧序号，必须落在本事件区间内],
  "target_visibility": "clear|partial|occluded|off_frame",
  "ball_state": "at_feet|left_target|no_ball_visible|undeterminable",
  "claims": {{"ball_visible": true, "approach": "yes|no|unclear", "touch": "yes|no|unclear",
              "pass": "yes|no|unclear", "separation": "yes|no|unclear"}},
  "interpretation": "没有依据就写空字符串",
  "uncertainty": "具体说明哪几帧、看不清什么"}}
禁止虚构球员姓名、速度、距离与传球对象；禁止把"画面里看不到球"写成"球员没有球"。"""


def run_vlm_custom(prompt: str, images: list[Path], max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    from mlx_vlm import apply_chat_template, generate

    model, processor = vlm()
    formatted = apply_chat_template(processor, model.config, prompt, num_images=len(images))
    t0 = time.perf_counter()
    res = generate(model, processor, formatted, image=[str(p) for p in images],
                   max_tokens=max_tokens, temperature=0.0, verbose=False)
    dt = time.perf_counter() - t0
    parsed = parse_vlm_output(res.text)
    return {"text": res.text, "latency_s": round(dt, 1), "prompt_tokens": res.prompt_tokens,
            "generation_tokens": res.generation_tokens, "peak_memory_gb": round(res.peak_memory, 2),
            "max_tokens": max_tokens, "hit_token_limit": res.generation_tokens >= max_tokens - 1,
            "prompt": prompt, **parsed}


def inspect_window(track_meta: dict, t0: float, t1: float, *, step: float = 0.4, style: str = "t1",
                   attack_direction: str = "unknown", max_tokens: int = DEFAULT_MAX_TOKENS,
                   outdir: Path | None = None) -> dict[str, Any]:
    """E2: focused review of one window. Reuses the cached track (no SAM)."""
    frames, src_fps = decode_video(track_meta["video"])
    metas = track_meta["tracking"]
    times = [round(t0 + i * step, 2) for i in range(int((t1 - t0) / step) + 1) if t0 + i * step <= t1 + 1e-6]
    if t1 - times[-1] > 0.05:
        times.append(round(t1, 2))
    idx = []
    for t in times:
        pos = min(len(metas) - 1, max(0, int(round(t * src_fps)) - metas[0]["src_frame"]))
        idx.append(pos)
    outdir = outdir or (ROOT / "runs" / "p2.2" / f"window_{t0:g}_{t1:g}_{style}")
    outdir.mkdir(parents=True, exist_ok=True)
    t1s, t2s = build_crops(frames, None, metas, idx, outdir, style)
    imgs = t2s if style == "t2" else t1s
    prompt = WINDOW_TASK.format(t0=t0, t1=t1, n=len(imgs), times=" / ".join(f"{t:.1f}" for t in times),
                                direction_block=DIRECTION_BLOCK.get(attack_direction, DIRECTION_BLOCK["unknown"]),
                                segmentation=SEGMENTATION_RULES)
    v = run_vlm_custom(prompt, imgs, max_tokens=max_tokens)
    eg = evidence_guard(v["events"], [metas[i] for i in idx], times)
    res = {"window": [t0, t1], "step": step, "style": style, "times": times,
           "frame_ids": [metas[i]["src_frame"] for i in idx], "images": [str(p) for p in imgs],
           "vlm": {k: v[k] for k in ("text", "latency_s", "prompt_tokens", "generation_tokens", "parse_error" if False else "status")},
           "status": v["status"], "status_note": v["note"], "events": eg["events"],
           "guard": eg["summary"]}
    (outdir / "window.json").write_text(json.dumps({**res, "raw_text": v["text"]}, ensure_ascii=False, indent=1))
    return res


def events_to_cards(events: list[dict]) -> list[dict]:
    cards = []
    for ev in events:
        cards.append({"time": f"{ev.get('start_s')}–{ev.get('end_s')} s",
                      "action": ev.get("observed_action") or "—",
                      "frames": ev.get("evidence_times") or [],
                      "visibility": ev.get("target_visibility", "?"),
                      "ball_state": ev.get("ball_state", "?"),
                      "verdict": ev.get("guard_verdict", "?"),
                      "note": ev.get("guard_note", ""),
                      "interpretation": ev.get("interpretation", "")})
    return cards
