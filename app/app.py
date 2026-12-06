"""NL-001 PlayerScope — Gradio UI (v2: two-stage, cache, partial recovery).

Run:  .venv/bin/python app/app.py        (default http://127.0.0.1:7861)

Stage 1 「追踪」 = SAM 3.1 + TrackGuard  → 高亮视频 / 质量时间轴 / 逐帧数据（可缓存复用）
Stage 2 「理解」 = 本地 Qwen3-VL 动作观察 → 事件卡 + EvidenceGuard（失败可单独重试，绝不重跑 SAM）
"""
from __future__ import annotations

import json
import re
import sys
import time
import traceback
from pathlib import Path

import av
import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as pl  # noqa: E402

ROOT = pl.ROOT
RUNS = ROOT / "runs" / "app"
RUNS.mkdir(parents=True, exist_ok=True)

state = {"video": None, "probe": None, "clicks": [], "work": None, "track": None}

STATUS_CN = {"complete": "✅ 完整", "partial": "⚠️ 部分（输出被截断，已恢复完整事件）",
             "failed": "⛔ 失败（未得到可解析事件）"}


def probe_video(path: str | Path) -> dict:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 10.0
        n = int(s.frames) if s.frames else 0
        dur = float(s.duration * s.time_base) if s.duration else (n / fps if n else 0)
    return {"fps": round(fps, 3), "frames": n, "duration_s": round(dur, 2),
            "width": s.codec_context.width, "height": s.codec_context.height}


def _est(frames: int, fps: float, track_fps: str, vlm_frames: int) -> tuple[int, float]:
    plan = pl.plan_tracking(frames, fps, track_fps)
    return plan["frames"], plan["est_seconds"] + 25 + vlm_frames * 3


def _info(probe: dict | None, track_fps: str, vlm_frames: int) -> str:
    if not probe:
        return "等待上传视频…"
    n, est = _est(probe["frames"], probe["fps"], track_fps, vlm_frames)
    return (f"**原始** {probe['frames']} 帧 / {probe['fps']:.2f} fps / {probe['duration_s']:.1f}s / "
            f"{probe['width']}×{probe['height']} ｜ **实际推理** {n} 帧 ｜ **预计** ≈ {est/60:.1f} 分钟")


def _load_video(path: str | None):
    if not path:
        return None, "请先上传视频", "", 0, 0, 0, 0, ""
    frames0, _ = pl.decode_video(path, max_frames=1)
    probe = probe_video(path)
    state.update(video=path, probe=probe, clicks=[], work=None, track=None)
    warn = "  ⚠ 时长超过 15 秒，建议裁短" if probe["duration_s"] > 16 else ""
    return (frames0[0], f"已载入：{probe['frames']} 帧 / {probe['fps']:.2f} fps / {probe['duration_s']:.1f}s"
                        f" / {probe['width']}×{probe['height']}{warn}",
            _info(probe, "10", 8), 0, 0, 0, 0, "")


def _click(frame, mode, x0, y0, x1, y1, ev: gr.SelectData):
    if frame is None:
        return None, "", x0, y0, x1, y1, ""
    import cv2

    cx, cy = int(ev.index[0]), int(ev.index[1])
    state["clicks"].append((cx, cy))
    vis = frame.copy()
    clicks = state["clicks"]
    if not mode.startswith("框"):
        x0, y0, x1, y1 = cx, cy, 0, 0
        cv2.drawMarker(vis, (cx, cy), (0, 220, 255), cv2.MARKER_CROSS, 18, 2)
    elif len(clicks) % 2 == 1 or x1 <= x0 or y1 <= y0:
        x0, y0, x1, y1 = cx, cy, 0, 0
        cv2.drawMarker(vis, (cx, cy), (0, 220, 255), cv2.MARKER_CROSS, 18, 2)
    else:
        x1, y1 = cx, cy
        cv2.rectangle(vis, (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), (0, 255, 90), 2)
    return vis, f"点击记录：{clicks[-4:]}", x0, y0, x1, y1, ""


def _clear(frame):
    state["clicks"] = []
    return (frame, "已清除选点", 0, 0, 0, 0, "") if frame is not None else (None, "", 0, 0, 0, 0, "")


def _coords(mode, x0, y0, x1, y1, clicks):
    if mode.startswith("框") and x1 > x0 + 3 and y1 > y0 + 3:
        return "box", [float(x0), float(y0), float(x1), float(y1)]
    if mode.startswith("框") and clicks:
        raise gr.Error("框选需要两次点击（或填 x0/y0/x1/y1）；单点请切到「点」模式")
    if x0 or y0:
        return "point", [float(x0), float(y0)]
    raise gr.Error("还没有选点：请在首帧上点击目标球员")


def do_preview(mode, x0, y0, x1, y1):
    if state["video"] is None:
        raise gr.Error("请先上传视频")
    kind, coords = _coords(mode, x0, y0, x1, y1, state["clicks"])
    frames, _ = pl.decode_video(state["video"], max_frames=1)
    prev = pl.preview_mask(frames, kind, coords)
    msg = (f"prompt={kind} {coords} ｜ bbox={prev['bbox']} ｜ area={prev['area']}px ｜ fill={prev['fill']} ｜ "
           f"score={prev['score']:.3f}")
    if prev["warnings"]:
        msg += "\n⚠ " + "；".join(prev["warnings"])
    return prev["overlay"], msg


def _progress(bar):
    def say(text: str, **kw):
        m = re.search(r"第 (\d+)/(\d+) 帧", text)
        if m and bar is not None:
            bar(int(m.group(1)) / max(1, int(m.group(2))), desc=text)
        return text
    return say


def do_track(mode, x0, y0, x1, y1, track_fps_choice, vlm_frames, log, progress=gr.Progress()):
    if state["video"] is None:
        raise gr.Error("请先上传视频")
    kind, coords = _coords(mode, x0, y0, x1, y1, state["clicks"])
    track_fps = {"5 fps（快速）": 5, "10 fps（默认）": 10, "原始帧率（精细）": "native"}[track_fps_choice]
    key = pl.cache_key(Path(state["video"]), kind, coords, track_fps)
    work = RUNS / f"track_{key}"          # deterministic → re-running reuses the cached SAM pass
    logs = []
    bar = progress
    say = _progress(bar)

    def cb(text: str):
        logs.append(text)
        say(text)

    try:
        tr = pl.track(state["video"], kind, coords, work, track_fps=track_fps, progress=cb)
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"追踪失败：{e}")
    state.update(work=str(work), track=tr.track)
    meta = tr.track
    g = meta["guard_summary"]
    info = (f"{tr.summary_line}\n"
            f"推理帧率 {meta['track_fps_label']}（原始 {meta['src_fps']} fps / {meta['frames_total']} 帧 → "
            f"{meta['tracked_frames']} 帧）｜ 导出 {meta['export']['fps']} fps、无插值 ｜ 工作目录 `{work}`")
    qtxt = (f"# 追踪质量\n"
            f"- 有效 **{g['valid']}** ｜ 可疑 {g['suspect']} ｜ 丢失 {g['lost']}（共 {g['frames']} 帧）\n"
            f"- 宽中位数 原始 {g['raw_median_width']:.0f}px → 清洗后 {g['clean_median_width']:.0f}px\n"
            f"- 最低填充率 原始 {g['raw_min_fill']:.2f} → 清洗后 {g['clean_min_fill']:.2f}")
    return (str(work / "highlighted.mp4"), str(work / "quality_timeline.png"), info, qtxt,
            str(work / "track.json"), "\n".join(logs))


def do_understand(vlm_frames, style, max_tokens, attack_direction, log, progress=gr.Progress()):
    if not state["work"]:
        raise gr.Error("请先执行「追踪」")
    logs = []
    says = []

    def cb(text: str):
        logs.append(text)
        says.append(text)
        progress(0.5, desc=text)

    try:
        res = pl.understand(state["work"], n_frames=int(vlm_frames), style=style,
                            max_tokens=int(max_tokens), attack_direction=attack_direction, progress=cb)
    except Exception as e:
        traceback.print_exc()
        raise gr.Error(f"理解阶段失败：{e}")

    cards = pl.events_to_cards(res.events)
    rows = ""
    for c in cards:
        badge = {"ok": "✅", "uncertain": "⚠️", "reject": "⛔"}.get(c["verdict"], "·")
        rows += (f"<tr><td>{c['time']}</td><td>{badge} {c['action']}</td>"
                 f"<td>{', '.join(f'{t}s' for t in c['frames']) or '—'}</td>"
                 f"<td>{c['visibility']} / {c['ball_state']}</td><td>{c['note'] or '—'}</td></tr>")
    html = ("<table style='width:100%;font-size:13px;border-collapse:collapse'>"
            "<tr><th align=left>时间</th><th align=left>观察到的动作</th><th align=left>证据时刻</th>"
            "<th align=left>可见性/球况</th><th align=left>校验备注</th></tr>" + rows + "</table>")
    if not cards:
        html = "<p>没有可展示的事件——请查看下方「原始输出」与状态说明。</p>"
    status = STATUS_CN.get(res.status, res.status) + f" ｜ {res.result['status_note']}"
    v = res.result.get("meta", {}).get("vlm", {})
    raw = v.get("raw_text", "")
    logs += [res.status_line, f"原始输出 {len(raw)} 字符（已保留，见下方查看器）"]
    return (html, status, res.status_line, raw, str(res.workdir / "result.json"),
            str(res.workdir / "highlighted.mp4"), "\n".join(logs))


with gr.Blocks(title="NL-001 PlayerScope") as demo:
    gr.Markdown("## NL-001 · PlayerScope — 本地球员观察\n"
                "**① 追踪**（SAM 3.1 + TrackGuard，可缓存）→ **② 理解**（本地 Qwen3-VL + EvidenceGuard）。"
                "全程本地推理，无付费 API。理解阶段失败可单独重试，不会重跑追踪。")

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="① 上传视频（建议 4–15 s）", sources=["upload"], height=240)
            probe_txt = gr.Markdown("等待上传视频…")
            mode = gr.Radio(["框（两次点击成框）", "点（单点）"], value="框（两次点击成框）", label="② 选点方式")
            frame_img = gr.Image(label="③ 首帧：点击目标球员", type="numpy", interactive=True, height=320)
            with gr.Row():
                n_x0 = gr.Number(value=0, label="x0 / x", precision=0)
                n_y0 = gr.Number(value=0, label="y0 / y", precision=0)
                n_x1 = gr.Number(value=0, label="x1（框）", precision=0)
                n_y1 = gr.Number(value=0, label="y1（框）", precision=0)
            with gr.Row():
                btn_prev = gr.Button("④ 预览首帧掩码")
                btn_clear = gr.Button("清除重选")
            preview_img = gr.Image(label="首帧掩码预览", type="numpy", height=280)
            preview_txt = gr.Textbox(label="预览校验", lines=2)

            gr.Markdown("---\n**追踪设置**（决定 SAM 跑多少帧）")
            track_fps_choice = gr.Radio(["5 fps（快速）", "10 fps（默认）", "原始帧率（精细）"],
                                        value="10 fps（默认）", label="追踪帧率")
            btn_track = gr.Button("⑤ 开始追踪（SAM + TrackGuard）", variant="primary")

            gr.Markdown("---\n**理解设置**（只影响 VLM，不影响上面的追踪）")
            vlm_frames = gr.Slider(4, 16, value=8, step=1, label="VLM 采样图数")
            style = gr.Radio(["t1", "t2"], value="t1", label="视觉输入（t1=高亮全帧；t2=+局部裁剪）")
            max_tokens = gr.Number(value=2048, label="max_tokens", precision=0)
            attack_dir = gr.Radio(["unknown", "screen_left", "screen_right"], value="unknown",
                                  label="进攻方向（用户确认；unknown=不猜，禁止战术方向词）")
            with gr.Row():
                btn_understand = gr.Button("⑥ 开始理解（VLM）", variant="primary")
                btn_retry = gr.Button("仅重跑理解")
            log_box = gr.Textbox(label="运行日志", lines=10, max_lines=18)

        with gr.Column(scale=2):
            out_video = gr.Video(label="目标高亮视频（按追踪帧率播放，无插值）", height=300)
            with gr.Row():
                out_time = gr.Image(label="追踪质量时间轴", height=220)
                out_quality = gr.Markdown(label="追踪质量")
            track_info = gr.Markdown()
            status = gr.Textbox(label="阶段状态", lines=2)
            out_cards = gr.HTML(label="动作观察卡")
            with gr.Accordion("原始输出（模型逐字返回，未清洗）", open=False):
                raw_out = gr.Code(label="raw_text", language="json", lines=18, wrap_lines=True)
            with gr.Row():
                out_json = gr.File(label="导出 result.json")
                out_mp4 = gr.File(label="导出 MP4")
                out_track = gr.File(label="track.json（追踪阶段数据）")

    video_in.change(_load_video, inputs=video_in,
                    outputs=[frame_img, preview_txt, track_info, n_x0, n_y0, n_x1, n_y1, log_box])
    _MAP = {"5 fps（快速）": "5", "10 fps（默认）": "10", "原始帧率（精细）": "native"}
    track_fps_choice.change(lambda f, n: _info(state["probe"], _MAP[f], int(n)),
                            inputs=[track_fps_choice, vlm_frames], outputs=probe_txt)
    vlm_frames.change(lambda f, n: _info(state["probe"], _MAP[f], int(n)),
                      inputs=[track_fps_choice, vlm_frames], outputs=probe_txt)
    frame_img.select(_click, inputs=[frame_img, mode, n_x0, n_y0, n_x1, n_y1],
                     outputs=[frame_img, preview_txt, n_x0, n_y0, n_x1, n_y1, log_box])
    btn_clear.click(_clear, inputs=frame_img,
                    outputs=[frame_img, preview_txt, n_x0, n_y0, n_x1, n_y1, log_box])
    btn_prev.click(do_preview, inputs=[mode, n_x0, n_y0, n_x1, n_y1], outputs=[preview_img, preview_txt])
    btn_track.click(do_track, inputs=[mode, n_x0, n_y0, n_x1, n_y1, track_fps_choice, vlm_frames, log_box],
                    outputs=[out_video, out_time, track_info, out_quality, out_track, log_box])
    for btn in (btn_understand, btn_retry):
        btn.click(do_understand, inputs=[vlm_frames, style, max_tokens, attack_dir, log_box],
                  outputs=[out_cards, status, track_info, raw_out, out_json, out_mp4, log_box])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7861, show_error=True)
