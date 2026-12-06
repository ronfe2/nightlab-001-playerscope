# NL-001 · PlayerScope

**Local player tracking and experimental object-centric video understanding with SAM 3.1 and Qwen3-VL on Apple Silicon.**

NightLab NL-001 — a three-hour evening experiment, released as-is. Point at one player in the first frame of a short clip; the tool propagates a per-frame mask, quality-checks it, and asks a local vision-language model what happens to that object over time. Everything runs on-device; no paid APIs.

> **Positioning:** a runnable local tracking + video-understanding *experiment*. It is **not** a scouting tool, tactics analyser, or auto-commentary product, and it is **not** a maintained project.

![demo](docs/demo.png)

*Real run on the public-domain clip in `samples/A_single` (mask highlight + bbox).*

## Two-stage architecture

```
video ──► stage 1: track()                     ──► stage 2: understand()
          frame-0 point/box prompt                  sample N frames (4–16)
          SAM 3.1 (MLX, BF16) propagation           Qwen3-VL-8B-4bit (MLX)
          TrackGuard (connected components)         EvidenceGuard (deterministic)
          → masks, highlighted.mp4, timeline,       → timestamped event cards,
            track.json (content-addressed cache)      result.json, raw model output
```

- **TrackGuard** splits each raw mask into connected components and keeps the one that continues the previous reliable object; every frame is labelled `valid / suspect / lost`. Raw and cleaned masks are both kept — nothing is interpolated.
- **EvidenceGuard** is rule-based, not model self-assessment: every cited evidence frame must fall inside its event interval, the cited frames must exist, interval/quality conflicts downgrade the event to `uncertain`/`reject`, and possession claims need a supporting `ball_state`.
- Stage 2 can be re-run alone from cache; a VLM failure never re-runs SAM.

## Measured on

Apple **M3 Max**, 40-core GPU, 64 GB unified memory, macOS. Python 3.13, MLX 0.32.5. No PyTorch, no CoreML.

| run | frames | SAM throughput | notes |
|---|---|---|---|
| 5 s / 50 frames 720p | 50 | **0.70 FPS** (72 s) | 45 valid / 5 suspect / 0 lost |
| 6 s / 62 frames 640×480 | 62 | 0.73 FPS | public-domain demo clip |
| 12 s / 122 frames 720p | 122 | 0.62 FPS (161–169 s) | 118 valid / 4 suspect / 0 lost |
| 12 s / 300 frames 25 fps | 300 | 0.63 FPS (474 s) | slow — prefer 5 fps or trim |

VLM stage: 8 images → 9–20 s, 4.3–5.1k prompt tokens, 7.4–7.6 GB peak. Cached re-run of the understanding stage: **~11 s**; cached re-run of tracking: **0.1 s**.

## Install

Requirements: macOS on Apple Silicon, Python ≥3.13, ~8 GB free disk (models are not in this repo).

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python "mlx-cv @ git+https://github.com/appautomaton/mlx-cv@f9efadb"

# SAM 3.1 (MLX BF16, 1.75 GB) — this package specifically, not the mlx-community one
huggingface-cli download appautomaton/sam3.1-multiplex-bf16-mlx \
  --revision c087cfe51bfaa98f4d272d416317ecdf5221b8b9 --local-dir models/appautomaton-sam3.1-multiplex

# Qwen3-VL 8B Instruct 4bit (5.76 GB)
huggingface-cli download mlx-community/Qwen3-VL-8B-Instruct-4bit \
  --revision defcdea7cc7a4b0858fea563cbbce171d328e457 --local-dir models/qwen3vl-8b-4bit
```

Behind the GFW: prefix with `HF_ENDPOINT=https://hf-mirror.com`; if the mirror stalls, `scripts/par_get.py <url> <dir>` does a 16-way ranged download (0.5 → 6 MB/s observed).

## Run

```bash
.venv/bin/python app/app.py          # http://127.0.0.1:7861
```

1. Upload a 4–15 s clip.
2. Click the target player on the first frame (box = two clicks, point = one).
3. **Preview the first-frame mask** — the UI rejects masks that cover <25 % of the box or don't overlap the prompt; re-select if warned.
4. **Track** (choose 5 fps / 10 fps / native) → highlighted video, quality timeline and per-frame data appear immediately and are cached.
5. **Understand** (choose how many frames the VLM sees, input style `t1`/`t2`, `max_tokens`, attack direction) → event cards, status badge (`complete`/`partial`/`failed`), raw model output, JSON + MP4 export.
6. Retry the understanding stage at will — SAM is never re-run.

CLI equivalents: `pipeline.track(...)`, `pipeline.understand(...)`, `pipeline.inspect_window(track, t0, t1, step=0.4, style="t1"|"t2")`, and `scripts/run_nl001.py` / `trackguard.py` / `inspect` helpers.

## What works, what doesn't

**Verified engineering** — single-object prompt → per-frame masks with temporal memory (0.54–0.73 FPS), TrackGuard three-state quality labels, content-addressed two-stage cache, truthful export (no interpolated frames; playback duration equals the source), truncated-output recovery (7/7 complete events kept, tail dropped), per-evidence interval checking.

**Preliminary observation gains** — highlighting the tracked object makes the VLM notice the ball at the player's feet where the un-highlighted input never mentioned it; a local crop helped in **one** window (8.6–12.1 s: `at_feet` vs "ball left, unchanged"), n = 1.

**Unresolved** — ball perception is unstable (same clip: `no_ball_visible` at 8 frames vs `at_feet` at 0.4 s sampling); ball–player separation moments were never captured by any condition; event segmentation is inconsistent (1/3/5 events on the same clip); the model frequently cites out-of-interval evidence (caught by the guard, but the text is still wrong); touch / pass / tactical intent are **not** reliably judgeable.

Failure cases and numbers: **[FINDINGS.md](FINDINGS.md)**.

## Known limitations

- 0.5–0.7 FPS — offline only; two concurrent sessions collapse to 0.16–0.27 FPS.
- Tiny distant players (<25 px wide) give thin masks; box selection accuracy dominates everything downstream.
- Single object; no multi-object, no reverse propagation, no cross-shot re-identification.
- VLM is 8B/4bit; it does not volunteer uncertainty, and long output can hit `max_tokens` (partial recovery exists, quality still drops).
- **Pass rate of deterministic checks is not an accuracy metric.** No action-level ground truth was collected; nothing here is validated as player identity accuracy or action-understanding accuracy.

## Licence

Code: MIT (see `LICENSE`) — applies only to code written here.
Bundled footage: public domain (A clip) and CC BY-SA 4.0 (D clip, attribution required).
Third-party models and libraries keep their own licences: see `THIRD_PARTY_NOTICES.md`.

## Status

Experimental, archived after a single evening session (v0.1.0). No maintenance, no support, no roadmap. If you want to continue, fork it.
