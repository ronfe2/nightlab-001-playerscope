# NL-001 · PlayerScope

点击视频首帧里的某名球员 → **SAM 3.1（MLX，本地）** 逐帧传播掩码 → **TrackGuard** 连通域质检 → **Qwen3-VL-8B（MLX，本地）** 生成带时间戳/证据帧/不确定性的动作观察卡 → 导出高亮 MP4 与 JSON。

全程本地推理，**不调用任何付费 API**。夜间三小时实验（NightLab NL-001）的产物，定位「能跑、能验收、能被证伪」，不是生产系统。

`outputs/A_single/highlighted.mp4`（演示片段为公有领域素材）

## v2.1 关键变化（发布门禁修复）

| 问题（外审） | 修复 |
|---|---|
| `max_tokens=700` 恰好截断，JSON 解析失败 → 全部事件丢弃 | 默认 **2048**；**部分恢复**：逐对象扫描，保留完整事件，状态区分 `complete / partial / failed` |
| 10 条事件 `observed_action` 完全相同 | Prompt 改为「只在变化时开新事件、3–6 条、必须写变化了什么」 |
| 追踪与理解耦合，VLM 失败要重跑 300 帧 SAM | **两阶段 + 内容缓存**：`track.json` 命中后重跑理解 ≈ 0.1 s |
| 固定 25 fps 追踪、无耗时预期 | 追踪帧率可选 **5 / 10 / 原始**，上传即显示「原始帧数 → 实际推理帧数 → 预计耗时」 |
| 导出视频可能被误读为逐帧真实追踪 | 按**追踪帧率**导出，`export.interpolated=false`，时长与源视频一致；元数据写明"每帧对应一次真实推理" |
| 证据时间因浮点舍入被判越界 | 时间戳改为**帧映射**（帧号 → 源时间），容差 = 0.55 × 采样间隔 |
| 看不到模型原始输出 | UI 新增「原始输出」查看器（逐字保留，不清洗） |

## v2.2 语义校准

- `attack_direction ∈ {screen_left, screen_right, unknown}`（UI 可选，默认 unknown、不猜）；未指定时禁止战术方向词，只描述屏幕方向。
- `pipeline.inspect_window(track, t0, t1, step=0.4, style="t1"|"t2")`：对指定时段做专项复查（4 问 + `claims` 结构），复用缓存追踪、不跑 SAM。
- EvidenceGuard 逐条校验证据时刻是否落在事件区间内，区分**直接证据 / 上下文证据**，越界即 `reject`；容差 `min(0.55×间隔, 0.4 s)`。
- 校验通过 ≠ 视觉事实为真：它只保证格式、时间与追踪质量规则通过。

## 能力边界（封存口径）

| 类别 | 内容 |
|---|---|
| ✅ 已验证 | 单目标提示→逐帧掩码（0.54–0.73 FPS）、TrackGuard 三态质检、两阶段缓存（重跑理解 0.1 s）、追踪帧率 5/10/native、无插值导出、截断恢复（7/7）、EvidenceGuard 逐证据校验 |
| 🟡 初步增益 | 掩码高亮让模型注意到球与脚的关系（T1 vs T0）；专项提问能把球纳入观察（F1/F2 vs F0）；局部裁剪在 1 个窗口把"球在脚边"判对（E2-B vs E2-A） |
| ⛔ 未解决 | 球况识别不稳定（同素材 8 帧 `no_ball_visible`／0.4 s 窗口 `at_feet`）、球人分离时刻从未捕获、事件切分不稳定、常引用区间外证据、触球/传球/战术不具备可靠判断 |

完整证据见 [`FINDINGS.md`](FINDINGS.md) §11。

## 结论先行

- **能用**：在 M3 Max 40 核 GPU 上，单目标追踪实测 **0.54–0.73 FPS**（1.4–1.9 s/帧），50 帧 5 秒视频端到端（含 VLM）约 **110 秒**。
- **不能实时**：离线/准离线工具，不是直播方案。
- **对手工的依赖仍然存在**：首帧框选质量直接决定成败——框压草地时模型会「认真地追踪一块草」（本项目已用预览闸门拦住，见 FINDINGS）。
- 详细实验数据、失败模式与已知局限：[`FINDINGS.md`](FINDINGS.md)。

## 两阶段用法

```
① 上传 → ② 选点 → ④ 预览掩码 → ⑤ 追踪（SAM+TrackGuard，可缓存）
                                        ↓ 立即得到：高亮视频 / 质量时间轴 / 逐帧数据
                                  ⑥ 理解（VLM+EvidenceGuard，可反复重试）
```

命令行同名 API：`pipeline.track(...)` 与 `pipeline.understand(...)`。

## 安装

需要 macOS + Apple Silicon（MLX），Python **3.13+**，磁盘约 8 GB（模型 1.75 GB + 5.76 GB）。

```bash
git clone <this repo> nl-001-playerscope && cd nl-001-playerscope
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# mlx-cv 目前未发布到 PyPI 的稳定版，按下面这一行装：
uv pip install --python .venv/bin/python "mlx-cv @ git+https://github.com/appautomaton/mlx-cv@f9efadb"
```

### 下载模型（权重不进仓库）

```bash
# SAM 3.1 (MLX, BF16, ~1.75 GB) —— 必须是这个包，HF mlx-community 那个版本元数据不兼容
huggingface-cli download appautomaton/sam3.1-multiplex-bf16-mlx \
  --revision c087cfe51bfaa98f4d272d416317ecdf5221b8b9 --local-dir models/appautomaton-sam3.1-multiplex

# Qwen3-VL 8B Instruct 4bit (MLX, ~5.76 GB)
huggingface-cli download mlx-community/Qwen3-VL-8B-Instruct-4bit \
  --revision defcdea7cc7a4b0858fea563cbbce171d328e457 --local-dir models/qwen3vl-8b-4bit
```

国内网络：在上面两条命令前加 `HF_ENDPOINT=https://hf-mirror.com`；直连/镜像不稳时用 `scripts/par_get.py <url> <dir>`（16 线程分段 Range 下载，实测 0.5→6 MB/s）。

## 运行

```bash
.venv/bin/python app/app.py          # http://127.0.0.1:7861
```

界面里：**① 上传 4–15 s 视频 → ② 选点方式（框=两次点击 / 点=单点）→ ③ 首帧点击球员 → ④ 预览首帧掩码（有警告就重选）→ ⑤ 开始分析** → 右侧得到高亮视频、追踪质量时间轴、动作观察卡、JSON/MP4 导出。

命令行等价入口（同一套 pipeline）：

```bash
.venv/bin/python scripts/run_nl001.py --video samples/A_single/A_single_640x480_10fps.mp4 \
  --box 430,55,520,230 --out runs/demo
.venv/bin/python scripts/trackguard.py runs/demo            # 质检 + 清洗掩码
.venv/bin/python scripts/accept_report.py runs/demo         # 缩略图 + 摘要
```

## 代码结构

```
app/pipeline.py     核心：解码 → preview_mask 闸门 → SAM 传播 → TrackGuard → 时间轴
                    → 采样证据帧(T1/T2) → VLM → EvidenceGuard → result.json
app/app.py          Gradio UI（8 项功能全在这层薄封装）
scripts/            实验与取证脚本（run_nl001 / trackguard / guard_compare /
                    contact_sheet* / p1c_* / p2_variants / accept_report / par_get）
samples/            可再发布的演示素材（见 samples/SOURCES.md 授权）
outputs/            实际运行产物（A 单人样例；验收仅保留 JSON 与图表，不含转播画面）
```

## 输出格式（`result.json`）

```jsonc
{
  "meta": {
    "prompt": {"type": "box", "coords": [733, 400, 772, 447]},
    "sam": {"model": "appautomaton/sam3.1-multiplex-bf16-mlx", "fps_effective": 0.73},
    "guard_summary": {"valid": 45, "suspect": 5, "lost": 0},
    "vlm": {"model": "Qwen3-VL-8B-Instruct-4bit", "n_images": 8, "latency_s": 31.5,
            "sample_frames": [0,7,14,...], "sample_times": [0.0,0.7,...], "raw_text": "..."},
    "evidence_guard": {"ok": 7, "uncertain": 0, "reject": 0},
    "tracking": [{"frame": 0, "state": "valid", "raw": {...}, "clean": {...}}, ...]
  },
  "events": [
    {"start_s": 0.0, "end_s": 0.7, "observed_action": "...", "evidence_frames": [0],
     "target_visibility": "clear", "ball_state": "no_ball_visible",
     "interpretation": "", "uncertainty": "看不清",
     "guard_verdict": "ok", "guard_flags": [], "guard_note": ""}
  ]
}
```

`guard_verdict` 由**确定性规则**给出（不是模型自评）：`ok` / `uncertain` / `reject`，触发条件见 FINDINGS「EvidenceGuard 规则」。

## 已知局限（摘要）

1. 0.5–0.7 FPS，只能离线；两路并跑会互相拖慢。
2. 小目标（远景 <25 px 宽）掩码偏瘦，需框选准确或换近景素材。
3. 单目标；未做多目标 multiplex、未测反向传播与跨镜头重识别。
4. VLM 只给 8 帧时动作粒度粗，且倾向重复同一句；16 帧会撞 `max_tokens` 截断（见 FINDINGS）。
5. `ball_state` 偏保守（常报 `no_ball_visible`），会漏报而不易虚报；这是刻意的取舍。
6. 无动作级真值标注，动作正确性只能人工/外审定性。

## 授权

- 代码：MIT。
- 演示素材：`samples/A_single` 源自 Wikimedia Commons **公有领域**作品；`samples/D_overhead_optional` 为 **CC BY-SA 4.0**（作者 Maximilian Schönherr，改作后同样以 CC BY-SA 4.0 提供，需署名）。
- **不含**：任何电视台转播画面（Roboflow `sports` 示例片源自电视转播，版权属转播方，仅本地验证，未进入本仓库）、任何模型权重、任何私有文件。
- 模型：SAM 3.1 遵循 Meta SAM License；Qwen3-VL 遵循其 Apache-2.0/模型卡条款。
