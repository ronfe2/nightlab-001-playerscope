# NL-001 · PlayerScope（中文说明）

**在 Apple Silicon 上本地运行的球员追踪 + 对象中心视频理解实验**：首帧点/框指定一名球员 → SAM 3.1（MLX）逐帧传播掩码 → TrackGuard 连通域质检 → 本地 Qwen3-VL 产出带时间戳/证据帧/不确定性的观察卡。全程本地推理，无付费 API。

> 这是一个**可运行的实验工具**，不是球探、技战术分析或自动解说产品，也不提供维护。

![demo](docs/demo.png)

## 两阶段

1. **track()**：首帧 prompt → SAM 3.1 传播 → TrackGuard 三态（valid/suspect/lost）→ 高亮视频、质量时间轴、`track.json`（内容寻址缓存，重跑 0.1 s）。
2. **understand()**：采样 4–16 帧 → Qwen3-VL 8B 4bit → EvidenceGuard 确定性校验（每条证据是否落在事件区间内、是否越界、控球断言是否有 `ball_state` 支撑）→ 事件卡 + `result.json` + 原始输出。失败只重试本阶段，绝不重跑 SAM。

## 实测（M3 Max / 40 核 GPU / 64 GB）

| 素材 | 帧数 | SAM | 结果 |
|---|---|---|---|
| 5 s / 50 帧 720p | 50 | 0.70 FPS | 45 valid / 5 suspect / 0 lost |
| 12 s / 122 帧 720p | 122 | 0.62 FPS | 118 / 4 / 0 |
| 12 s / 300 帧 25 fps | 300 | 0.63 FPS | 474 s，建议改 5 fps |

VLM：8 图 9–20 s、4.3–5.1k prompt tokens、峰值 7.4–7.6 GB。

## 安装与运行

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python "mlx-cv @ git+https://github.com/appautomaton/mlx-cv@f9efadb"
# 模型下载命令见 README.md（SAM 1.75 GB + Qwen3-VL 5.76 GB，不进仓库）
.venv/bin/python app/app.py     # http://127.0.0.1:7861
```

## 能做什么 / 不能做什么

- ✅ 单目标逐帧掩码、三态质量标记、两阶段缓存、真实时长无插值导出、截断输出恢复、逐条证据区间校验。
- 🟡 掩码高亮让模型注意到球与脚的关系；局部裁剪在 1 个窗口判对"球在脚边"（样本量 1）。
- ⛔ 球况识别不稳定、球人分离时刻从未捕获、事件切分不一致、触球/传球/战术不可靠。
- **校验通过率 ≠ 身份准确率或动作理解准确率**。

完整数据与失败案例：[FINDINGS.md](FINDINGS.md)。许可证：[LICENSE](LICENSE) 仅覆盖本仓库代码；第三方模型与素材见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
