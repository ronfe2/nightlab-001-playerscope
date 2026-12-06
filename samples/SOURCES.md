# NL-001 测试素材来源与授权记录

生成时间：2026-12-06 · 工具：`ffmpeg` (imageio-ffmpeg 9.0) · 统一 720P 上限（低分辨率原片不放大）、保留原帧率 + 10 FPS 推理版

> **使用范围**：以下素材仅用于本地技术验证（NL-001 PlayerScope P0）。
> Roboflow 样例源自电视转播画面（体育版权归转播方/俱乐部所有），**不提交公开仓库、不再分发、不用于训练**。
> Wikimedia 两段为公有领域 / CC BY-SA 4.0，若将来公开演示需按 CC BY-SA 署名。

## 原片（`samples/raw/`，未修改）

| 文件 | 来源 | 时长 / 规格 | 授权 |
|---|---|---|---|
| `0bfacc_0.mp4` | https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh → Google Drive `12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF` | 30.0 s / 1920×1080 / 25 fps | Roboflow `sports` 仓库 MIT；**画面版权属转播方**（ScoutingFeed 水印），仅本地验证 |
| `2e57b9_0.mp4` | 同上 → Drive `19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf` | 30.0 s / 1920×1080 / 25 fps | 同上 |
| `08fd33_0.mp4` | 同上 → Drive `1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-` | 30.0 s / 1920×1080 / 25 fps | 同上 |
| `scissors_soccer.ogv` | https://commons.wikimedia.org/wiki/File:Scissors_soccer.theora.ogv | 13.5 s / 640×480 / 29.97 fps / theora | **Public domain**（作者 shiratama008） |
| `amateur_torschuss.webm` | https://commons.wikimedia.org/wiki/File:Amateurfu%C3%9Fball_Torschuss_von_oben.webm | 32.0 s / 3840×2160 / 29.97 fps / vp9 | **CC BY-SA 4.0**（作者 Maximilian Schönherr） |

## 样例（`samples/<类>/`）

| 类 | 文件 | 来源与截取 | 规格 |
|---|---|---|---|
| **A 单人清晰动作** | `A_single/A_single_640x480_2997fps.mp4` | scissors_soccer.ogv，`-ss 3.0 -t 6` | 640×480 / 29.97 fps / 180 帧 / 6.01 s（原分辨率，未放大） |
| | `A_single/A_single_640x480_10fps.mp4` | 同上转 10 fps | 640×480 / 10 fps / 62 帧 / 6.20 s |
| **B 多人跑位传球** | `B_match/B_match_1280x720_25fps.mp4` | 0bfacc_0.mp4，`-ss 5.0 -t 10` → 720p | 1280×720 / 25 fps / 250 帧 / 10.0 s |
| | `B_match/B_match_1280x720_10fps.mp4` | 同上转 10 fps | 1280×720 / 10 fps / 102 帧 / 10.2 s |
| **C 多人交错/遮挡** | `C_occlusion/C_occlusion_1280x720_25fps.mp4` | 08fd33_0.mp4（绿/白两队，中圈密集交错），`-ss 6.0 -t 12` → 720p | 1280×720 / 25 fps / 300 帧 / 12.0 s |
| | `C_occlusion/C_occlusion_1280x720_10fps.mp4` | 同上转 10 fps | 1280×720 / 10 fps / 122 帧 / 12.2 s |
| **D 额外·俯拍**（备用） | `D_overhead_optional/D_overhead_1280x720_2997fps.mp4` | amateur_torschuss.webm，`-ss 8.0 -t 12` → 720p | 1280×720 / 29.97 fps / 360 帧 / 12.0 s |
| | `D_overhead_optional/D_overhead_1280x720_10fps.mp4` | 同上转 10 fps | 1280×720 / 10 fps / 122 帧 / 12.2 s |

每个类目录另含 `<类>__first_frame.png`（首帧，用于选定目标球员；D 亦同）。

## 备注

- A 类源片为 4:3 带上下黑边（原片本身如此），未裁切、未拉伸。
- 俯拍 D 类来自 4K 原片缩到 720p，人均约 10–14 px，**不适合做分割目标**，仅备查。
- 复现命令：见 `scripts/make_samples.sh`。
