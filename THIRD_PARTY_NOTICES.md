# Third-party notices

This repository contains only project code plus two licensed demo clips. Model weights are **not** included and are downloaded separately by the user.

## Models (not redistributed here)

| Component | Source | Licence | Notes |
|---|---|---|---|
| SAM 3.1 (weights `appautomaton/sam3.1-multiplex-bf16-mlx`) | Meta / App Automaton | SAM License (see the model card) | downloaded by the user at install time |
| Qwen3-VL-8B-Instruct-4bit | Qwen / mlx-community | Apache-2.0 (see model card) | downloaded by the user at install time |

## Libraries

| Library | Licence |
|---|---|
| mlx-cv (`appautomaton/mlx-cv@f9efadb`, vendored behaviour referenced only) | MIT |
| MLX | MIT |
| mlx-vlm | MIT |
| Gradio | Apache-2.0 |
| PyAV (FFmpeg bindings) | BSD-3-Clause |
| OpenCV | Apache-2.0 |
| NumPy / Pillow / Matplotlib | BSD / HPND / PSF-based |

`requirements.txt` pins the exact versions used for the published measurements.

## Demo footage (`samples/`)

| Clip | Source | Author | Licence | Changes |
|---|---|---|---|---|
| `samples/A_single/*` | [Scissors soccer](https://commons.wikimedia.org/wiki/File:Scissors_soccer.theora.ogv) (Wikimedia Commons) | shiratama008 | **Public domain** | trimmed 6 s, re-encoded to H.264, 10 fps variant added |
| `samples/D_overhead_optional/*` | [Amateurfußball Torschuss von oben](https://commons.wikimedia.org/wiki/File:Amateurfu%C3%9Fball_Torschuss_von_oben.webm) (Wikimedia Commons) | Maximilian Schönherr | **CC BY-SA 4.0** | trimmed 12 s, scaled 4K→720p, 10 fps variant added; derivative released under CC BY-SA 4.0 |

`samples/SOURCES.md` carries the full provenance table, including source material that is **not** redistributed.

## Explicitly **not** included

- Broadcast football footage and any derivative frames, crops, contact sheets or highlighted videos made from it (rights belong to the broadcasters). Those were used locally for validation only and were removed from this repository before publication.
- Model weights, caches, API credentials, personal data.
