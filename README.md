# mrex_vision

Vision perception plugin (`execution.vision`) for the M-REx micromanipulation platform.

The module owns two cameras and three perception pipelines:

| Camera | Target | Method | Output |
| --- | --- | --- | --- |
| Microscope CCD (Basler Pylon) | Drosophila embryos | YOLOv8-OBB rotated boxes | `TargetBatch` -> `/mrex_bb_targets` |
| Microscope CCD (same camera) | Tool tip | OpenCV threshold + contour geometry | `ToolState` -> `/mrex_bb_tool` |
| Side camera (Sony A7m3 via capture card) | ArUco marker on the mechanism | OpenCV ArUco + solvePnP | `Pose6D` -> `/mrex_bb_ee_pose` |

It also publishes the semantic events `vision.target_settled` and
`vision.mechanism_identified`. It never sends serial or actuator commands directly.

## Status

Phase 1 (skeleton + pure logic):

- packaging (`pyproject.toml`), plugin manifest (`manifest.yaml`), config schema and defaults
- `core/`: data types, capability protocols, rotation/pose geometry, camera calibration
  model, OBB embryo geometry, settling state machine
- standalone CLI (`mrex-vision info`, `mrex-vision check-config`, `mrex-vision run embryo`)
- offline `video_file` source, YOLO-OBB detector backend and embryo pipeline
  (`run embryo --video <file>` reuses the same detector/filter/geometry code)
- Basler Pylon camera source (`camera` extra) and `run embryo --camera`
- unit tests for the core layer and plugin lifecycle

Backends (YOLO-OBB, OpenCV ArUco / tip / chessboard calibration, camera sources),
pipelines and runtime wiring (blackboard, events, artifact store) follow in later
phases.

## Layout

```text
configs/                     config schema, default config, profile overlays
src/mrex_vision/
  core/                      types, ports, geometry, calibration, embryo model, settling
  backends/                  third-party implementations (added in phase 2)
  pipelines/                 scenario composition (added in phase 3)
  runtime/                   blackboard / events / artifact store wiring (added in phase 4)
  plugin.py                  VisionPlugin(IPlugin) lifecycle entry
  cli.py                     standalone CLI
tests/                       core, config, standalone and contract tests
training/                    offline datasets, OBB training scripts and weights
tools/                       offline evaluation utilities
docs/                        architecture, migration notes, CLI reference and runbook
```

Dependency direction: `runtime -> pipelines -> core` and `pipelines -> backends -> core`.
Third-party vision libraries (`cv2`, `torch`, `ultralytics`, `pypylon`) may only be
imported from `backends/`.

## Development

```bash
uv sync --extra dev
uv run pytest

# optional: run plugin contract tests against the sibling contracts checkout
uv pip install -e ../mrex_contracts
uv run --no-sync pytest

# type checking
uv run mypy

# CLI
uv run mrex-vision info
uv run mrex-vision check-config configs/vision.default.yaml

# offline embryo inference on a recorded video (virtual camera source)
uv run mrex-vision run embryo \
  --video tests/video_source/ccd/embryo.mp4 \
  --weights training/weights/embryo_obb.pt \
  --out artifacts/embryo_video --jsonl artifacts/embryo_video.jsonl \
  --video-out artifacts/embryo_video.mp4

# live embryo inference from the Basler camera (needs the Pylon runtime)
uv sync --extra camera --extra training
uv run mrex-vision run embryo --camera \
  --weights training/weights/embryo_obb.pt --frames 100 \
  --out artifacts/embryo_live --jsonl artifacts/embryo_live.jsonl

# optional: embryo OBB dataset export + training
uv sync --extra training
uv run python training/datasets/export_yolo_obb.py
uv run python training/embryo_obb/train_obb.py
```
