# Runbook

## Setup

```bash
uv sync --extra dev
uv run pytest
```

Contract tests need the sibling contracts package:

```bash
uv pip install -e ../mrex_contracts
uv run --no-sync pytest
```

## CLI

Full option reference: [CLI.md](CLI.md).

```bash
uv run mrex-vision --version
uv run mrex-vision info
uv run mrex-vision check-config configs/vision.default.yaml
uv run mrex-vision check-config configs/profiles/rehearsal.yaml   # profile overlays are fragments; validate after merging

# Offline embryo inference from a video file (virtual camera source)
uv run mrex-vision run embryo --video tests/video_source/ccd/embryo.mp4 \
  --weights training/weights/embryo_obb.pt --out artifacts/embryo_video \
  --video-out artifacts/embryo_video.mp4

# Live embryo inference from the Basler CCD camera (needs the camera + training extras)
uv sync --extra camera --extra training
uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt \
  --frames 100 --out artifacts/embryo_live --video-out artifacts/embryo_live.mp4
```

## Basler camera source

- `kind: basler` in `cameras.<id>.source` uses `pypylon` (`uv sync --extra camera`).
  `exposure_us` and `gain` disable the matching auto mode and are applied after
  opening; `index` selects the device in Pylon enumeration order (default `0`).
- `run embryo --camera` reads frames from `cameras.ccd.source`. `--frames`
  defaults to `0`: all frames until EOF for `--video`, until Ctrl-C for `--camera`.
- Trained weights are not committed. Copy `training/weights/embryo_obb.pt` from
  a training machine (AirDrop / `scp`) or point `--weights` / `MREX_MODEL_DIR`
  at it; `yolov8n-obb.pt` is only needed for retraining.

## Configuration

- `configs/vision.default.yaml` is a complete default config and validates against
  `configs/vision.schema.json`.
- `configs/profiles/{production,rehearsal,test}.yaml` are overlays applied on top
  of the default config.
- `${VAR}` placeholders are resolved at runtime by `mrex_vision.config.expand_env()`.
  `MREX_MODEL_DIR` points to the directory containing trained weights.

## Embryo OBB dataset

Class order is fixed by `training/embryo_obb/classes.txt` and
`training/embryo_obb/dataset.yaml`:

| Class id | Label | Role |
| --- | --- | --- |
| 0 | `Embryo` | Embryo candidate; post-inference, isolated boxes are the manipulation targets |

The current dataset has only class 0 (`Embryo`). `Embryo_shriveled` is reserved
for a future revision and is not labeled or trained yet.

- `training/datasets/preannotate.py` writes `Embryo` for both single-mask and
  `cluster_fit` proposals. Review/correct the JSON files in
  `training/datasets/raw_data/` with X-AnyLabeling.
- Generate the YOLO-OBB split from the reviewed JSON files:

  ```bash
  uv run python training/datasets/export_yolo_obb.py
  ```

  The script exports normalized 4-point OBB labels, clips boxes that extend past
  the image border, deduplicates images by MD5, splits deterministically at 8:2
  (`--seed`, `--train-ratio`), and writes
  `training/datasets/embryo_obb/{images,labels}/{train,val}` plus
  `dataset_split.json`. That directory is the `path` configured in
  `training/embryo_obb/dataset.yaml` and is not committed.
- Touching/cluster boxes are **not** a training class: after inference,
  `pipelines.embryo.detector.reject_overlapping: true` drops every detection
  whose OBB overlaps another detection (`mrex_vision.core.detection.boxes_overlap`
  / `filter_isolated_boxes`), keeping only isolated single-embryo boxes. Apply
  `filter_ignored_labels` first, then `filter_isolated_boxes` on the remaining
  `Embryo` boxes.
- `pipelines.embryo.detector.ignored_labels` (default: `["Embryo_shriveled"]`)
  lists classes filtered out before they become manipulation targets;
  `mrex_vision.core.detection.filter_ignored_labels` implements the pure filter.
  It is a no-op while the dataset has only class 0.

### Training

```bash
uv sync --extra training
uv run python training/embryo_obb/train_obb.py
```

`train_obb.py` trains `yolov8n-obb.pt` on `training/embryo_obb/dataset.yaml`
(`imgsz=1024`, `epochs=200`, `batch=8`, `freeze=10`, rotation / flip / mosaic /
HSV augmentation), writes runs under `training/embryo_obb/runs/`, and copies
`best.pt` to `training/weights/embryo_obb.pt`. Point `MREX_MODEL_DIR` at the
directory that holds that weights file.

Device selection defaults to `mps` when PyTorch reports Apple Metal (M4 Pro)
availability, otherwise `cpu`; override with `--device cpu` (or `--device mps`).
The MPS path was verified on this stack (`torch 2.16.0`, `ultralytics 8.4.254`)
at the full `imgsz=1024` setting.

## Current phase status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Skeleton + core pure logic | Done |
| 2 | Backends + offline CLI (ArUco, tip, YOLO-OBB) | Not started |
| 3 | Pipelines + calibration artifacts | Not started |
| 4 | Plugin runtime wiring (blackboard, events, artifact store) | Not started |
| 5 | Freeze legacy repositories | Not started |
