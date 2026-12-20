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

```bash
uv run mrex-vision --version
uv run mrex-vision info
uv run mrex-vision check-config configs/vision.default.yaml
uv run mrex-vision check-config configs/profiles/rehearsal.yaml   # profile overlays are fragments; validate after merging
```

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
| 1 | `Embryo_shriveled` | Shriveled/deflated embryo; ignored at inference |

- `training/datasets/preannotate.py` writes `Embryo` for both single-mask and
  `cluster_fit` proposals. `Embryo_shriveled` is assigned manually during review
  in X-AnyLabeling.
- Touching/cluster boxes are **not** a training class: after inference,
  `pipelines.embryo.detector.reject_overlapping: true` drops every detection
  whose OBB overlaps another detection (`mrex_vision.core.detection.boxes_overlap`
  / `filter_isolated_boxes`), keeping only isolated single-embryo boxes. Apply
  `filter_ignored_labels` first, then `filter_isolated_boxes` on the remaining
  `Embryo` boxes.
- To expose both labels in X-AnyLabeling, add them to the `labels` list in
  `~/.xanylabelingrc` (or edit a shape's label directly):
  `labels: [Embryo, Embryo_shriveled]`.
- Export reviewed annotations with X-AnyLabeling's YOLO OBB exporter and select
  `training/embryo_obb/classes.txt` as the classes file, then place the split
  under the `path` configured in `training/embryo_obb/dataset.yaml`.
- `pipelines.embryo.detector.ignored_labels` (default: `["Embryo_shriveled"]`)
  lists classes filtered out before they become manipulation targets;
  `mrex_vision.core.detection.filter_ignored_labels` implements the pure filter.

## Current phase status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Skeleton + core pure logic | Done |
| 2 | Backends + offline CLI (ArUco, tip, YOLO-OBB) | Not started |
| 3 | Pipelines + calibration artifacts | Not started |
| 4 | Plugin runtime wiring (blackboard, events, artifact store) | Not started |
| 5 | Freeze legacy repositories | Not started |
