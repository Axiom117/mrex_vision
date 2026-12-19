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

## Current phase status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Skeleton + core pure logic | Done |
| 2 | Backends + offline CLI (ArUco, tip, YOLO-OBB) | Not started |
| 3 | Pipelines + calibration artifacts | Not started |
| 4 | Plugin runtime wiring (blackboard, events, artifact store) | Not started |
| 5 | Freeze legacy repositories | Not started |
