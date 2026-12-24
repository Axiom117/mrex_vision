# CLI reference

`mrex-vision` is the standalone CLI (runs without the microkernel). Run it from the
repository root as `uv run mrex-vision ...`.

Extras needed by `run embryo`:

- `training` — ultralytics + OpenCV (detector inference, `--out`, `--video-out`)
- `camera` — `pypylon` (`--camera` with a Basler source)

```bash
uv sync --extra camera --extra training
```

## Quick reference

| Task | Command |
| --- | --- |
| Version | `uv run mrex-vision --version` |
| Module info | `uv run mrex-vision info` |
| Validate a config | `uv run mrex-vision check-config configs/vision.default.yaml` |
| Offline video inference | `uv run mrex-vision run embryo --video tests/video_source/ccd/test_embryo_01.mp4 --weights training/weights/embryo_obb.pt` |
| Live camera, analysis only | `uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt --jsonl artifacts/embryo_live.jsonl` |
| Live camera, fixed frame count | `uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt --frames 100` |
| Live camera, record annotated video | `uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt --frames 300 --video-out artifacts/embryo_live.mp4` |
| Save overlay PNGs | add `--out artifacts/embryo_live` |

## Top-level commands

| Command | Description |
| --- | --- |
| `mrex-vision --version` | Print the package version. |
| `mrex-vision info` | Print version, plugin id (`execution.vision`) and pipeline names. |
| `mrex-vision check-config PATH` | Validate a config file against `configs/vision.schema.json`. Prints `ok` or `invalid: ...`. Does not expand `${VAR}` placeholders. Profile overlays in `configs/profiles/` are fragments and are not standalone configs. |
| `mrex-vision run embryo ...` | Run the embryo OBB pipeline on a video file or live camera (below). |

## `mrex-vision run embryo`

```text
mrex-vision run embryo (--video FILE | --camera) [options]
```

Per frame: detect OBBs → drop `ignored_labels` → optionally drop overlapping boxes
(`reject_overlapping`) → apply confidence threshold → derive pixel-space geometry.
Prints one summary line per frame.

### Source (one required, mutually exclusive)

| Option | Meaning |
| --- | --- |
| `--video FILE` | Replay a recorded video. Replaces `cameras.ccd.source` with `{kind: video_file, path: FILE}`; playback FPS comes from the file. |
| `--camera` | Read frames from `cameras.ccd.source` in the config (default: `kind: basler`, `exposure_us: 10000`, `gain: 0.0`). |

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--config PATH` | `configs/vision.default.yaml` | Config to load; `${VAR}` placeholders are expanded before validation. |
| `--weights PATH` | `${MREX_MODEL_DIR}/embryo_obb.pt` | Detector weights; overrides `pipelines.embryo.detector.weights`. |
| `--conf FLOAT` | `0.3` (config) | Confidence threshold; overrides `pipelines.embryo.detector.conf`. |
| `--imgsz N` | `1024` | Detector input size in pixels. |
| `--frames N` | `0` | Stop after `N` **frames** (total count, not FPS). `0` = until EOF with `--video`, until Ctrl-C with `--camera`. |
| `--jsonl PATH` | off | Write one JSON object per frame (JSON Lines); overwrites the file at start. |
| `--out DIR` | off | Write one overlay PNG per frame (`000000.png`, ...); directory created if missing. |
| `--video-out PATH` | off | Write annotated video: `.mp4` → `mp4v`, `.avi` → `MJPG`. FPS from the source (video file, or camera `ResultingFrameRate`, fallback 30). |

`--out` and `--video-out` add per-frame disk I/O; omit both for long runs.

### Basler camera source (`--camera`)

Set under `cameras.ccd.source` in the config:

| Key | Default | Meaning |
| --- | --- | --- |
| `kind` | `basler` | `basler` and `video_file` (`path`) are implemented; `uvc_video` / `image_dir` fail with `unsupported camera source`. |
| `index` | `0` | Device index in Pylon enumeration order (when several cameras are connected). |
| `exposure_us` | `10000` | Exposure in µs; `ExposureAuto` is set to `Off` first. |
| `gain` | `0.0` | Gain in dB (GigE/USB cameras); `GainAuto` is set to `Off` first. |

Acquisition: latest-frame strategy (old frames are dropped, not buffered, when
detection is slower than the camera), grab timeout 5 s, frames converted to
3-channel BGR.

### Outputs

stdout:

```text
frame 0: 2 target(s)
  [0] center=(795.5, 789.9) angle=1.086 length=92.6 width=34.2 conf=0.87
```

- `angle` is the long-axis heading in `(-pi/2, pi/2]` (radians).
- Overlay PNG/video: green = kept target, red = box dropped by `reject_overlapping`;
  center dot, grasp points and confidence label are drawn.
- JSONL record (kept targets only):

```json
{"seq": 0, "timestamp_ns": 0, "targets": [{"center_px": [795.5, 789.9], "angle_rad": 1.086, "length_px": 92.6, "width_px": 34.2, "axis_endpoints_px": [[...], [...]], "grasp_points_px": [[...], [...]], "confidence": 0.87, "anterior_pole_px": null}]}
```

`timestamp_ns` is the media position for `--video` and `time.monotonic_ns()` at
grab time for `--camera`.

### Exit codes and stopping

| Code | Meaning |
| --- | --- |
| `0` | Success, including Ctrl-C during `--camera`. |
| `1` | Invalid config, missing video/weights, unsupported source, camera open error, 5 s frame timeout, negative `--frames`, or unable to open the video writer. |

- Ctrl-C prints `interrupted`, closes the camera, flushes JSONL and releases the
  video writer.
- `--video` stops at EOF or `--frames`, whichever comes first; `--camera` stops at
  `--frames`, Ctrl-C, or a frame timeout (timeout exits `1`).

### Environment variables

| Variable | Meaning |
| --- | --- |
| `MREX_MODEL_DIR` | Directory holding `embryo_obb.pt` for the default `weights` path; not needed when `--weights` is given. |
| `MREX_VISION_SCHEMA` | Override path to the config JSON schema. |

### Notes

- Trained weights are not committed: copy `training/weights/embryo_obb.pt` to the
  machine or point `--weights` / `MREX_MODEL_DIR` at it. `yolov8n-obb.pt` is only
  needed for retraining.
- Both `--video` and `--jsonl`/`--out`/`--video-out` paths are relative to the
  current working directory.
