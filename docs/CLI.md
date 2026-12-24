# CLI 参考

`mrex-vision` 是独立命令行工具（不依赖微内核运行）。在仓库根目录用 `uv run mrex-vision ...` 执行。

`run embryo` 需要的 extras：

- `training`：ultralytics + OpenCV（模型推理、`--out`、`--video-out`）
- `camera`：`pypylon`（`--camera` 连接 Basler 相机）

```bash
uv sync --extra camera --extra training
```

## 常用命令速查

| 任务 | 命令 |
| --- | --- |
| 查看版本 | `uv run mrex-vision --version` |
| 查看模块信息 | `uv run mrex-vision info` |
| 校验配置 | `uv run mrex-vision check-config configs/vision.default.yaml` |
| 离线视频推理 | `uv run mrex-vision run embryo --video tests/video_source/ccd/test_embryo_01.mp4 --weights training/weights/embryo_obb.pt` |
| 真机长跑，只记录结果 | `uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt --jsonl artifacts/embryo_live.jsonl` |
| 真机定量抓帧（N 帧后自动停） | `uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt --frames 100` |
| 真机录标注视频 | `uv run mrex-vision run embryo --camera --weights training/weights/embryo_obb.pt --frames 300 --video-out artifacts/embryo_live.mp4` |
| 保存叠框 PNG | 追加 `--out artifacts/embryo_live` |

## 常用示例

### 1. 离线视频推理（全量输出）

```bash
uv run mrex-vision run embryo \
  --video tests/video_source/ccd/test_embryo_01.mp4 \
  --weights training/weights/embryo_obb.pt \
  --out artifacts/embryo_video \
  --jsonl artifacts/embryo_video.jsonl \
  --video-out artifacts/embryo_video.mp4
```

读到视频结束或达到 `--frames` 为止；终端、JSONL、PNG、视频四种输出都按需组合。

### 2. 真机长时间实验（不存图片、不录视频）

```bash
uv run mrex-vision run embryo --camera \
  --weights training/weights/embryo_obb.pt \
  --jsonl artifacts/embryo_live.jsonl
```

- 不传 `--out` / `--video-out` 就不会落盘图片或视频，磁盘只增加每帧一行的 JSONL。
- 不传 `--frames`（默认 `0`）即一直运行，**按 Ctrl-C 随拍随停**；退出前会关闭相机并刷新 JSONL。

### 3. 定量拍摄：满 N 帧自动停止

```bash
uv run mrex-vision run embryo --camera \
  --weights training/weights/embryo_obb.pt --frames 100
```

`--frames` 是**处理的总帧数上限**（不是帧率）。处理完第 100 帧后自动正常退出（返回码 0）。实际时长 ≈ N / 相机帧率，例如 30 fps 下约 3.3 秒。

### 4. 需要时才录制标注视频

```bash
uv run mrex-vision run embryo --camera \
  --weights training/weights/embryo_obb.pt \
  --frames 300 \
  --out artifacts/embryo_live \
  --video-out artifacts/embryo_live.mp4
```

- 只录一小段用 `--frames 300` 限定；不传 `--frames` 则一直录制到 Ctrl-C。
- 视频播放帧率取相机 `ResultingFrameRate`（读不到时回退 30）。

### 5. 校验配置文件

```bash
uv run mrex-vision check-config configs/vision.default.yaml
# ok，或 invalid: <原因>（退出码 1）
```

## 顶层命令

| 命令 | 说明 |
| --- | --- |
| `mrex-vision --version` | 打印包版本。 |
| `mrex-vision info` | 打印版本、插件 id（`execution.vision`）和 pipeline 名称。 |
| `mrex-vision check-config PATH` | 按 `configs/vision.schema.json` 校验配置文件，输出 `ok` 或 `invalid: ...`。不展开 `${VAR}` 占位符；`configs/profiles/` 下是叠加片段，不能单独校验。 |
| `mrex-vision run embryo ...` | 对视频文件或实时相机运行胚胎 OBB 推理（见下）。 |

## `mrex-vision run embryo`

```text
mrex-vision run embryo (--video FILE | --camera) [选项]
```

每帧流程：检测 OBB → 过滤 `ignored_labels` → 可选剔除重叠框（`reject_overlapping`）→ 置信度过滤 → 计算像素空间几何，并输出一行摘要。

### 输入源（二选一，必填且互斥）

| 选项 | 含义 |
| --- | --- |
| `--video FILE` | 回放录制的视频文件。将 `cameras.ccd.source` 替换为 `{kind: video_file, path: FILE}`，播放帧率取自文件。 |
| `--camera` | 使用配置中的 `cameras.ccd.source` 实时采集（默认配置：`kind: basler`、`exposure_us: 10000`、`gain: 0.0`）。 |

### 选项

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--config PATH` | `configs/vision.default.yaml` | 配置文件路径；校验前会展开 `${VAR}` 占位符。 |
| `--weights PATH` | `${MREX_MODEL_DIR}/embryo_obb.pt` | 模型权重，覆盖 `pipelines.embryo.detector.weights`。 |
| `--conf FLOAT` | `0.3`（配置） | 置信度阈值，覆盖 `pipelines.embryo.detector.conf`。 |
| `--imgsz N` | `1024` | 检测器输入尺寸（像素）。 |
| `--frames N` | `0` | 处理 N 帧后停止（**总帧数**，不是帧率）。`0`：`--video` 读到文件结束，`--camera` 运行到 Ctrl-C。 |
| `--jsonl PATH` | 关闭 | 每帧写一行 JSON（JSON Lines）；启动时覆盖同名文件。 |
| `--out DIR` | 关闭 | 每帧保存一张叠框 PNG（`000000.png`…），目录不存在会自动创建。 |
| `--video-out PATH` | 关闭 | 写标注视频：`.mp4` 用 `mp4v`，`.avi` 用 `MJPG`；帧率取输入源（视频文件或相机 `ResultingFrameRate`，回退 30）。 |

`--out` 和 `--video-out` 会带来每帧磁盘写入，长时间实验建议不加。

### Basler 相机源（`--camera`）

配置位置：`cameras.ccd.source`。

| 键 | 默认值 | 含义 |
| --- | --- | --- |
| `kind` | `basler` | 已实现 `basler` 和 `video_file`（需 `path`）；`uvc_video` / `image_dir` 会报 `unsupported camera source`。 |
| `index` | `0` | Pylon 枚举顺序中的设备索引（接多台相机时使用）。 |
| `exposure_us` | `10000` | 曝光时间（µs）；设置前会先把 `ExposureAuto` 设为 `Off`。 |
| `gain` | `0.0` | 增益（GigE/USB 相机单位为 dB）；设置前会先把 `GainAuto` 设为 `Off`。 |

采集行为：最新帧策略（推理慢于相机时丢旧帧、不积压缓冲）；抓帧超时 5 秒（超时报 `camera frame timeout` 并返回 1）；帧统一转为 3 通道 BGR。

### 输出

终端（stdout）：

```text
frame 0: 2 target(s)
  [0] center=(795.5, 789.9) angle=1.086 length=92.6 width=34.2 conf=0.87
```

- `angle` 是长轴方向角，范围 `(-pi/2, pi/2]`（弧度）。
- 叠框 PNG/视频：绿色 = 保留目标，红色 = 被 `reject_overlapping` 剔除的框；同时绘制中心点、抓取点（grasp points）和置信度文字。
- JSONL 每行格式（只含保留目标）：

```json
{"seq": 0, "timestamp_ns": 0, "targets": [{"center_px": [795.5, 789.9], "angle_rad": 1.086, "length_px": 92.6, "width_px": 34.2, "axis_endpoints_px": [[...], [...]], "grasp_points_px": [[...], [...]], "confidence": 0.87, "anterior_pole_px": null}]}
```

`timestamp_ns`：`--video` 为视频内的播放时间；`--camera` 为抓帧时刻的 `time.monotonic_ns()`。

### 退出码与停止条件

| 退出码 | 含义 |
| --- | --- |
| `0` | 正常完成，包括 `--camera` 下按 Ctrl-C。 |
| `1` | 配置无效、视频/权重不存在、相机源未实现、相机打开失败、抓帧超时（5 秒）、`--frames` 为负、视频写入器打开失败。 |

- Ctrl-C 会在 stderr 打印 `interrupted`，关闭相机、刷新 JSONL、释放视频写入器后返回 0。
- `--video`：读到 EOF 或达到 `--frames` 先到者停；`--camera`：达到 `--frames`、Ctrl-C 或抓帧超时（超时返回 1）停。

### 环境变量

| 变量 | 含义 |
| --- | --- |
| `MREX_MODEL_DIR` | 默认 `weights` 路径所在目录（存放 `embryo_obb.pt`）；传了 `--weights` 就不需要。 |
| `MREX_VISION_SCHEMA` | 覆盖配置 JSON Schema 的路径。 |

### 备注

- 训练权重不随仓库分发：把 `training/weights/embryo_obb.pt` 拷到目标机器，或用 `--weights` / `MREX_MODEL_DIR` 指向它；`yolov8n-obb.pt` 只在重新训练时需要。
- `--video`、`--jsonl`、`--out`、`--video-out`、`--weights` 的相对路径都相对于**当前工作目录**。
