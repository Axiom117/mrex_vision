# Migration from the legacy repositories

Sources: `mrex_vision_drosophila` (YOLOv8-OBB embryo detection) and
`mrex_vision_pose_estimation` (camera calibration, ArUco pose, tool tip, lock logic).

## Mapping

| Legacy location | New location | Notes |
| --- | --- | --- |
| drosophila `stage1_obb/test_obb.py` (OBB -> grasp geometry) | `core/embryo_model.py` | Long/short axis normalisation, angle wrap, grasp points |
| drosophila `pipeline.py` | `pipelines/embryo.py` + `backends/detection/yolo_obb.py` | OBB single stage only |
| drosophila `stage1_obb/train_obb.py` | `training/embryo_obb/` | Offline training asset |
| drosophila `utility/*.py`, `datasets/`, `raw_data/` | `training/datasets/` | Scripts and annotation JSON committed; raw images, caches and previews are not |
| drosophila `old_version/`, `stage2_spike/` | Not migrated | Historical keypoint/detect experiments |
| pose_estimation `01_capture_calib_images.py` | `backends/sources/basler_pylon.py` + `cli.py` | Camera capture capability |
| pose_estimation `02_run_calibration.py` | `backends/calibration/chessboard_opencv.py` + `pipelines/calibration.py` | Output becomes a versioned calibration artifact |
| pose_estimation `03_pose_estimation.py` | `backends/fiducial/aruco.py` + `pipelines/mechanism_pose.py` + `pipelines/auto_lock.py` | Hard-coded intrinsics -> config; serial controller removed |
| pose_estimation `04_tip_position_estimation.py` | `backends/segmentation/threshold_contour.py` + `pipelines/tool_tip.py` | Threshold/direction settings -> config |
| pose_estimation `06_video_aruco_pose.py` | `mechanism_pose` pipeline + `video_file` source + `cli.py` | No longer a standalone script |
| pose_estimation `05`, `07` evaluation scripts | `tools/` | Offline evaluation reusing `core/geometry.py` |
| pose_estimation `field_variation/`, `docking_time_analysis/` | Not migrated | Owned by `field_variation` and experiment analysis respectively |

## Behavioural changes

- Camera intrinsics, marker length and pixel scale are no longer hard-coded in
  scripts; they are referenced through config and Artifact Store calibration entries.
- The serial magnetic-lock controller (`MagneticFieldController`) is not part of
  this module. The vision module publishes `vision.target_settled` and the
  `field_variation` adapter performs the lock.
- The two-stage detect + keypoint embryo pipeline is replaced by single-stage OBB.
- OpenCV trackbar tuning is replaced by configuration plus CLI overlays.
