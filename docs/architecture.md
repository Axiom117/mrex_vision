# Architecture

`mrex_vision` is an `execution` domain native Python plugin (`execution.vision`,
`python_inproc`) in the M-REx microkernel architecture. The design source of truth
is chapter 6.6 of the M-REx software documentation.

## Layers

| Layer | Path | Responsibility | Allowed dependencies |
| --- | --- | --- | --- |
| Core | `src/mrex_vision/core/` | Data types, capability protocols (Ports), geometry, calibration model, embryo geometry, settling state machine | NumPy, standard library |
| Backends | `src/mrex_vision/backends/` | Concrete implementations: camera sources, YOLO-OBB detector, ArUco fiducial detector, threshold-contour tip segmenter, chessboard calibration, temporal filters | `core`, third-party vision libraries |
| Pipelines | `src/mrex_vision/pipelines/` | Scenario composition: embryo, tool_tip, mechanism_pose, auto_lock, calibration | `core` protocols, injected backends |
| Runtime | `src/mrex_vision/runtime/` | Boundary with the microkernel: L0 DTO conversion, real-time blackboard, event bus, artifact store, workers | `core`, `pipelines`, `mrex-contracts` |

## Dependency rules

```text
runtime -> pipelines -> core
                  \-> backends (injected by runtime.registry, not imported by pipelines)
backends -> core
core     -> numpy / standard library
```

`tests/test_standalone.py` checks that `core/` and `pipelines/` never import
`cv2`, `torch`, `ultralytics` or `pypylon`.

## Data flow

- Basler CCD + embryo pipeline -> `TargetBatch` -> `/mrex_bb_targets`
- Basler CCD + tool_tip pipeline -> `ToolState` -> `/mrex_bb_tool`
- A7m3 + mechanism_pose pipeline -> `Pose6D` -> `/mrex_bb_ee_pose`
- auto_lock pipeline -> `vision.target_settled` event
- mechanism_pose pipeline -> `vision.mechanism_identified` event

## Extension points

- New technology for an existing capability: add a file under the matching
  `backends/<capability>/` folder and select it in config.
- New capability kind: add a protocol to `core/ports.py` and a matching backend folder.
- New scenario: add a module under `pipelines/`.
- New cross-module output: add the writer/publisher under `runtime/`.

## Open item

The `manifest.yaml` follows the 6.3 manifest specification, which adds
`manifest_version`, `version`, `capabilities` and `profiles` relative to the
mrex-contracts v0.1.0 manifest schema. Full schema validation via
`mrex_contracts.validate_manifest()` should be enabled once the L0 schema update
listed in 6.3 section 4.1 lands.
