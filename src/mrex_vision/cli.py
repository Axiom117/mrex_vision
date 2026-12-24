"""Standalone command-line interface (runs without the microkernel)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from . import __version__

_PIPELINES = ("embryo", "tool_tip", "mechanism_pose", "auto_lock", "calibration")


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "vision.default.yaml"


def _cmd_info(_args: argparse.Namespace) -> int:
    print(f"mrex_vision {__version__}")
    print("plugin_id: execution.vision")
    print("pipelines: " + ", ".join(_PIPELINES))
    return 0


def _cmd_check_config(args: argparse.Namespace) -> int:
    from .config import ConfigError, load_config

    try:
        load_config(args.path)
    except ConfigError as exc:
        print(f"invalid: {exc}", file=sys.stderr)
        return 1
    print("ok")
    return 0


def _draw_overlay(
    image: Any,
    geometries: Sequence[Any],
    overlapping: Sequence[Any] = (),
) -> Any:
    import math

    import cv2
    import numpy as np

    canvas = image.copy()
    for geometry, color in [(g, (0, 255, 0)) for g in geometries] + [
        (g, (0, 0, 255)) for g in overlapping
    ]:
        angle = geometry.angle_rad
        ux, uy = math.cos(angle), math.sin(angle)
        vx, vy = -uy, ux
        half_l = geometry.length_px / 2.0
        half_w = geometry.width_px / 2.0
        cx, cy = geometry.center_px
        corners = [
            (cx + half_l * ux + half_w * vx, cy + half_l * uy + half_w * vy),
            (cx + half_l * ux - half_w * vx, cy + half_l * uy - half_w * vy),
            (cx - half_l * ux - half_w * vx, cy - half_l * uy - half_w * vy),
            (cx - half_l * ux + half_w * vx, cy - half_l * uy + half_w * vy),
        ]
        points = [(int(round(x)), int(round(y))) for x, y in corners]
        cv2.polylines(canvas, [np.array(points)], True, color, 2)
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), 4, color, -1)
        for gx, gy in geometry.grasp_points_px:
            cv2.circle(canvas, (int(round(gx)), int(round(gy))), 4, color, -1)
        cv2.putText(
            canvas,
            f"{geometry.confidence:.2f}",
            (int(round(cx)), int(round(cy)) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    return canvas


def _cmd_run_embryo(args: argparse.Namespace) -> int:
    from .backends.detection.yolo_obb import YoloObbDetector
    from .backends.sources import create_source
    from .config import ConfigError, expand_env, load_config_file, validate_config
    from .pipelines.embryo import detect_embryos_detailed

    config_path = Path(args.config) if args.config else _default_config_path()
    if args.frames < 0:
        print("--frames must be non-negative", file=sys.stderr)
        return 1
    video_path: Path | None = None
    if args.video:
        video_path = Path(args.video)
        if not video_path.is_file():
            print(f"video file not found: '{video_path}'", file=sys.stderr)
            return 1
    try:
        config: dict[str, Any] = load_config_file(config_path)
    except ConfigError as exc:
        print(f"invalid: {exc}", file=sys.stderr)
        return 1

    if video_path is not None:
        config["cameras"]["ccd"]["source"] = {"kind": "video_file", "path": str(video_path)}
    if args.weights:
        config["pipelines"]["embryo"]["detector"]["weights"] = str(args.weights)
    if args.conf is not None:
        config["pipelines"]["embryo"]["detector"]["conf"] = args.conf
    try:
        config = expand_env(config)
        validate_config(config)
    except ConfigError as exc:
        print(f"invalid: {exc}", file=sys.stderr)
        return 1

    detector_config = config["pipelines"]["embryo"]["detector"]
    try:
        source = create_source(config["cameras"]["ccd"]["source"])
    except NotImplementedError as exc:
        print(f"unsupported camera source: {exc}", file=sys.stderr)
        return 1
    try:
        detector = YoloObbDetector(
            detector_config["weights"],
            imgsz=args.imgsz,
            conf=float(detector_config.get("conf", 0.3)),
        )
    except (FileNotFoundError, OSError) as exc:
        print(f"cannot load model: {exc}", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    video_out = Path(args.video_out) if args.video_out else None
    if video_out is not None:
        video_out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_handle = open(args.jsonl, "w", encoding="utf-8") if args.jsonl else None
    video_writer: Any | None = None
    processed = 0
    try:
        try:
            source.open()
        except (FileNotFoundError, RuntimeError, OSError, NotImplementedError) as exc:
            print(f"cannot open camera source: {exc}", file=sys.stderr)
            return 1
        while True:
            if args.frames and processed >= args.frames:
                break
            try:
                frame = source.read()
            except TimeoutError as exc:
                print(f"camera frame timeout: {exc}", file=sys.stderr)
                return 1
            if frame is None:
                break
            processed += 1
            geometries, overlapping_geometries = detect_embryos_detailed(
                frame,
                detector,
                conf=float(detector_config.get("conf", 0.0)),
                ignored_labels=detector_config.get("ignored_labels", ()),
                reject_overlapping=bool(detector_config.get("reject_overlapping", False)),
                class_names=detector.class_names,
            )
            print(f"frame {frame.seq}: {len(geometries)} target(s)")
            for index, geometry in enumerate(geometries):
                print(
                    f"  [{index}] center=({geometry.center_px[0]:.1f}, {geometry.center_px[1]:.1f}) "
                    f"angle={geometry.angle_rad:.3f} length={geometry.length_px:.1f} "
                    f"width={geometry.width_px:.1f} conf={geometry.confidence:.2f}"
                )
            if jsonl_handle is not None:
                record = {
                    "seq": frame.seq,
                    "timestamp_ns": frame.timestamp_ns,
                    "targets": [asdict(geometry) for geometry in geometries],
                }
                jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if out_dir is not None or video_out is not None:
                import cv2

                overlay = _draw_overlay(frame.image, geometries, overlapping_geometries)
                if out_dir is not None:
                    cv2.imwrite(str(out_dir / f"{frame.seq:06d}.png"), overlay)
                if video_out is not None:
                    if video_writer is None:
                        codec = "MJPG" if video_out.suffix.lower() == ".avi" else "mp4v"
                        fps = float(getattr(source, "fps", 30.0) or 30.0)
                        if not fps > 0.0:
                            fps = 30.0
                        video_writer = cv2.VideoWriter(
                            str(video_out),
                            cv2.VideoWriter_fourcc(*codec),
                            fps,
                            (frame.width, frame.height),
                        )
                        if not video_writer.isOpened():
                            print(f"cannot open video writer for '{video_out}'", file=sys.stderr)
                            return 1
                    video_writer.write(overlay)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
    finally:
        source.close()
        if jsonl_handle is not None:
            jsonl_handle.close()
        if video_writer is not None:
            video_writer.release()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrex-vision",
        description="mrex_vision standalone tools",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    info = subparsers.add_parser("info", help="show module version and pipelines")
    info.set_defaults(handler=_cmd_info)

    check = subparsers.add_parser("check-config", help="validate a vision config file")
    check.add_argument("path")
    check.set_defaults(handler=_cmd_check_config)

    run = subparsers.add_parser("run", help="run a pipeline offline")
    run_sub = run.add_subparsers(dest="pipeline")
    embryo = run_sub.add_parser("embryo", help="run embryo OBB detection on a video file or camera")
    source_group = embryo.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--video", default=None, help="input video file (virtual camera source)")
    source_group.add_argument(
        "--camera",
        action="store_true",
        help="read frames from cameras.ccd.source in the config (e.g. kind: basler)",
    )
    embryo.add_argument("--config", default=None, help="vision config (default: configs/vision.default.yaml)")
    embryo.add_argument("--weights", default=None, help="override pipelines.embryo.detector.weights")
    embryo.add_argument("--conf", type=float, default=None, help="override detector confidence threshold")
    embryo.add_argument("--imgsz", type=int, default=1024, help="detector input size (default: 1024)")
    embryo.add_argument(
        "--frames",
        type=int,
        default=0,
        help="stop after N frames (default: 0: until EOF for --video, Ctrl-C for --camera)",
    )
    embryo.add_argument("--jsonl", default=None, help="write per-frame results as JSON Lines")
    embryo.add_argument("--out", default=None, help="write overlay PNGs to this directory")
    embryo.add_argument("--video-out", default=None, help="write an annotated playback video (.mp4 / .avi)")
    embryo.set_defaults(handler=_cmd_run_embryo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))
