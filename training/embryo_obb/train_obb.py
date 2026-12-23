"""Train the embryo YOLOv8-OBB detector.

Run from any directory:

    uv run python training/embryo_obb/train_obb.py
    uv run python training/embryo_obb/train_obb.py --epochs 50 --device cpu
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO / "training/embryo_obb/dataset.yaml"
DEFAULT_MODEL = REPO / "training/weights/yolov8n-obb.pt"
DEFAULT_PROJECT = REPO / "training/embryo_obb/runs"
DEFAULT_OUT_WEIGHTS = REPO / "training/weights/embryo_obb.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the embryo YOLOv8-OBB model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="OBB dataset yaml")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="pretrained OBB weights or model name (downloaded if missing)",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--device",
        default=None,
        help="Ultralytics device string (default: mps if available, else cpu)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default="embryo_obb_v1")
    parser.add_argument(
        "--out-weights",
        default=str(DEFAULT_OUT_WEIGHTS),
        help="copy best.pt to this path after training; pass an empty string to skip",
    )
    return parser.parse_args()


def resolve_dataset_yaml(data_yaml: Path, work_dir: Path) -> Path:
    """Write a copy of the dataset yaml with an absolute `path`.

    Ultralytics resolves a relative ``path`` against its global ``datasets_dir``
    setting (``/opt/homebrew/datasets`` on this machine), not against the yaml
    file, so the canonical relative path is resolved here first.
    """
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", "."))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    data["path"] = str(root)
    work_dir.mkdir(parents=True, exist_ok=True)
    resolved = work_dir / "dataset.resolved.yaml"
    resolved.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return resolved


def default_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    project = args.project.resolve()
    resolved_data = resolve_dataset_yaml(data_yaml, project)
    device = args.device or default_device()
    print(f"training device: {device}")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(resolved_data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        amp=False,
        workers=args.workers,
        freeze=args.freeze,
        seed=args.seed,
        project=str(project),
        name=args.name,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=180.0,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    best = Path(model.trainer.best)
    print(f"best weights: {best}")
    if args.out_weights and best.exists():
        out_weights = Path(args.out_weights)
        out_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, out_weights)
        print(f"copied best weights to {out_weights}")


if __name__ == "__main__":
    main()
