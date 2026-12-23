"""Export reviewed X-AnyLabeling JSON annotations to a YOLO-OBB dataset split.

Reads ``training/datasets/raw_data`` (image + same-name ``.json``) and writes:

    training/datasets/embryo_obb/
        images/{train,val}/<stem>.<ext>
        labels/{train,val}/<stem>.txt   # class x1 y1 x2 y2 x3 y3 x4 y4 (normalized)
        dataset_split.json

Class ids follow ``training/embryo_obb/classes.txt``. Boxes extending past the
image frame are clipped to the image bounds so all label coordinates stay in
``[0, 1]`` as required by Ultralytics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO / "training/datasets/raw_data"
DEFAULT_OUT_DIR = REPO / "training/datasets/embryo_obb"
DEFAULT_CLASSES = REPO / "training/embryo_obb/classes.txt"
IMAGE_SUFFIXES = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


def load_classes(path: Path) -> dict[str, int]:
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"no class names found in {path}")
    return {name: idx for idx, name in enumerate(names)}


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def polygon_area(points: list[list[float]]) -> float:
    return abs(
        sum(points[i][0] * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points)))
        / 2.0
    )


def clip_points(points: list[list[float]], width: int, height: int) -> list[list[float]]:
    return [
        [min(max(float(x), 0.0), float(width)), min(max(float(y), 0.0), float(height))]
        for x, y in points
    ]


def export_labels(
    annotation_path: Path,
    width: int,
    height: int,
    class_ids: dict[str, int],
    min_visible_fraction: float,
) -> tuple[list[str], int, int]:
    doc = json.loads(annotation_path.read_text(encoding="utf-8"))
    lines: list[str] = []
    clipped = 0
    dropped = 0
    for shape in doc.get("shapes", []):
        label = shape.get("label")
        if label not in class_ids:
            raise ValueError(f"{annotation_path.name}: unknown label {label!r}")
        points = shape.get("points", [])
        if shape.get("shape_type") != "rotation" or len(points) != 4:
            raise ValueError(
                f"{annotation_path.name}: expected a 4-point rotation shape, "
                f"got shape_type={shape.get('shape_type')!r} with {len(points)} points"
            )
        original_area = polygon_area(points)
        clipped_points = clip_points(points, width, height)
        visible_area = polygon_area(clipped_points)
        if original_area > 0 and visible_area < original_area:
            clipped += 1
        if original_area <= 0 or visible_area < min_visible_fraction * original_area or visible_area <= 0:
            dropped += 1
            continue
        coords = []
        for x, y in clipped_points:
            coords.append(min(max(x / width, 0.0), 1.0))
            coords.append(min(max(y / height, 0.0), 1.0))
        lines.append(f"{class_ids[label]} " + " ".join(f"{v:.6f}" for v in coords))
    return lines, clipped, dropped


def validate_split(out_dir: Path, class_count: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in ("train", "val"):
        label_dir = out_dir / "labels" / split
        image_dir = out_dir / "images" / split
        n_boxes = 0
        for label_path in sorted(label_dir.glob("*.txt")):
            if not (image_dir / label_path.stem).exists() and not any(
                (image_dir / f"{label_path.stem}{suffix}").exists() for suffix in IMAGE_SUFFIXES
            ):
                raise ValueError(f"missing image for label {label_path}")
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                parts = line.split()
                if len(parts) != 9:
                    raise ValueError(f"{label_path}:{line_no}: expected 9 columns, got {len(parts)}")
                cls_id = int(parts[0])
                if not 0 <= cls_id < class_count:
                    raise ValueError(f"{label_path}:{line_no}: class {cls_id} out of range")
                values = [float(v) for v in parts[1:]]
                if any(v < 0.0 or v > 1.0 for v in values):
                    raise ValueError(f"{label_path}:{line_no}: coordinates outside [0, 1]")
                n_boxes += 1
        counts[split] = n_boxes
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-visible-fraction", type=float, default=0.2)
    args = parser.parse_args()

    class_ids = load_classes(args.classes)
    image_paths = sorted(
        p for p in args.raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(image_paths) < 2:
        raise SystemExit(f"need at least 2 images for a train/val split, found {len(image_paths)} in {args.raw_dir}")

    items: list[tuple[str, Path, list[str], int, int]] = []
    seen_hashes: dict[str, Path] = {}
    label_counts: Counter[str] = Counter()
    for image_path in image_paths:
        annotation_path = image_path.with_suffix(".json")
        if not annotation_path.exists():
            raise SystemExit(f"missing annotation for {image_path.name}: {annotation_path}")
        digest = md5_file(image_path)
        if digest in seen_hashes:
            print(f"skip duplicate image {image_path.name} (same content as {seen_hashes[digest].name})")
            continue
        seen_hashes[digest] = image_path

        doc = json.loads(annotation_path.read_text(encoding="utf-8"))
        width, height = int(doc["imageWidth"]), int(doc["imageHeight"])
        lines, clipped, dropped = export_labels(
            annotation_path, width, height, class_ids, args.min_visible_fraction
        )
        for shape in doc.get("shapes", []):
            if shape.get("label") in class_ids:
                label_counts[shape["label"]] += 1
        if not lines:
            raise SystemExit(f"{annotation_path.name}: no usable shapes after clipping")
        items.append((image_path.stem, image_path, lines, clipped, dropped))

    rng = random.Random(args.seed)
    stems = [item[0] for item in items]
    rng.shuffle(stems)
    n_train = max(1, min(len(items) - 1, int(round(len(items) * args.train_ratio))))
    train_set = set(stems[:n_train])
    split_items = {"train": [], "val": []}
    for item in items:
        split = "train" if item[0] in train_set else "val"
        split_items[split].append(item)

    for sub in ("images", "labels"):
        target = args.out_dir / sub
        if target.exists():
            shutil.rmtree(target)
    for split in ("train", "val"):
        (args.out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_clipped = 0
    total_dropped = 0
    split_log: dict[str, list[str]] = {"train": [], "val": []}
    for split in ("train", "val"):
        for stem, image_path, lines, clipped, dropped in sorted(split_items[split]):
            shutil.copy2(image_path, args.out_dir / "images" / split / image_path.name)
            (args.out_dir / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            split_log[split].append(stem)
            total_clipped += clipped
            total_dropped += dropped

    split_doc = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "classes": class_ids,
        "train": sorted(split_log["train"]),
        "val": sorted(split_log["val"]),
        "source_label_counts": dict(label_counts),
    }
    (args.out_dir / "dataset_split.json").write_text(
        json.dumps(split_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    counts = validate_split(args.out_dir, len(class_ids))
    print(
        f"exported {len(items)} images ({len(split_items['train'])} train / "
        f"{len(split_items['val'])} val), {sum(counts.values())} boxes; "
        f"clipped {total_clipped}, dropped {total_dropped} -> {args.out_dir}"
    )
    print(f"boxes per split: {counts}; labels: {dict(label_counts)}")


if __name__ == "__main__":
    main()
