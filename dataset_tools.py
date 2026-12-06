"""Dataset checks, perceptual duplicate grouping, and train/val/test split."""
from collections import Counter, defaultdict
from pathlib import Path
import random

import cv2
import numpy as np
import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict) or "names" not in config:
        raise ValueError("Dataset YAML must define the class names under 'names'.")
    return config


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def image_label_pairs(images_dir: str | Path, labels_dir: str | Path) -> list[tuple[Path, Path | None]]:
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    pairs = []
    for image in list_images(images_dir):
        relative_label = labels_dir / image.relative_to(images_dir).with_suffix(".txt")
        flat_label = labels_dir / f"{image.stem}.txt"
        label = relative_label if relative_label.exists() else flat_label if flat_label.exists() else None
        pairs.append((image, label))
    return pairs


def validate_labels(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_count: int,
) -> dict:
    pairs = image_label_pairs(images_dir, labels_dir)
    missing = []
    invalid = []
    unreadable = []
    distribution = Counter()
    for image, label in pairs:
        if cv2.imread(str(image)) is None:
            unreadable.append(str(image))
        if label is None:
            missing.append(str(image))
            continue
        for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split()
            try:
                if len(parts) != 5:
                    raise ValueError("expected class_id x_center y_center width height")
                class_id = int(float(parts[0]))
                values = [float(value) for value in parts[1:]]
                if class_id < 0 or class_id >= class_count:
                    raise ValueError("class id is outside data.yaml names")
                if not all(np.isfinite(values)) or any(value < 0 or value > 1 for value in values):
                    raise ValueError("box coordinates must be finite and normalized to [0, 1]")
                if values[2] <= 0 or values[3] <= 0:
                    raise ValueError("box width and height must be positive")
                distribution[class_id] += 1
            except (ValueError, OverflowError) as exc:
                invalid.append({"file": str(label), "line": line_number, "reason": str(exc)})
    return {
        "image_count": len(pairs),
        "missing_labels": missing,
        "invalid_labels": invalid,
        "unreadable_images": unreadable,
        "class_distribution": dict(distribution),
    }


def _perceptual_hash(path: Path) -> int | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    block = dct[:8, :8].flatten()[1:]
    median = float(np.median(block))
    value = 0
    for bit, coefficient in enumerate(block):
        if coefficient > median:
            value |= 1 << bit
    return value


def group_near_duplicates(images: list[Path], max_hamming_distance: int = 5) -> list[list[Path]]:
    """Group exact or perceptually similar images before assigning dataset splits."""
    hashes: dict[int, list[Path]] = defaultdict(list)
    for image in images:
        value = _perceptual_hash(image)
        if value is not None:
            hashes[value].append(image)
    values = list(hashes)
    parent = list(range(len(values)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    # At roughly 8,000 images this bounded 64-bit comparison is practical and
    # keeps all similar images in the same split.
    for i, left in enumerate(values):
        for j in range(i + 1, len(values)):
            if (left ^ values[j]).bit_count() <= max_hamming_distance:
                union(i, j)

    grouped: dict[int, list[Path]] = defaultdict(list)
    for index, value in enumerate(values):
        grouped[find(index)].extend(hashes[value])
    return list(grouped.values())


def split_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    output_dir: str | Path,
    ratios: tuple[float, float, float] = (0.7, 0.2, 0.1),
    seed: int = 42,
    max_hamming_distance: int = 5,
) -> dict:
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Train, validation, and test ratios must sum to 1.0.")
    images_dir = Path(images_dir)
    pairs = image_label_pairs(images_dir, labels_dir)
    if not pairs:
        raise ValueError("No supported images were found.")
    image_to_label = {image: label for image, label in pairs}
    groups = group_near_duplicates([image for image, _ in pairs], max_hamming_distance)
    rng = random.Random(seed)
    rng.shuffle(groups)
    target_counts = [len(pairs) * ratio for ratio in ratios]
    split_names = ("train", "val", "test")
    split_groups: dict[str, list[Path]] = {name: [] for name in split_names}
    counts = [0, 0, 0]
    for group in sorted(groups, key=len, reverse=True):
        available = [i for i in range(3) if counts[i] < target_counts[i]]
        chosen = min(available or range(3), key=lambda i: counts[i] / max(target_counts[i], 1))
        split_groups[split_names[chosen]].extend(group)
        counts[chosen] += len(group)

    output_dir = Path(output_dir)
    for split_name, split_images in split_groups.items():
        image_out = output_dir / split_name / "images"
        label_out = output_dir / split_name / "labels"
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for image in split_images:
            relative = image.relative_to(images_dir)
            label = image_to_label[image]
            image_destination = image_out / relative
            image_destination.parent.mkdir(parents=True, exist_ok=True)
            image_destination.write_bytes(image.read_bytes())
            if label:
                label_relative = relative.with_suffix(".txt")
                label_destination = label_out / label_relative
                label_destination.parent.mkdir(parents=True, exist_ok=True)
                label_destination.write_bytes(label.read_bytes())
    return {
        "groups": len(groups),
        "splits": {name: len(items) for name, items in split_groups.items()},
        "output_dir": str(output_dir.resolve()),
    }


def write_yolo_config(
    output_path: str | Path,
    dataset_root: str | Path,
    class_names: list[str],
) -> Path:
    output_path = Path(output_path)
    dataset_root = Path(dataset_root).resolve()
    payload = {
        "path": str(dataset_root),
        "train": "processed/train/images",
        "val": "processed/val/images",
        "test": "processed/test/images",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False, allow_unicode=True)
    return output_path
