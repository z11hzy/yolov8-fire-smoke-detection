from __future__ import annotations

import argparse
import io
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parent
DATASET_ID = "Hajorda/flameye-wildfire-detection"
ROWS_API = "https://datasets-server.huggingface.co/rows"
CLASS_TO_ID = {"smoke": 0, "fire": 1}
SPLIT_DIR = {"train": "train", "validation": "val", "test": "test"}
DEFAULT_TARGETS = {
    "train": {"fire_only": 8, "smoke_only": 8, "both": 8, "none": 8},
    "validation": {"fire_only": 3, "smoke_only": 3, "both": 3, "none": 3},
    "test": {"fire_only": 6, "smoke_only": 6, "both": 6, "none": 6},
}
LARGE_TARGETS = {
    "train": {"fire_only": 300, "smoke_only": 300, "both": 300, "none": 300},
    "validation": {"fire_only": 60, "smoke_only": 60, "both": 60, "none": 60},
    "test": {"fire_only": 50, "smoke_only": 50, "both": 50, "none": 50},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a balanced toy fire/smoke YOLO dataset.")
    parser.add_argument("--profile", choices=("mini", "large"), default="mini")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-scan", type=int, default=12000)
    parser.add_argument("--force", action="store_true", help="Replace an existing manifest.")
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Reuse complete split folders and reconstruct their manifest entries.",
    )
    return parser.parse_args()


def row_category(row: dict) -> str:
    has_fire = bool(row.get("has_fire"))
    has_smoke = bool(row.get("has_smoke"))
    if has_fire and has_smoke:
        return "both"
    if has_fire:
        return "fire_only"
    if has_smoke:
        return "smoke_only"
    return "none"


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.")
    return cleaned[:90] or "sample"


def get_rows(session: requests.Session, split: str, offset: int, length: int) -> dict:
    params = {
        "dataset": DATASET_ID,
        "config": "default",
        "split": split,
        "offset": offset,
        "length": length,
    }
    for attempt in range(4):
        try:
            response = session.get(ROWS_API, params=params, timeout=60)
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", 15 * (2**attempt)))
                print(f"Rate limited at {split}/{offset}; waiting {retry_after}s")
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Unreachable")


def reconstruct_existing_split(
    output: Path, api_split: str, local_split: str, expected_count: int
) -> list[dict] | None:
    image_dir = output / "images" / local_split
    label_dir = output / "labels" / local_split
    images = sorted(image_dir.glob("*.jpg"))
    if len(images) != expected_count:
        return None
    id_to_class = {value: key for key, value in CLASS_TO_ID.items()}
    reconstructed: list[dict] = []
    pattern = re.compile(r"^\d+_(fire_only|smoke_only|both|none)_(.+)$")
    for image_path in images:
        match = pattern.match(image_path.stem)
        if not match:
            return None
        category, image_id = match.groups()
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            return None
        annotations: list[dict] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            values = line.split()
            if len(values) != 5:
                raise ValueError(f"Invalid label line in {label_path}: {line}")
            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])
            annotations.append(
                {
                    "class_id": class_id,
                    "class_name": id_to_class[class_id],
                    "x_center": x_center,
                    "y_center": y_center,
                    "width": width,
                    "height": height,
                }
            )
        with Image.open(image_path) as image:
            width, height = image.size
        source = image_id.split("_", 1)[0]
        reconstructed.append(
            {
                "dataset": DATASET_ID,
                "api_split": api_split,
                "split": local_split,
                "category": category,
                "source": source,
                "image_id": image_id,
                "image_path": image_path.relative_to(output).as_posix(),
                "label_path": label_path.relative_to(output).as_posix(),
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )
    return reconstructed


def collect_candidates(
    session: requests.Session,
    split: str,
    targets: dict[str, int],
    batch_size: int,
    max_scan: int,
) -> dict[str, list[dict]]:
    candidates: dict[str, list[dict]] = defaultdict(list)
    offset = 0
    total = max_scan
    desired_pool = dict(targets)

    while offset < min(total, max_scan):
        payload = get_rows(session, split, offset, batch_size)
        total = int(payload.get("num_rows_total", total))
        rows = payload.get("rows", [])
        if not rows:
            break
        for wrapped in rows:
            row = wrapped.get("row", {})
            category = row_category(row)
            image = row.get("image") or {}
            if image.get("src") and len(candidates[category]) < desired_pool[category]:
                candidates[category].append(row)
        counts = {key: len(candidates[key]) for key in targets}
        print(f"{split}: scanned {offset + len(rows)} rows; candidate counts={counts}")
        if all(counts[key] >= desired_pool[key] for key in targets):
            break
        offset += len(rows)

    missing = [key for key, count in targets.items() if len(candidates[key]) < count]
    if missing:
        raise RuntimeError(f"Not enough {split} candidates for categories: {missing}")
    return candidates


def choose_diverse(candidates: list[dict], count: int) -> list[dict]:
    # Prefer non-D-Fire sources to reduce overlap with the upstream D-Fire-trained model,
    # then round-robin by source for background diversity.
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        groups[str(row.get("source", "unknown"))].append(row)
    sources = sorted(groups, key=lambda source: (source.lower() == "dfire", source.lower()))
    selected: list[dict] = []
    while len(selected) < count:
        progressed = False
        for source in sources:
            if groups[source] and len(selected) < count:
                selected.append(groups[source].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


def download_image(session: requests.Session, url: str) -> Image.Image:
    for attempt in range(4):
        try:
            response = session.get(url, timeout=90)
            response.raise_for_status()
            return Image.open(io.BytesIO(response.content)).convert("RGB")
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Unreachable")


def write_yolo_label(path: Path, annotations: list[dict]) -> None:
    lines: list[str] = []
    for annotation in annotations:
        class_name = str(annotation.get("class_name", "")).lower()
        if class_name not in CLASS_TO_ID:
            continue
        values = [
            float(annotation["x_center"]),
            float(annotation["y_center"]),
            float(annotation["width"]),
            float(annotation["height"]),
        ]
        if not all(0.0 <= value <= 1.0 for value in values):
            raise ValueError(f"Invalid normalized YOLO box in {path}: {values}")
        lines.append(f"{CLASS_TO_ID[class_name]} " + " ".join(f"{value:.6f}" for value in values))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.output is None:
        directory = "flameye_large" if args.profile == "large" else "flameye_mini"
        args.output = ROOT / "experiment_data" / directory
    output = args.output.resolve()
    targets_by_split = LARGE_TARGETS if args.profile == "large" else DEFAULT_TARGETS
    manifest_path = output / "manifest.jsonl"
    if manifest_path.exists() and not args.force:
        print(f"Dataset already prepared: {output}")
        print(f"Use --force only if you intentionally want to rebuild it.")
        return

    for split_dir in SPLIT_DIR.values():
        (output / "images" / split_dir).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split_dir).mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "fire-smoke-toy-experiment/1.0"})
    manifest: list[dict] = []

    for api_split, targets in targets_by_split.items():
        local_split = SPLIT_DIR[api_split]
        if args.resume_existing:
            existing = reconstruct_existing_split(
                output, api_split, local_split, sum(targets.values())
            )
            if existing is not None:
                manifest.extend(existing)
                print(f"{api_split}: reused {len(existing)} existing images and labels")
                continue
        candidates = collect_candidates(
            session, api_split, targets, args.batch_size, args.max_scan
        )
        sample_index = 0
        for category, count in targets.items():
            for row in choose_diverse(candidates[category], count):
                image_id = safe_name(str(row.get("image_id", f"sample_{sample_index}")))
                filename = f"{sample_index:03d}_{category}_{image_id}.jpg"
                image_path = output / "images" / local_split / filename
                label_path = output / "labels" / local_split / f"{Path(filename).stem}.txt"
                image = download_image(session, row["image"]["src"])
                image.save(image_path, format="JPEG", quality=92)
                annotations = row.get("annotations") or []
                write_yolo_label(label_path, annotations)
                manifest.append(
                    {
                        "dataset": DATASET_ID,
                        "api_split": api_split,
                        "split": local_split,
                        "category": category,
                        "source": row.get("source", "unknown"),
                        "image_id": row.get("image_id"),
                        "image_path": image_path.relative_to(output).as_posix(),
                        "label_path": label_path.relative_to(output).as_posix(),
                        "width": image.width,
                        "height": image.height,
                        "annotations": annotations,
                    }
                )
                sample_index += 1
                split_total = sum(targets.values())
                if sample_index % 25 == 0 or sample_index == split_total:
                    print(f"{api_split}: downloaded {sample_index}/{split_total} images")

    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in manifest),
        encoding="utf-8",
    )
    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "smoke", 1: "fire"},
    }
    (output / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    split_counts = Counter(item["split"] for item in manifest)
    category_counts = Counter((item["split"], item["category"]) for item in manifest)
    source_counts = Counter(item["source"] for item in manifest)
    summary = {
        "dataset": DATASET_ID,
        "dataset_url": f"https://huggingface.co/datasets/{DATASET_ID}",
        "license": "CC BY 4.0 (as declared by the dataset card)",
        "class_mapping": CLASS_TO_ID,
        "split_counts": dict(split_counts),
        "category_counts": {f"{k[0]}/{k[1]}": v for k, v in category_counts.items()},
        "source_counts": dict(source_counts),
        "selection_note": "Balanced toy subset; non-D-Fire sources are preferred when available.",
        "profile": args.profile,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Prepared YOLO dataset: {output}")


if __name__ == "__main__":
    main()
