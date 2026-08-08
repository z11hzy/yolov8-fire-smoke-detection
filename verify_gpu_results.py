from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo_config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import cv2
from PIL import Image
from ultralytics import YOLO


def csv_rows(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None or frames <= 0 or fps <= 0:
        raise RuntimeError(f"Invalid video: {path}")
    return {"frames": frames, "fps": fps, "width": width, "height": height}


def main() -> None:
    output = ROOT / "experiment_results" / "gpu_long_20260808"
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise RuntimeError(f"Experiment status is {status['state']!r}")

    annotated = sorted((output / "annotated_test").glob("*.jpg"))
    if len(annotated) != 200:
        raise RuntimeError(f"Expected 200 annotated images, found {len(annotated)}")
    for path in annotated:
        with Image.open(path) as image:
            image.verify()

    weights = {
        "baseline": ROOT / "models" / "best.pt",
        "standard": output / "training" / "standard" / "weights" / "best.pt",
        "optimized": output / "training" / "optimized" / "weights" / "best.pt",
    }
    weight_info = {}
    for label, path in weights.items():
        model = YOLO(str(path))
        if set(model.names.values()) != {"fire", "smoke"}:
            raise RuntimeError(f"Unexpected classes in {path}: {model.names}")
        weight_info[label] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "classes": model.names,
        }

    result = {
        "status": "verified",
        "elapsed_hours": summary["elapsed_hours"],
        "dataset_split_counts": summary["dataset"]["split_counts"],
        "csv_rows": {
            "standard_epochs": csv_rows(output / "training" / "standard" / "results.csv"),
            "optimized_epochs": csv_rows(output / "training" / "optimized" / "results.csv"),
            "threshold_sweep": csv_rows(output / "threshold_sweep.csv"),
            "test_predictions": csv_rows(output / "test_predictions.csv"),
            "events": csv_rows(output / "video_demo" / "events.csv"),
        },
        "annotated_test_images": len(annotated),
        "alert_screenshots": len(list((output / "video_demo" / "alerts").glob("*.jpg"))),
        "videos": {
            "input": verify_video(output / "video_demo" / "synthetic_input.mp4"),
            "annotated": verify_video(output / "video_demo" / "annotated_output.mp4"),
        },
        "weights": weight_info,
        "required_reports": {
            name: (output / name).stat().st_size
            for name in (
                "GPU_EXPERIMENT_REPORT_CN.md",
                "RESUME_GPU_PROJECT_EXPERIENCE_CN.md",
                "summary.json",
                "training_curves.png",
                "threshold_heatmaps.png",
                "model_comparison.png",
            )
        },
    }
    target = output / "verification.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
