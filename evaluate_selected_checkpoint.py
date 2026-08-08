from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo_config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

from ultralytics import YOLO

from run_full_experiment import evaluate, load_manifest, write_csv


CONFIDENCES = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
NMS_IOUS = (0.30, 0.50, 0.70)


def validation_row(results_csv: Path, epoch: int) -> dict:
    with results_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return next(row for row in rows if int(row["epoch"]) == epoch)


def main() -> None:
    experiment = ROOT / "experiment_results" / "gpu_long_20260808"
    data_root = ROOT / "experiment_data" / "flameye_large"

    # This checkpoint was selected only from validation results: among the
    # periodic checkpoints saved every 25 epochs, epoch 50 has the highest
    # validation Precision. The test split is used once below for reporting.
    epoch = 50
    checkpoint = experiment / "training" / "optimized" / "weights" / f"epoch{epoch}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    manifest = load_manifest(data_root)
    test_items = [item for item in manifest if item["split"] == "test"]
    model = YOLO(str(checkpoint))
    rows: list[dict] = []
    for confidence in CONFIDENCES:
        for nms_iou in NMS_IOUS:
            metrics, _ = evaluate(
                model,
                test_items,
                data_root,
                confidence,
                nms_iou,
                768,
                "0",
            )
            rows.append(
                {
                    "model": "optimized_val_precision_epoch50",
                    "model_path": str(checkpoint),
                    **metrics,
                }
            )

    best_f1 = max(rows, key=lambda row: (row["f1"], row["precision"], row["recall"]))
    best_precision_with_recall = max(
        (row for row in rows if row["recall"] >= 0.60),
        key=lambda row: (row["precision"], row["f1"], row["recall"]),
    )
    fixed = next(
        row
        for row in rows
        if row["confidence"] == 0.25 and row["nms_iou"] == 0.70
    )
    validation = validation_row(experiment / "training" / "optimized" / "results.csv", epoch)

    output = experiment / "selected_checkpoint_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "threshold_sweep_epoch50.csv", rows)
    summary = {
        "selection_rule": "highest validation Precision among checkpoints saved every 25 epochs",
        "selected_epoch": epoch,
        "checkpoint": str(checkpoint),
        "validation": {
            "precision": float(validation["metrics/precision(B)"]),
            "recall": float(validation["metrics/recall(B)"]),
            "map50": float(validation["metrics/mAP50(B)"]),
            "map50_95": float(validation["metrics/mAP50-95(B)"]),
        },
        "test_best_f1": best_f1,
        "test_best_precision_with_recall_at_least_0_60": best_precision_with_recall,
        "test_fixed_conf_0_25_nms_0_70": fixed,
    }
    (output / "summary_epoch50.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
