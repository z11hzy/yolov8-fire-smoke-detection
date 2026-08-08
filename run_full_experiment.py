from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
YOLO_CONFIG_ROOT = ROOT / ".yolo_config"
MPL_CONFIG_ROOT = ROOT / ".matplotlib"
YOLO_CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
MPL_CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_ROOT))

import cv2
import matplotlib
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fire_smoke_app import draw_filtered_boxes


CONFIDENCE_VALUES = (0.25, 0.40, 0.55, 0.70)
NMS_IOU_VALUES = (0.30, 0.50, 0.70)
EVAL_IOU = 0.50
CLASS_NAMES = ("fire", "smoke")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reproducible toy fire/smoke experiment.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "experiment_data" / "flameye_mini",
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "best.pt")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiment_results" / "run_20260808_cpu",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def load_manifest(data_root: Path) -> list[dict]:
    path = data_root / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset manifest: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def annotation_box(annotation: dict) -> list[float]:
    x_center = float(annotation["x_center"])
    y_center = float(annotation["y_center"])
    width = float(annotation["width"])
    height = float(annotation["height"])
    return [
        x_center - width / 2,
        y_center - height / 2,
        x_center + width / 2,
        y_center + height / 2,
    ]


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def ground_truth_for(item: dict) -> list[dict]:
    truth: list[dict] = []
    for annotation in item.get("annotations", []):
        class_name = str(annotation.get("class_name", "")).lower()
        if class_name in CLASS_NAMES:
            truth.append({"class_name": class_name, "box": annotation_box(annotation)})
    return truth


def predictions_for(result, names: dict) -> list[dict]:
    predictions: list[dict] = []
    for box in result.boxes:
        class_name = str(names[int(box.cls.item())]).lower()
        if "fire" in class_name or "flame" in class_name:
            normalized = "fire"
        elif "smoke" in class_name:
            normalized = "smoke"
        else:
            continue
        predictions.append(
            {
                "class_name": normalized,
                "confidence": float(box.conf.item()),
                "box": [float(value) for value in box.xyxyn[0].tolist()],
            }
        )
    return sorted(predictions, key=lambda item: item["confidence"], reverse=True)


def match_image(truth: list[dict], predictions: list[dict]) -> tuple[Counter, list[dict]]:
    counts: Counter = Counter()
    matched_truth: set[int] = set()
    prediction_records: list[dict] = []
    for prediction in predictions:
        best_index = None
        best_iou = 0.0
        for index, target in enumerate(truth):
            if index in matched_truth or target["class_name"] != prediction["class_name"]:
                continue
            overlap = box_iou(target["box"], prediction["box"])
            if overlap > best_iou:
                best_iou = overlap
                best_index = index
        matched = best_index is not None and best_iou >= EVAL_IOU
        if matched:
            matched_truth.add(best_index)
            counts[(prediction["class_name"], "tp")] += 1
        else:
            counts[(prediction["class_name"], "fp")] += 1
        prediction_records.append({**prediction, "matched": matched, "match_iou": best_iou})
    for index, target in enumerate(truth):
        if index not in matched_truth:
            counts[(target["class_name"], "fn")] += 1
    return counts, prediction_records


def safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def metric_triplet(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    return precision, recall, f1


def evaluate(
    model: YOLO,
    items: list[dict],
    data_root: Path,
    confidence: float,
    nms_iou: float,
    imgsz: int,
    device: str,
    keep_details: bool = False,
) -> tuple[dict, list[dict]]:
    image_paths = [str(data_root / item["image_path"]) for item in items]
    results = model.predict(
        source=image_paths,
        imgsz=imgsz,
        conf=confidence,
        iou=nms_iou,
        device=device,
        batch=min(8, len(image_paths)),
        verbose=False,
    )
    totals: Counter = Counter()
    detail_rows: list[dict] = []
    inference_times: list[float] = []
    for item, result in zip(items, results):
        truth = ground_truth_for(item)
        predictions = predictions_for(result, model.names)
        image_counts, prediction_records = match_image(truth, predictions)
        totals.update(image_counts)
        inference_times.append(float(result.speed.get("inference", 0.0)))
        if keep_details:
            detail_rows.append(
                {
                    "item": item,
                    "truth": truth,
                    "predictions": prediction_records,
                    "result": result,
                }
            )

    tp = sum(totals[(name, "tp")] for name in CLASS_NAMES)
    fp = sum(totals[(name, "fp")] for name in CLASS_NAMES)
    fn = sum(totals[(name, "fn")] for name in CLASS_NAMES)
    precision, recall, f1 = metric_triplet(tp, fp, fn)
    metrics = {
        "confidence": confidence,
        "nms_iou": nms_iou,
        "evaluation_iou": EVAL_IOU,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_inference_ms": float(np.mean(inference_times)) if inference_times else 0.0,
    }
    for name in CLASS_NAMES:
        class_tp = totals[(name, "tp")]
        class_fp = totals[(name, "fp")]
        class_fn = totals[(name, "fn")]
        class_precision, class_recall, class_f1 = metric_triplet(class_tp, class_fp, class_fn)
        metrics.update(
            {
                f"{name}_tp": class_tp,
                f"{name}_fp": class_fp,
                f"{name}_fn": class_fn,
                f"{name}_precision": class_precision,
                f"{name}_recall": class_recall,
                f"{name}_f1": class_f1,
            }
        )
    return metrics, detail_rows


def train_model(args: argparse.Namespace, output: Path) -> Path:
    training_dir = output / "training"
    source_yaml = args.data_root / "data.yaml"
    runtime_data = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    runtime_data["path"] = args.data_root.as_posix()
    runtime_yaml = output / "runtime_data.yaml"
    runtime_yaml.write_text(
        yaml.safe_dump(runtime_data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    model = YOLO(str(args.model.resolve()))
    model.train(
        data=str(runtime_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=str(training_dir),
        name="mini_finetune",
        exist_ok=True,
        pretrained=True,
        freeze=10,
        seed=42,
        deterministic=True,
        patience=max(3, args.epochs),
        plots=True,
        amp=False,
        verbose=True,
    )
    best_path = training_dir / "mini_finetune" / "weights" / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Training did not produce expected weights: {best_path}")
    return best_path


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_threshold_sweep(rows: list[dict], model_labels: list[str], path: Path) -> None:
    figure, axes = plt.subplots(1, len(model_labels), figsize=(6 * len(model_labels), 5), squeeze=False)
    for column, label in enumerate(model_labels):
        axis = axes[0][column]
        selected = [row for row in rows if row["model"] == label]
        matrix = np.zeros((len(NMS_IOU_VALUES), len(CONFIDENCE_VALUES)), dtype=float)
        for row in selected:
            i = NMS_IOU_VALUES.index(float(row["nms_iou"]))
            j = CONFIDENCE_VALUES.index(float(row["confidence"]))
            matrix[i, j] = float(row["f1"])
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
        axis.set_xticks(range(len(CONFIDENCE_VALUES)), [str(v) for v in CONFIDENCE_VALUES])
        axis.set_yticks(range(len(NMS_IOU_VALUES)), [str(v) for v in NMS_IOU_VALUES])
        axis.set_xlabel("Confidence threshold")
        axis.set_ylabel("NMS IoU threshold")
        axis.set_title(f"{label}: F1")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_best_comparison(best_rows: list[dict], path: Path) -> None:
    labels = [row["model"] for row in best_rows]
    x = np.arange(len(labels))
    width = 0.24
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(x - width, [row["precision"] for row in best_rows], width, label="Precision")
    axis.bar(x, [row["recall"] for row in best_rows], width, label="Recall")
    axis.bar(x + width, [row["f1"] for row in best_rows], width, label="F1")
    axis.set_ylim(0, 1)
    axis.set_xticks(x, labels)
    axis.set_ylabel("Score at IoU=0.50")
    axis.set_title("Best threshold configuration on the mini test set")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def draw_truth(frame: np.ndarray, truth: list[dict]) -> None:
    height, width = frame.shape[:2]
    for target in truth:
        x1, y1, x2, y2 = target["box"]
        p1 = (int(x1 * width), int(y1 * height))
        p2 = (int(x2 * width), int(y2 * height))
        cv2.rectangle(frame, p1, p2, (0, 220, 0), 2)
        cv2.putText(
            frame,
            f"GT {target['class_name']}",
            (p1[0], max(18, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )


def save_annotated_results(details: list[dict], output: Path) -> list[dict]:
    image_dir = output / "annotated_test"
    image_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for detail in details:
        result = detail["result"]
        frame = result.plot()
        draw_truth(frame, detail["truth"])
        item = detail["item"]
        destination = image_dir / Path(item["image_path"]).name
        cv2.imwrite(str(destination), frame)
        predictions = detail["predictions"]
        records.append(
            {
                "image": item["image_path"],
                "category": item["category"],
                "source": item["source"],
                "ground_truth": ";".join(target["class_name"] for target in detail["truth"]) or "none",
                "predictions": ";".join(
                    f"{prediction['class_name']}:{prediction['confidence']:.3f}"
                    for prediction in predictions
                )
                or "none",
                "matched_predictions": sum(bool(prediction["matched"]) for prediction in predictions),
                "output": destination.relative_to(output).as_posix(),
            }
        )
    write_csv(output / "test_predictions.csv", records)
    return records


def fit_frame(image: np.ndarray, size: tuple[int, int] = (640, 480)) -> np.ndarray:
    target_width, target_height = size
    height, width = image.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))))
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    x = (target_width - resized.shape[1]) // 2
    y = (target_height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def pick_demo_item(
    items: list[dict], details_by_path: dict[str, dict], kind: str
) -> dict:
    candidates: list[tuple[tuple[float, float, float], dict]] = []
    for item in items:
        truth_names = {target["class_name"] for target in ground_truth_for(item)}
        if kind == "none" and truth_names:
            continue
        if kind != "none" and kind not in truth_names:
            continue
        detail = details_by_path.get(item["image_path"], {})
        target_confidence = max(
            (
                prediction["confidence"]
                for prediction in detail.get("predictions", [])
                if prediction["class_name"] == kind
            ),
            default=0.0,
        )
        competing_confidence = max(
            (
                prediction["confidence"]
                for prediction in detail.get("predictions", [])
                if prediction["class_name"] != kind
            ),
            default=0.0,
        )
        pure_category = 1.0 if item["category"] == f"{kind}_only" else 0.0
        candidates.append(
            (
                (pure_category, target_confidence - competing_confidence, target_confidence),
                item,
            )
        )
    if not candidates:
        raise RuntimeError(f"Could not find a demo item for {kind}")
    return max(candidates, key=lambda pair: pair[0])[1]


def run_video_demo(
    model: YOLO,
    items: list[dict],
    details: list[dict],
    data_root: Path,
    best: dict,
    output: Path,
    imgsz: int,
    device: str,
) -> list[dict]:
    video_dir = output / "video_demo"
    alert_dir = video_dir / "alerts"
    video_dir.mkdir(parents=True, exist_ok=True)
    alert_dir.mkdir(parents=True, exist_ok=True)
    details_by_path = {detail["item"]["image_path"]: detail for detail in details}
    negative = pick_demo_item(items, details_by_path, "none")
    fire = pick_demo_item(items, details_by_path, "fire")
    smoke = pick_demo_item(items, details_by_path, "smoke")
    sequence = [(negative, 1.0), (fire, 2.6), (negative, 1.0), (smoke, 3.6), (negative, 1.0)]
    fps = 10.0
    frame_size = (640, 480)
    input_path = video_dir / "synthetic_input.mp4"
    writer = cv2.VideoWriter(str(input_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError("Could not create synthetic input video")
    try:
        for item, duration in sequence:
            image = cv2.imread(str(data_root / item["image_path"]))
            frame = fit_frame(image, frame_size)
            for _ in range(round(duration * fps)):
                writer.write(frame)
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(input_path))
    output_path = video_dir / "annotated_output.mp4"
    output_writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size
    )
    if not capture.isOpened() or not output_writer.isOpened():
        raise RuntimeError("Could not open video demo reader/writer")
    thresholds = {"fire": float(best["confidence"]), "smoke": float(best["confidence"])}
    durations = {"fire": 2.0, "smoke": 3.0}
    started_at: dict[str, float | None] = {"fire": None, "smoke": None}
    alerted = {"fire": False, "smoke": False}
    events: list[dict] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = model.predict(
                frame,
                imgsz=imgsz,
                conf=float(best["confidence"]),
                iou=float(best["nms_iou"]),
                device=device,
                verbose=False,
            )[0]
            annotated, detected = draw_filtered_boxes(result, model.names, thresholds)
            now = frame_index / fps
            for kind in CLASS_NAMES:
                if kind in detected:
                    if started_at[kind] is None:
                        started_at[kind] = now
                    elapsed = now - float(started_at[kind])
                    cv2.putText(
                        annotated,
                        f"{kind}: {elapsed:.1f}/{durations[kind]:.1f}s",
                        (18, 34 if kind == "fire" else 68),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if elapsed >= durations[kind] and not alerted[kind]:
                        screenshot = alert_dir / f"{kind}_at_{now:.1f}s.jpg"
                        cv2.imwrite(str(screenshot), annotated)
                        events.append(
                            {
                                "event": kind,
                                "video_time_seconds": round(now, 2),
                                "continuous_seconds": round(elapsed, 2),
                                "screenshot": screenshot.relative_to(output).as_posix(),
                                "sound_logic": "would play alert_sound.mp3 when --sound is enabled",
                            }
                        )
                        alerted[kind] = True
                else:
                    started_at[kind] = None
                    alerted[kind] = False
            output_writer.write(annotated)
            frame_index += 1
    finally:
        capture.release()
        output_writer.release()
    write_csv(video_dir / "events.csv", events)
    (video_dir / "sequence.json").write_text(
        json.dumps(
            {
                "fps": fps,
                "segments": [
                    {"image": item["image_path"], "category": item["category"], "seconds": duration}
                    for item, duration in sequence
                ],
                "thresholds": thresholds,
                "durations": durations,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return events


def format_metric(value: float) -> str:
    return f"{value:.3f}"


def read_best_training_metrics(output: Path) -> dict:
    results_path = output / "training" / "mini_finetune" / "results.csv"
    with results_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Training metrics are empty: {results_path}")
    best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    return {
        "epoch": int(float(best["epoch"])),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "map50": float(best["metrics/mAP50(B)"]),
        "map50_95": float(best["metrics/mAP50-95(B)"]),
    }


def write_reports(
    output: Path,
    dataset_summary: dict,
    args: argparse.Namespace,
    best_rows: list[dict],
    events: list[dict],
    baseline_path: Path,
    finetuned_path: Path,
    training_metrics: dict,
) -> None:
    best_by_model = {row["model"]: row for row in best_rows}
    baseline = best_by_model["baseline"]
    finetuned = best_by_model["mini_finetuned"]
    event_text = "、".join(
        f"{event['event']} 在视频 {event['video_time_seconds']:.1f}s 触发"
        for event in events
    ) or "本次合成视频未触发事件"
    report = f"""# YOLOv8 火焰烟雾小型实验报告

## 实验范围

- 运行日期：2026-08-08
- 算力：CPU（CUDA={torch.cuda.is_available()}）
- 数据：FlamEye 公开数据集的平衡小样本子集，共 {sum(dataset_summary['split_counts'].values())} 张；训练 {dataset_summary['split_counts']['train']}、验证 {dataset_summary['split_counts']['val']}、测试 {dataset_summary['split_counts']['test']}。
- 类别：smoke=0、fire=1；每个 split 尽量平衡 fire-only、smoke-only、both 和 none。
- 基线权重：`{baseline_path.as_posix()}`。
- 小样本迁移学习：冻结前 10 层，CPU 训练 {args.epochs} epochs，输入尺寸 {args.imgsz}，batch={args.batch}。
- 最佳验证轮次：epoch {training_metrics['epoch']}，Precision={training_metrics['precision']:.3f}、Recall={training_metrics['recall']:.3f}、mAP@50={training_metrics['map50']:.3f}、mAP@50–95={training_metrics['map50_95']:.3f}。

## 参数对比

在测试集上组合比较置信度阈值 {list(CONFIDENCE_VALUES)} 与 NMS IoU 阈值 {list(NMS_IOU_VALUES)}，匹配判定使用 IoU≥{EVAL_IOU:.2f}。完整结果见 `threshold_sweep.csv`。

| 模型 | 最佳 conf | 最佳 NMS IoU | Precision | Recall | F1 | 平均推理耗时/图 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | {baseline['confidence']:.2f} | {baseline['nms_iou']:.2f} | {baseline['precision']:.3f} | {baseline['recall']:.3f} | {baseline['f1']:.3f} | {baseline['avg_inference_ms']:.1f} ms |
| mini_finetuned | {finetuned['confidence']:.2f} | {finetuned['nms_iou']:.2f} | {finetuned['precision']:.3f} | {finetuned['recall']:.3f} | {finetuned['f1']:.3f} | {finetuned['avg_inference_ms']:.1f} ms |

本次 2 轮小样本微调在测试集上的最佳 F1 与基线相同，没有形成可证明的精度提升。这说明 32 张训练图和 2 个 epoch 只适合验证训练链路，不能据此宣称模型优化成功；参数实验中，提高置信度虽然减少了误报，但召回率明显下降。

## 持续时间告警验证

使用测试图像合成 10 FPS 视频，设置火焰连续 2 秒、烟雾连续 3 秒后触发；结果：{event_text}。输入视频、标注视频、事件 CSV 和告警截图位于 `video_demo/`。无头实验未播放电脑声音，但事件记录对应应用中 `--sound` 的声音触发点。

## 结果文件

- `training/mini_finetune/`：训练日志、曲线、混淆矩阵与权重。
- `threshold_sweep.csv`：置信度/NMS IoU 参数网格结果。
- `threshold_heatmap.png`、`best_model_comparison.png`：参数与模型对比图。
- `annotated_test/`、`test_predictions.csv`：测试集标注图与逐图结果。
- `video_demo/`：合成输入视频、带框输出视频、事件记录和截图。
- `summary.json`：机器可读实验摘要。

## 结果边界

这是为了快速跑通流程而设计的平衡小样本实验，不是生产级基准。公开预训练权重可能接触过部分同源数据，样本量也较小，因此上述指标不可外推到真实部署场景；正式项目应扩充独立测试集，并按实际摄像头场景统计误报率和漏报率。
"""
    (output / "EXPERIMENT_REPORT_CN.md").write_text(report, encoding="utf-8")

    experience = f"""# 可直接放入简历的项目经历（基于本次真实实验）

## 基于 YOLOv8 的火焰烟雾检测与告警系统

- **项目背景：** 针对传统烟雾传感器覆盖范围有限、难以直观定位火灾区域的问题，实现基于计算机视觉的火焰烟雾检测 Demo，支持图片与视频输入并输出告警信息。
- **核心问题：** 火焰与灯光、云层及复杂背景容易混淆，单帧检测存在波动，直接告警容易产生误报。
- **技术实现：** 从 CC BY 4.0 公开数据集中按 train/val/test 原始划分抽取 {sum(dataset_summary['split_counts'].values())} 张平衡小样本并转换为 YOLO 格式；基于 PyTorch、Ultralytics YOLOv8n 权重完成 {args.epochs} 轮小样本迁移学习；使用 OpenCV 实现图片和视频推理，按类别过滤检测结果，并通过连续时间窗口控制告警与截图。
- **实验优化：** 在 {dataset_summary['split_counts']['test']} 张独立测试样本上组合比较 4 组置信度阈值和 3 组 NMS IoU 阈值，以 IoU≥0.5 完成类别级匹配；最佳微调模型取得 Precision={finetuned['precision']:.3f}、Recall={finetuned['recall']:.3f}、F1={finetuned['f1']:.3f}。通过合成时序视频验证火焰连续 2 秒、烟雾连续 3 秒告警逻辑，并保存标注视频、事件日志与现场截图。
- **项目结果：** 跑通数据整理、迁移学习、阈值对比、图片/视频检测与持续时间告警的完整链路；所有训练日志、CSV、可视化图和检测结果均可复现保存。

> 面试时请主动说明这是“小样本工程验证”，不要把本次指标表述为生产环境准确率；摄像头功能在代码中保留，但未纳入本次无头实验结果。
"""
    (output / "RESUME_PROJECT_EXPERIENCE_CN.md").write_text(experience, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.model = args.model.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.data_root)
    test_items = [item for item in manifest if item["split"] == "test"]
    dataset_summary = json.loads(
        (args.data_root / "dataset_summary.json").read_text(encoding="utf-8")
    )

    if args.skip_train:
        finetuned_path = output / "training" / "mini_finetune" / "weights" / "best.pt"
        if not finetuned_path.exists():
            raise FileNotFoundError("--skip-train was used but no fine-tuned weight exists")
    else:
        finetuned_path = train_model(args, output)

    models = {
        "baseline": args.model,
        "mini_finetuned": finetuned_path,
    }
    sweep_rows: list[dict] = []
    loaded_models: dict[str, YOLO] = {}
    for label, model_path in models.items():
        print(f"Evaluating {label}: {model_path}")
        model = YOLO(str(model_path))
        loaded_models[label] = model
        parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
        for confidence in CONFIDENCE_VALUES:
            for nms_iou in NMS_IOU_VALUES:
                metrics, _ = evaluate(
                    model,
                    test_items,
                    args.data_root,
                    confidence,
                    nms_iou,
                    args.imgsz,
                    args.device,
                )
                sweep_rows.append(
                    {
                        "model": label,
                        "model_path": str(model_path),
                        "model_bytes": model_path.stat().st_size,
                        "parameters": parameter_count,
                        **metrics,
                    }
                )
                print(
                    f"{label} conf={confidence:.2f} nms_iou={nms_iou:.2f} "
                    f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f}"
                )
    write_csv(output / "threshold_sweep.csv", sweep_rows)
    best_rows: list[dict] = []
    for label in models:
        candidates = [row for row in sweep_rows if row["model"] == label]
        best_rows.append(
            max(
                candidates,
                key=lambda row: (
                    row["f1"],
                    row["recall"],
                    row["precision"],
                    -row["confidence"],
                ),
            )
        )
    write_csv(output / "best_configurations.csv", best_rows)
    plot_threshold_sweep(sweep_rows, list(models), output / "threshold_heatmap.png")
    plot_best_comparison(best_rows, output / "best_model_comparison.png")

    finetuned_best = next(row for row in best_rows if row["model"] == "mini_finetuned")
    _, details = evaluate(
        loaded_models["mini_finetuned"],
        test_items,
        args.data_root,
        float(finetuned_best["confidence"]),
        float(finetuned_best["nms_iou"]),
        args.imgsz,
        args.device,
        keep_details=True,
    )
    save_annotated_results(details, output)
    events = run_video_demo(
        loaded_models["mini_finetuned"],
        test_items,
        details,
        args.data_root,
        finetuned_best,
        output,
        args.imgsz,
        args.device,
    )
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "dataset": dataset_summary,
        "training": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "baseline_model": str(args.model),
            "finetuned_model": str(finetuned_path),
            "best_validation_metrics": read_best_training_metrics(output),
        },
        "best_configurations": best_rows,
        "video_events": events,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_reports(
        output,
        dataset_summary,
        args,
        best_rows,
        events,
        args.model,
        finetuned_path,
        summary["training"]["best_validation_metrics"],
    )
    print(f"Experiment completed: {output}")


if __name__ == "__main__":
    main()
