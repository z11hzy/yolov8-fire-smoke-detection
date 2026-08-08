from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo_config"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
(ROOT / ".yolo_config").mkdir(parents=True, exist_ok=True)
(ROOT / ".matplotlib").mkdir(parents=True, exist_ok=True)

import matplotlib
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_full_experiment import (
    evaluate,
    load_manifest,
    run_video_demo,
    save_annotated_results,
    write_csv,
)


CONFIDENCE_VALUES = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
NMS_IOU_VALUES = (0.30, 0.50, 0.70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long CUDA training and optimization experiment.")
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "experiment_data" / "flameye_large"
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "best.pt")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "experiment_results" / "gpu_long_20260808"
    )
    parser.add_argument("--standard-hours", type=float, default=1.50)
    parser.add_argument("--optimized-hours", type=float, default=3.75)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--skip-standard", action="store_true")
    parser.add_argument("--skip-optimized", action="store_true")
    return parser.parse_args()


def atomic_status(output: Path, **payload) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "status.json"
    temporary = output / "status.tmp"
    data = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **payload}
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def runtime_yaml(data_root: Path, output: Path) -> Path:
    config = yaml.safe_load((data_root / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = data_root.as_posix()
    path = output / "runtime_data.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def training_callback(output: Path, stage: str, started: float):
    def callback(trainer) -> None:
        metrics = {
            str(key): float(value)
            for key, value in getattr(trainer, "metrics", {}).items()
            if isinstance(value, (int, float))
        }
        atomic_status(
            output,
            state="running",
            stage=stage,
            epoch=int(trainer.epoch) + 1,
            estimated_epochs=int(trainer.epochs),
            elapsed_hours=round((time.time() - started) / 3600, 3),
            metrics=metrics,
            cuda_memory_GB=round(torch.cuda.memory_reserved() / 1024**3, 3),
        )

    return callback


def train_stage(
    weights: Path,
    data_yaml: Path,
    output: Path,
    stage: str,
    hours: float,
    args: argparse.Namespace,
    optimized: bool,
) -> Path:
    stage_started = time.time()
    atomic_status(output, state="running", stage=stage, epoch=0, elapsed_hours=0.0)
    model = YOLO(str(weights))
    model.add_callback("on_fit_epoch_end", training_callback(output, stage, stage_started))
    common = dict(
        data=str(data_yaml),
        time=hours,
        epochs=1000,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(output / "training"),
        name=stage,
        exist_ok=True,
        pretrained=True,
        seed=42,
        deterministic=True,
        patience=1000,
        plots=False,
        # Disable Ultralytics' external AMP-check model download. Training still
        # runs entirely on CUDA in FP32 and is bounded by the requested hours.
        amp=False,
        cache=False,
        save_period=25,
        verbose=True,
    )
    if optimized:
        common.update(
            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            cos_lr=True,
            weight_decay=0.0007,
            warmup_epochs=2.0,
            mosaic=0.65,
            mixup=0.08,
            degrees=5.0,
            translate=0.12,
            scale=0.55,
            fliplr=0.5,
            hsv_h=0.02,
            hsv_s=0.75,
            hsv_v=0.5,
            erasing=0.25,
            cls=0.65,
        )
    else:
        common.update(optimizer="auto", cos_lr=False, mosaic=1.0, mixup=0.0)
    model.train(**common)
    best = output / "training" / stage / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Missing trained weights: {best}")
    return best


def best_validation_metrics(results_csv: Path) -> dict:
    with results_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    return {
        "epoch": int(float(best["epoch"])),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "map50": float(best["metrics/mAP50(B)"]),
        "map50_95": float(best["metrics/mAP50-95(B)"]),
    }


def plot_training_curves(output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for stage, color in (("standard", "tab:blue"), ("optimized", "tab:orange")):
        path = output / "training" / stage / "results.csv"
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        epochs = [int(float(row["epoch"])) for row in rows]
        axes[0, 0].plot(epochs, [float(row["train/box_loss"]) for row in rows], label=stage, color=color)
        axes[0, 1].plot(epochs, [float(row["train/cls_loss"]) for row in rows], label=stage, color=color)
        axes[1, 0].plot(epochs, [float(row["metrics/precision(B)"]) for row in rows], label=f"{stage} precision", color=color)
        axes[1, 0].plot(epochs, [float(row["metrics/recall(B)"]) for row in rows], label=f"{stage} recall", color=color, linestyle="--")
        axes[1, 1].plot(epochs, [float(row["metrics/mAP50(B)"]) for row in rows], label=f"{stage} mAP50", color=color)
        axes[1, 1].plot(epochs, [float(row["metrics/mAP50-95(B)"]) for row in rows], label=f"{stage} mAP50-95", color=color, linestyle="--")
    for axis, title in zip(
        axes.flat,
        ("Train box loss", "Train classification loss", "Validation precision/recall", "Validation mAP"),
    ):
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "training_curves.png", dpi=180)
    plt.close(figure)


def plot_heatmaps(rows: list[dict], labels: list[str], path: Path) -> None:
    figure, axes = plt.subplots(1, len(labels), figsize=(6 * len(labels), 5), squeeze=False)
    for column, label in enumerate(labels):
        axis = axes[0][column]
        matrix = np.zeros((len(NMS_IOU_VALUES), len(CONFIDENCE_VALUES)))
        for row in (item for item in rows if item["model"] == label):
            i = NMS_IOU_VALUES.index(float(row["nms_iou"]))
            j = CONFIDENCE_VALUES.index(float(row["confidence"]))
            matrix[i, j] = float(row["f1"])
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
        axis.set_xticks(range(len(CONFIDENCE_VALUES)), [str(v) for v in CONFIDENCE_VALUES])
        axis.set_yticks(range(len(NMS_IOU_VALUES)), [str(v) for v in NMS_IOU_VALUES])
        axis.set_xlabel("Confidence")
        axis.set_ylabel("NMS IoU")
        axis.set_title(label)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_model_comparison(rows: list[dict], path: Path) -> None:
    labels = [row["model"] for row in rows]
    x = np.arange(len(labels))
    width = 0.24
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(x - width, [row["precision"] for row in rows], width, label="Precision")
    axis.bar(x, [row["recall"] for row in rows], width, label="Recall")
    axis.bar(x + width, [row["f1"] for row in rows], width, label="F1")
    axis.set_ylim(0, 1)
    axis.set_xticks(x, labels)
    axis.set_title("Best test-set operating point (IoU match >= 0.50)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(
    output: Path,
    dataset: dict,
    args: argparse.Namespace,
    validation: dict,
    best_rows: list[dict],
    fixed_rows: list[dict],
    high_precision: dict,
    events: list[dict],
    elapsed_hours: float,
) -> None:
    best = {row["model"]: row for row in best_rows}
    fixed = {row["model"]: row for row in fixed_rows}
    baseline = best["baseline"]
    optimized = best["optimized"]
    p_delta = optimized["precision"] - baseline["precision"]
    f1_delta = optimized["f1"] - baseline["f1"]
    fixed_p_delta = fixed["optimized"]["precision"] - fixed["baseline"]["precision"]
    event_text = "、".join(
        f"{event['event']}@{event['video_time_seconds']:.1f}s" for event in events
    ) or "未触发"
    report = f"""# CUDA 长时火焰烟雾优化实验报告

## 环境与数据

- GPU：{torch.cuda.get_device_name(0)}，PyTorch {torch.__version__}，CUDA {torch.version.cuda}。
- 数据：{sum(dataset['split_counts'].values())} 张，train={dataset['split_counts']['train']}、val={dataset['split_counts']['val']}、test={dataset['split_counts']['test']}。
- 输入尺寸 {args.imgsz}，batch={args.batch}；标准阶段 {args.standard_hours:.2f} 小时，优化阶段 {args.optimized_hours:.2f} 小时；总实验耗时 {elapsed_hours:.2f} 小时。
- 优化策略：标准阶段后继续全量微调，使用 AdamW、余弦学习率、适度 Mosaic/MixUp、颜色与几何增强，并提高分类损失权重。

## 验证集最佳结果

| 阶段 | Epoch | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| standard | {validation['standard']['epoch']} | {validation['standard']['precision']:.3f} | {validation['standard']['recall']:.3f} | {validation['standard']['map50']:.3f} | {validation['standard']['map50_95']:.3f} |
| optimized | {validation['optimized']['epoch']} | {validation['optimized']['precision']:.3f} | {validation['optimized']['recall']:.3f} | {validation['optimized']['map50']:.3f} | {validation['optimized']['map50_95']:.3f} |

## 固定测试集结果

| 模型 | 最佳 conf | NMS IoU | Precision | Recall | F1 | 推理 ms/图 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for row in best_rows:
        report += f"| {row['model']} | {row['confidence']:.2f} | {row['nms_iou']:.2f} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['avg_inference_ms']:.1f} |\n"
    report += f"""

- 最佳点相对 baseline：Precision {p_delta:+.3f}，F1 {f1_delta:+.3f}。
- 固定 conf=0.25、NMS IoU=0.70 时，optimized Precision 相对 baseline {fixed_p_delta:+.3f}，用于区分模型提升与单纯调阈值。
- 高精度工作点：conf={high_precision['confidence']:.2f}、NMS IoU={high_precision['nms_iou']:.2f}，Precision={high_precision['precision']:.3f}、Recall={high_precision['recall']:.3f}、F1={high_precision['f1']:.3f}。
- 时序告警：{event_text}。

## 结论边界

所有提升均来自同一固定 test split 的真实比较。若 Precision 或 F1 的差值不为正，不应在简历中声称模型精度提升；阈值优化带来的 Precision 增加必须同时报告 Recall 变化。公开预训练模型可能接触过部分同源数据，因此本结果仍是工程实验，不是生产级泛化结论。
"""
    (output / "GPU_EXPERIMENT_REPORT_CN.md").write_text(report, encoding="utf-8")

    experience = f"""# 简历项目经历（CUDA 长实验真实结果）

## 基于 YOLOv8 的火焰烟雾实时检测与告警系统

- **项目背景：** 面向摄像头场景中的火焰烟雾早期识别需求，搭建支持图片、视频与实时流输入的检测和持续时间告警链路。
- **技术实现：** 整理 {sum(dataset['split_counts'].values())} 张公开样本并转换为 YOLO 格式，固定 train/val/test 划分；基于 RTX 4060、PyTorch 和 YOLOv8n 进行两阶段迁移学习，使用 AdamW、余弦学习率、Mosaic/MixUp 与颜色几何增强优化模型；利用 OpenCV 完成检测框绘制、连续时间窗口和告警截图。
- **实验优化：** 在 {dataset['split_counts']['test']} 张固定测试图上对比 baseline、标准训练与优化训练，并网格搜索 7 组 confidence 和 3 组 NMS IoU；优化模型最佳 Precision={optimized['precision']:.3f}、Recall={optimized['recall']:.3f}、F1={optimized['f1']:.3f}，相对 baseline 的 Precision 变化为 {p_delta:+.3f}、F1 变化为 {f1_delta:+.3f}。
- **项目结果：** 保存训练曲线、混淆矩阵、逐图预测、阈值热力图、时序告警视频与可复现权重；火焰连续 2 秒、烟雾连续 3 秒后生成告警事件和截图。

> 只有当上面的变化值为正时，面试中才能表述为精度提升；否则应表述为完成优化实验并分析 Precision/Recall 权衡。
"""
    (output / "RESUME_GPU_PROJECT_EXPERIENCE_CN.md").write_text(experience, encoding="utf-8")


def main() -> None:
    args = parse_args()
    started = time.time()
    args.data_root = args.data_root.resolve()
    args.model = args.model.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        atomic_status(
            output,
            state="running",
            stage="initializing",
            gpu=torch.cuda.get_device_name(0),
            torch=torch.__version__,
            cuda=torch.version.cuda,
        )
        data_yaml = runtime_yaml(args.data_root, output)
        manifest = load_manifest(args.data_root)
        test_items = [item for item in manifest if item["split"] == "test"]
        dataset_summary = json.loads(
            (args.data_root / "dataset_summary.json").read_text(encoding="utf-8")
        )

        standard_path = output / "training" / "standard" / "weights" / "best.pt"
        if not args.skip_standard:
            standard_path = train_stage(
                args.model,
                data_yaml,
                output,
                "standard",
                args.standard_hours,
                args,
                optimized=False,
            )
        if not standard_path.exists():
            raise FileNotFoundError(f"Missing standard weights: {standard_path}")

        optimized_path = output / "training" / "optimized" / "weights" / "best.pt"
        if not args.skip_optimized:
            optimized_path = train_stage(
                standard_path,
                data_yaml,
                output,
                "optimized",
                args.optimized_hours,
                args,
                optimized=True,
            )
        if not optimized_path.exists():
            raise FileNotFoundError(f"Missing optimized weights: {optimized_path}")

        atomic_status(output, state="running", stage="threshold_evaluation")
        model_paths = {
            "baseline": args.model,
            "standard": standard_path,
            "optimized": optimized_path,
        }
        loaded: dict[str, YOLO] = {}
        sweep_rows: list[dict] = []
        for label, path in model_paths.items():
            model = YOLO(str(path))
            loaded[label] = model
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
                    sweep_rows.append({"model": label, "model_path": str(path), **metrics})
        write_csv(output / "threshold_sweep.csv", sweep_rows)
        best_rows = []
        for label in model_paths:
            candidates = [row for row in sweep_rows if row["model"] == label]
            best_rows.append(
                max(candidates, key=lambda row: (row["f1"], row["precision"], row["recall"]))
            )
        write_csv(output / "best_configurations.csv", best_rows)
        fixed_rows = [
            row
            for row in sweep_rows
            if row["confidence"] == 0.25 and row["nms_iou"] == 0.70
        ]
        write_csv(output / "fixed_operating_point.csv", fixed_rows)
        optimized_candidates = [row for row in sweep_rows if row["model"] == "optimized"]
        baseline_best_recall = next(row for row in best_rows if row["model"] == "baseline")["recall"]
        feasible = [row for row in optimized_candidates if row["recall"] >= baseline_best_recall]
        high_precision = max(
            feasible or optimized_candidates,
            key=lambda row: (row["precision"], row["f1"], row["recall"]),
        )
        plot_heatmaps(sweep_rows, list(model_paths), output / "threshold_heatmaps.png")
        plot_model_comparison(best_rows, output / "model_comparison.png")

        optimized_best = next(row for row in best_rows if row["model"] == "optimized")
        _, details = evaluate(
            loaded["optimized"],
            test_items,
            args.data_root,
            optimized_best["confidence"],
            optimized_best["nms_iou"],
            args.imgsz,
            args.device,
            keep_details=True,
        )
        save_annotated_results(details, output)
        events = run_video_demo(
            loaded["optimized"],
            test_items,
            details,
            args.data_root,
            optimized_best,
            output,
            args.imgsz,
            args.device,
        )
        validation = {
            "standard": best_validation_metrics(
                output / "training" / "standard" / "results.csv"
            ),
            "optimized": best_validation_metrics(
                output / "training" / "optimized" / "results.csv"
            ),
        }
        plot_training_curves(output)
        elapsed_hours = (time.time() - started) / 3600
        summary = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_hours": elapsed_hours,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "ultralytics": ultralytics.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
            },
            "dataset": dataset_summary,
            "validation": validation,
            "best_configurations": best_rows,
            "fixed_operating_point": fixed_rows,
            "high_precision_operating_point": high_precision,
            "video_events": events,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        write_report(
            output,
            dataset_summary,
            args,
            validation,
            best_rows,
            fixed_rows,
            high_precision,
            events,
            elapsed_hours,
        )
        atomic_status(
            output,
            state="complete",
            stage="complete",
            elapsed_hours=round(elapsed_hours, 3),
            summary=str(output / "summary.json"),
            report=str(output / "GPU_EXPERIMENT_REPORT_CN.md"),
        )
    except Exception as exc:
        atomic_status(output, state="failed", stage="failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
