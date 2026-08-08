# YOLOv8 Fire & Smoke Detection and Temporal Alerting

基于 YOLOv8、PyTorch 与 OpenCV 的火焰/烟雾检测工程，支持图片、视频和摄像头输入，并通过连续时间窗口降低单帧误报造成的告警抖动。仓库包含可复现的数据准备、CUDA 训练、阈值消融、结果验证和告警 Demo。

> 该项目用于学习、实验复现和面试演示，不能替代经过认证的消防报警设备。

## Demo

<p align="center">
  <img src="docs/assets/fire_alert.jpg" width="49%" alt="Fire alert after two seconds">
  <img src="docs/assets/smoke_alert.jpg" width="49%" alt="Smoke alert after three seconds">
</p>

- 火焰连续检测 2 秒后触发告警。
- 烟雾连续检测 3 秒后触发告警。
- [查看带检测框的演示视频](docs/assets/annotated_demo.mp4)

## 实验结果

实验在 RTX 4060 Laptop GPU 上运行，使用 1640 张公开数据的平衡子集：1200 train、240 val、200 test。标准组训练 263 轮，强增强消融组训练 659 轮，完整流水线耗时 5.32 小时。

| 模型 | Precision | Recall | F1 | FP | 推理耗时/图 |
|---|---:|---:|---:|---:|---:|
| Baseline | 71.9% | 71.4% | 71.6% | 92 | 4.6 ms |
| 标准微调 | **74.3%** | 66.0% | 69.9% | **75** | 4.2 ms |
| 强增强消融 | 68.1% | 57.8% | 62.5% | 89 | 4.2 ms |

面向低误报告警目标，标准微调将 Precision 提升 2.45 个百分点，FP 减少 18.5%；代价是 Recall 和 F1 略有下降。因此本项目只主张“低误报工作点的 Precision 提升”，不将结果描述为综合精度全面提升。

![Model comparison](docs/assets/model_comparison.png)

详细数据见：

- [完整 CUDA 实验报告](docs/EXPERIMENT_REPORT_CN.md)
- [阈值扫描结果](results/threshold_sweep.csv)
- [机器可读实验摘要](results/summary.json)
- [产物完整性验证](results/verification.json)
- [训练曲线](docs/assets/training_curves.png)

## 功能

- YOLOv8 火焰和烟雾目标检测
- 图片、视频、摄像头三种输入
- 按类别配置置信度阈值
- 基于真实视频时间的持续检测计时
- 告警截图、可选声音和输出视频
- 公开数据下载及 YOLO 标注格式转换
- Baseline/标准微调/强增强消融对比
- confidence × NMS IoU 网格搜索
- 自动生成 CSV、曲线、测试标注图和验证清单

## 快速开始

### 1. 创建环境并安装基础依赖

在 Windows PowerShell 中执行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_project.ps1
```

脚本会创建 `.venv`、安装依赖、下载公开预训练权重并运行一次空白图测试。

### 2. 切换 CUDA PyTorch（可选，训练推荐）

```powershell
.\setup_cuda_pytorch.ps1
.\.venv\Scripts\python.exe verify_install.py
```

本次复现实验使用 `torch 2.11.0+cu128`。请根据本机 NVIDIA 驱动与 PyTorch 官方安装页面选择兼容版本。

### 3. 运行检测

```powershell
# 摄像头
.\run_webcam.ps1

# 图片
.\.venv\Scripts\python.exe fire_smoke_app.py --source "C:\path\to\image.jpg"

# 视频并保存结果
.\.venv\Scripts\python.exe fire_smoke_app.py `
  --source "C:\path\to\video.mp4" `
  --headless `
  --save-video "demo_outputs\annotated.mp4"
```

### 4. 复现大数据实验

```powershell
# 准备 1640 张平衡数据子集
.\.venv\Scripts\python.exe prepare_experiment_dataset.py --profile large

# 启动约 5–6 小时的 CUDA 实验
.\launch_gpu_long_experiment.ps1

# 查看进度
.\check_gpu_experiment.ps1
```

长实验包括 1.5 小时标准微调、3.75 小时强增强消融，以及固定测试集阈值扫描、绘图和视频告警测试。

## 项目结构

```text
fire_smoke_app.py              # 检测、连续时间窗口和告警主程序
prepare_experiment_dataset.py  # 数据下载、平衡抽样和 YOLO 格式转换
run_gpu_long_experiment.py     # CUDA 两阶段训练与统一评估
run_full_experiment.py         # 评估、绘图、标注图和视频测试工具
verify_gpu_results.py          # 权重、CSV、图片及视频完整性验证
docs/                          # 实验报告、面试材料和演示资源
results/                       # 固定测试集摘要及阈值 CSV
```

训练权重和完整实验结果包不直接写入 Git 历史，可从项目的 [Releases](../../releases) 页面下载。

## 数据、模型与许可

- 数据集：[Hajorda/flameye-wildfire-detection](https://huggingface.co/datasets/Hajorda/flameye-wildfire-detection)，数据集卡声明为 CC BY 4.0。
- 初始模型：[rabahdev/fire-smoke-yolov8n](https://huggingface.co/rabahdev/fire-smoke-yolov8n)。
- 原始参考项目：[TalhaKarakoyunlu/Fire-and-Smoke-Detection](https://github.com/TalhaKarakoyunlu/Fire-and-Smoke-Detection)。
- 项目代码保留原仓库 MIT License；Ultralytics 及模型权重需遵守其各自许可。详细说明见 [SOURCE_AND_MODEL.md](docs/SOURCE_AND_MODEL.md)。

## 简历与面试

- [基于真实结果的 STAR 项目经历](docs/RESUME_PROJECT_EXPERIENCE_CN.md)
- [面试复盘要点](docs/INTERVIEW_NOTES_CN.md)

建议面试时同时报告 Precision、Recall、F1 和误检数量，并主动说明强增强实验未改善测试泛化。
