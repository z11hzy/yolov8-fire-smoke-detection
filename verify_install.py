import os
from pathlib import Path

root = Path(__file__).resolve().parent
yolo_config_root = root / ".yolo_config"
mpl_config_root = root / ".matplotlib"
yolo_config_root.mkdir(parents=True, exist_ok=True)
mpl_config_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_config_root))
os.environ.setdefault("MPLCONFIGDIR", str(mpl_config_root))

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from fire_smoke_app import draw_filtered_boxes


model_path = root / "models" / "best.pt"

print(f"OpenCV: {cv2.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"Ultralytics: {ultralytics.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
device = 0 if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

if not model_path.exists():
    raise FileNotFoundError(f"Missing model: {model_path}")

print(f"Model size: {model_path.stat().st_size / 1024 / 1024:.2f} MiB")
model = YOLO(str(model_path))
blank = np.zeros((640, 640, 3), dtype=np.uint8)
results = model.predict(blank, imgsz=640, device=device, verbose=False)
annotated, detected = draw_filtered_boxes(
    results[0], model.names, {"smoke": 0.65, "fire": 0.55}
)
assert annotated.shape == blank.shape
print(f"Classes: {model.names}")
print(f"Smoke test succeeded; detections on blank image: {len(results[0].boxes)}")
print(f"Application post-processing succeeded; filtered classes: {sorted(detected)}")
