from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Keep Ultralytics settings inside the project so the app is portable and does
# not require write access to the Windows roaming-profile directory.
ROOT = Path(__file__).resolve().parent
YOLO_CONFIG_ROOT = ROOT / ".yolo_config"
MPL_CONFIG_ROOT = ROOT / ".matplotlib"
YOLO_CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
MPL_CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_ROOT))

import cv2
from ultralytics import YOLO


DEFAULT_MODEL = ROOT / "models" / "best.pt"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8 fire/smoke detection for image, video, or webcam."
    )
    parser.add_argument("--source", default="0", help="Image/video path or webcam index.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO weights path.")
    parser.add_argument("--fire-conf", type=float, default=0.55)
    parser.add_argument("--smoke-conf", type=float, default=0.65)
    parser.add_argument("--fire-seconds", type=float, default=2.0)
    parser.add_argument("--smoke-seconds", type=float, default=3.0)
    parser.add_argument("--sound", action="store_true", help="Play alert_sound.mp3 on alert.")
    parser.add_argument("--headless", action="store_true", help="Do not open an OpenCV window.")
    parser.add_argument("--save-video", help="Optional path for an annotated output video.")
    parser.add_argument("--output-dir", default=str(ROOT / "demo_outputs"))
    return parser.parse_args()


def normalize_kind(class_name: str) -> str | None:
    name = class_name.lower()
    if "smoke" in name:
        return "smoke"
    if "fire" in name or "flame" in name:
        return "fire"
    return None


def draw_filtered_boxes(result, names: dict, thresholds: dict[str, float]):
    frame = result.orig_img.copy()
    detected: set[str] = set()
    colors = {"fire": (0, 80, 255), "smoke": (160, 160, 160)}

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        class_name = str(names[class_id])
        kind = normalize_kind(class_name)
        if kind is None or confidence < thresholds[kind]:
            continue

        detected.add(kind)
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        color = colors[kind]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{kind} {confidence:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    return frame, detected


def play_alert_sound(enabled: bool) -> None:
    if not enabled:
        return
    try:
        import pygame

        if not pygame.mixer.get_init():
            pygame.mixer.init()
        pygame.mixer.music.load(str(ROOT / "alert_sound.mp3"))
        pygame.mixer.music.play()
    except Exception as exc:
        print(f"Sound alert unavailable: {exc}")


def save_alert(frame, output_dir: Path, kind: str, sound: bool) -> None:
    alert_dir = output_dir / "alerts"
    alert_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    path = alert_dir / f"{kind}_{timestamp}.jpg"
    cv2.imwrite(str(path), frame)
    play_alert_sound(sound)
    print(f"ALERT {kind}: screenshot saved to {path}")


def run_image(model: YOLO, source: Path, args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = {"fire": args.fire_conf, "smoke": args.smoke_conf}
    result = model.predict(str(source), imgsz=640, conf=min(thresholds.values()), verbose=False)[0]
    annotated, detected = draw_filtered_boxes(result, model.names, thresholds)
    destination = output_dir / f"detected_{source.name}"
    cv2.imwrite(str(destination), annotated)
    print(f"Detected classes: {sorted(detected) if detected else 'none'}")
    print(f"Saved result: {destination}")


def run_stream(model: YOLO, source: str, args: argparse.Namespace) -> None:
    source_value = int(source) if source.isdigit() else source
    is_video_file = isinstance(source_value, str) and Path(source_value).is_file()
    capture = cv2.VideoCapture(source_value)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    video_writer = None
    if args.save_video:
        destination = Path(args.save_video)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_writer = cv2.VideoWriter(
            str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not video_writer.isOpened():
            raise RuntimeError(f"Could not create output video: {destination}")

    output_dir = Path(args.output_dir)
    thresholds = {"fire": args.fire_conf, "smoke": args.smoke_conf}
    durations = {"fire": args.fire_seconds, "smoke": args.smoke_seconds}
    started_at: dict[str, float | None] = {"fire": None, "smoke": None}
    alert_sent = {"fire": False, "smoke": False}

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            result = model.predict(
                frame,
                imgsz=640,
                conf=min(thresholds.values()),
                verbose=False,
            )[0]
            annotated, detected = draw_filtered_boxes(result, model.names, thresholds)
            # Offline video may run faster than real time, so use media timestamps.
            # Webcam input uses a monotonic wall clock.
            now = (
                capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if is_video_file
                else time.monotonic()
            )

            for kind in ("fire", "smoke"):
                if kind in detected:
                    if started_at[kind] is None:
                        started_at[kind] = now
                    elapsed = now - started_at[kind]
                    cv2.putText(
                        annotated,
                        f"{kind}: {elapsed:.1f}/{durations[kind]:.1f}s",
                        (20, 35 if kind == "fire" else 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 255),
                        2,
                    )
                    if elapsed >= durations[kind] and not alert_sent[kind]:
                        save_alert(annotated, output_dir, kind, args.sound)
                        alert_sent[kind] = True
                else:
                    started_at[kind] = None
                    alert_sent[kind] = False

            if video_writer is not None:
                video_writer.write(annotated)

            if not args.headless:
                cv2.imshow("YOLOv8 Fire and Smoke Detection", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("d")):
                    break
    finally:
        capture.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run download_model.py first."
        )

    model = YOLO(str(model_path))
    source_path = Path(args.source)
    if source_path.exists() and source_path.suffix.lower() in IMAGE_SUFFIXES:
        run_image(model, source_path, args)
    else:
        run_stream(model, args.source, args)


if __name__ == "__main__":
    main()
