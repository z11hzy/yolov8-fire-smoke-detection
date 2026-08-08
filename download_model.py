from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "rabahdev/fire-smoke-yolov8n"
FILENAME = "best.pt"


def main() -> None:
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=model_dir,
    )
    print(f"Model downloaded: {model_path}")


if __name__ == "__main__":
    main()
