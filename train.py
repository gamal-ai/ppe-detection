"""Command line entry point for training a selected lightweight YOLO model."""
import argparse
from pathlib import Path
import shutil

import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PPE detector on a prepared YOLO dataset.")
    parser.add_argument("--model", choices=("yolov8n.pt", "yolo11n.pt"), default="yolo11n.pt")
    parser.add_argument("--data", default="dataset/data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default=None, help="For example 0 for the first CUDA GPU or cpu.")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {data_path}")
    with data_path.open("r", encoding="utf-8-sig") as stream:
        data = yaml.safe_load(stream)
    for key in ("train", "val", "test", "names"):
        if key not in data:
            raise ValueError(f"{data_path} must define {key!r}.")

    model = YOLO(args.model)
    options = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "pretrained": True,
        "project": "runs/train",
        "name": Path(args.model).stem,
    }
    if args.device:
        options["device"] = args.device
    model.train(**options)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Ultralytics did not produce the expected checkpoint: {best}")
    Path("models").mkdir(exist_ok=True)
    shutil.copy2(best, Path("models") / "best.pt")
    print(f"Best checkpoint copied to {Path('models/best.pt').resolve()}")


if __name__ == "__main__":
    main()
