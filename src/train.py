"""
train.py
--------
Local training entry point for the oil spill segmentation model.

For full GPU training, use the Google Colab notebook:
    notebooks/02_train.ipynb

This script is provided for local experimentation and config validation.
It reads hyperparameters from a YAML config file and trains a YOLOv8
segmentation model, logging all metrics to MLflow.

Usage:
    python src/train.py --config configs/yolov8s.yaml
    python src/train.py --config configs/yolov8m.yaml

Requirements:
    - Dataset must be downloaded first: python src/dataset.py
    - GPU strongly recommended for training
    - MLflow UI: mlflow ui --host 0.0.0.0 --port 5000
"""

import os
import sys
import argparse
import yaml
import mlflow
from pathlib import Path

# Ensure project root is on sys.path for src imports
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def load_config(config_path: str) -> dict:
    """
    Loads a YAML training configuration file.

    Args:
        config_path: Path to the YAML config (e.g. configs/yolov8s.yaml)

    Returns:
        Dictionary of training hyperparameters.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path) as f:
        cfg = yaml.safe_load(f)

    print(f"Loaded config: {path}")
    return cfg


def train(config_path: str) -> None:
    """
    Runs a full YOLOv8 segmentation training run from a YAML config.

    Steps:
      1. Load config
      2. Validate dataset path exists
      3. Start MLflow run and log hyperparameters
      4. Train model
      5. Log final metrics to MLflow

    Args:
        config_path: Path to the YAML training config file.
    """
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    # Disable ultralytics built-in MLflow to avoid conflicts
    yolo_settings.update({"mlflow": False})

    cfg = load_config(config_path)

    # Validate dataset exists
    data_path = Path(cfg.get("data", ""))
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            f"Run: python src/dataset.py"
        )

    # MLflow tracking
    mlflow.set_tracking_uri("file:///mlruns")
    mlflow.set_experiment("oil-spill-segmentation")

    run_name = cfg.get("name", "yolov8_run")

    with mlflow.start_run(run_name=run_name):

        # Log all hyperparameters from config
        mlflow.log_params({
            "model"        : cfg.get("model"),
            "epochs"       : cfg.get("epochs"),
            "imgsz"        : cfg.get("imgsz"),
            "batch"        : cfg.get("batch"),
            "optimizer"    : cfg.get("optimizer"),
            "lr0"          : cfg.get("lr0"),
            "lrf"          : cfg.get("lrf"),
            "momentum"     : cfg.get("momentum"),
            "weight_decay" : cfg.get("weight_decay"),
            "warmup_epochs": cfg.get("warmup_epochs"),
            "mosaic"       : cfg.get("mosaic"),
            "fliplr"       : cfg.get("fliplr"),
            "flipud"       : cfg.get("flipud"),
            "config_file"  : config_path,
        })

        # Initialise model from pretrained weights
        model = YOLO(cfg["model"])

        # Run training
        print(f"\nStarting training run: {run_name}")
        print(f"Model   : {cfg['model']}")
        print(f"Epochs  : {cfg['epochs']}")
        print(f"Dataset : {cfg['data']}\n")

        results = model.train(
            data          = cfg["data"],
            epochs        = cfg.get("epochs", 50),
            imgsz         = cfg.get("imgsz", 640),
            batch         = cfg.get("batch", 16),
            optimizer     = cfg.get("optimizer", "SGD"),
            lr0           = cfg.get("lr0", 0.01),
            lrf           = cfg.get("lrf", 0.01),
            momentum      = cfg.get("momentum", 0.937),
            weight_decay  = cfg.get("weight_decay", 0.0005),
            warmup_epochs = cfg.get("warmup_epochs", 3),
            hsv_h         = cfg.get("hsv_h", 0.015),
            hsv_s         = cfg.get("hsv_s", 0.7),
            hsv_v         = cfg.get("hsv_v", 0.4),
            fliplr        = cfg.get("fliplr", 0.5),
            flipud        = cfg.get("flipud", 0.1),
            mosaic        = cfg.get("mosaic", 1.0),
            project       = cfg.get("project", "runs/segment"),
            name          = cfg.get("name", "yolov8_run"),
            plots         = cfg.get("plots", True),
            val           = cfg.get("val", True),
            amp           = False,  # required for PyTorch 2.10+ compatibility
        )

        # Log final validation metrics
        mlflow.log_metrics({
            "box_mAP50"   : results.results_dict.get("metrics/mAP50(B)", 0),
            "box_mAP5095" : results.results_dict.get("metrics/mAP50-95(B)", 0),
            "mask_mAP50"  : results.results_dict.get("metrics/mAP50(M)", 0),
            "mask_mAP5095": results.results_dict.get("metrics/mAP50-95(M)", 0),
        })

        print("\n✓ Training complete")
        print(f"Results: {results.results_dict}")
        print(f"Weights: {cfg.get('project', 'runs/segment')}/{cfg.get('name', 'yolov8_run')}/weights/best.pt")


# CLI entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 oil spill segmentation model"
    )
    parser.add_argument(
        "--config",
        type    = str,
        default = "configs/yolov8s.yaml",
        help    = "Path to YAML training config (default: configs/yolov8s.yaml)"
    )
    args = parser.parse_args()
    train(args.config)