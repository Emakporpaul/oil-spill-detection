import os
import json
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils import overlay_masks, estimate_area, CLASS_NAMES

DEFAULT_WEIGHTS = Path("runs/segment/yolov8s_baseline/yolov8s_best.pt")
DEFAULT_CONF    = 0.25
OUTPUT_DIR      = Path("runs/predictions")


def predict_image(
    image_path: str,
    weights:    str  = str(DEFAULT_WEIGHTS),
    conf:       float = DEFAULT_CONF,
    save:       bool  = True,
    metres_per_pixel: float = 0.15,
) -> dict:
    """
    Runs inference on a single image.
    Returns a dict with detections, areas, and output path.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model  = YOLO(weights)
    image  = cv2.imread(str(image_path))
    h, w   = image.shape[:2]

    results = model.predict(
        source     = str(image_path),
        conf       = conf,
        verbose    = False,
        save       = False,
    )[0]

    detections = []
    annotated  = image.copy()

    if results.masks is not None:
        masks       = results.masks.data.cpu().numpy()
        boxes       = results.boxes.xyxy.cpu().numpy()
        class_ids   = results.boxes.cls.cpu().numpy()
        confidences = results.boxes.conf.cpu().numpy()

        annotated = overlay_masks(image, masks, boxes, class_ids, confidences)

        for i, (mask, box, cls_id, conf_score) in enumerate(
            zip(masks, boxes, class_ids, confidences)
        ):
            area = estimate_area(mask, metres_per_pixel, (h, w))
            detections.append({
                "id"         : i,
                "class"      : CLASS_NAMES.get(int(cls_id), "unknown"),
                "confidence" : round(float(conf_score), 4),
                "bbox"       : [round(float(x), 1) for x in box],
                "area_m2"    : area,
            })

    # Save annotated image + JSON report
    output_path = None
    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stem        = image_path.stem
        output_path = OUTPUT_DIR / f"{stem}_pred.jpg"
        cv2.imwrite(str(output_path), annotated)

        report = {
            "image"      : str(image_path),
            "timestamp"  : datetime.now().isoformat(),
            "detections" : detections,
            "total_area_m2": round(sum(d["area_m2"] for d in detections), 2),
            "output_image": str(output_path),
        }
        report_path = OUTPUT_DIR / f"{stem}_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"\nImage      : {image_path.name}")
        print(f"Detections : {len(detections)}")
        for d in detections:
            print(f"  [{d['class']:12s}] conf={d['confidence']:.2f}  area={d['area_m2']} m²")
        print(f"Total area : {report['total_area_m2']} m²")
        print(f"Saved to   : {output_path}")

    return {
        "detections"   : detections,
        "annotated"    : annotated,
        "output_path"  : str(output_path) if output_path else None,
        "total_area_m2": round(sum(d["area_m2"] for d in detections), 2),
    }


def predict_folder(
    folder_path: str,
    weights:     str   = str(DEFAULT_WEIGHTS),
    conf:        float = DEFAULT_CONF,
    metres_per_pixel: float = 0.15,
) -> list:
    """
    Runs inference on all images in a folder.
    Returns list of result dicts.
    """
    folder  = Path(folder_path)
    images  = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

    if not images:
        raise FileNotFoundError(f"No images found in {folder}")

    print(f"Running inference on {len(images)} images...\n")
    results = []
    for img_path in sorted(images):
        result = predict_image(
            str(img_path), weights=weights,
            conf=conf, save=True,
            metres_per_pixel=metres_per_pixel
        )
        results.append(result)

    total = sum(r["total_area_m2"] for r in results)
    print(f"\nDone. Total estimated spill area: {total} m²")
    return results


if __name__ == "__main__":
    # Quick test on the test split
    predict_folder(
        folder_path = "data/raw/oil-spill-segmentation-3/test/images",
        weights     = str(DEFAULT_WEIGHTS),
        conf        = 0.25,
    )