import cv2
import numpy as np
from pathlib import Path


# Colours in BGR format (OpenCV) — chosen for high visibility on aerial imagery
CLASS_COLOURS = {
    0: (117, 255, 51),    # rainbow   — bright lime green
    1: (255, 51, 204),    # sheen     — bright magenta
    2: (51, 133, 255),    # truecolor — bright orange-red
}

CLASS_NAMES = {
    0: "rainbow",
    1: "sheen",
    2: "truecolor",
}

# Approximate pixel-to-metre scale
# Assumes drone altitude ~100m, FOV ~84deg, image 640x640
# Override via METRES_PER_PIXEL env var for real deployments
DEFAULT_METRES_PER_PIXEL = 0.15


def overlay_masks(image: np.ndarray, masks, boxes, class_ids,
                  confidences, alpha: float = 0.55) -> np.ndarray:
    """
    Draws segmentation masks + bounding boxes + labels onto image.
    Returns annotated copy.
    """
    output = image.copy()
    overlay = image.copy()

    for mask, box, cls_id, conf in zip(masks, boxes, class_ids, confidences):
        colour = CLASS_COLOURS.get(int(cls_id), (128, 128, 128))
        name   = CLASS_NAMES.get(int(cls_id), "unknown")

        # Fill mask polygon
        mask_bin = (mask > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.fillPoly(overlay, contours, colour)

        # Bounding box
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, 2)

        # Label
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(output, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(output, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Blend mask overlay
    output = cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0)
    return output


def estimate_area(mask: np.ndarray, metres_per_pixel: float = DEFAULT_METRES_PER_PIXEL,
                  image_shape: tuple = (640, 640)) -> float:
    """
    Estimates real-world spill area in m² from a segmentation mask.
    mask: HxW float array (0-1)
    """
    h, w = image_shape[:2]
    mask_resized = cv2.resize(mask, (w, h))
    pixel_count  = np.sum(mask_resized > 0.5)
    area_m2      = pixel_count * (metres_per_pixel ** 2)
    return round(area_m2, 2)


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img