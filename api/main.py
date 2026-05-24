"""
main.py

FastAPI application for the oil spill detection and segmentation service.

Exposes two endpoints:

    GET  /health   — liveness check, returns service status and model info
    POST /predict  — accepts a JPEG/PNG upload, runs YOLOv8 segmentation,
                     returns per-detection results and total spill area in m²

The model is loaded once at startup and reused across requests (singleton
pattern) to avoid the ~2s overhead of loading weights on every call.

Usage (local):
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Usage (Docker):
    docker build -t oil-spill-api .
    docker run -p 8000:8000 oil-spill-api
"""

import io
import sys
import time
import base64
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel

# Path setup — allows `src` imports when running from project root or Docker
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import predict_image
from src.utils import CLASS_NAMES

# Logging
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)

# Configuration
WEIGHTS_PATH     = ROOT / "runs" / "segment" / "yolov8s_baseline" / "yolov8s_best.pt"
DEFAULT_CONF     = 0.25
METRES_PER_PIXEL = 0.15
MAX_FILE_SIZE_MB = 10
ALLOWED_TYPES    = {"image/jpeg", "image/png", "image/jpg"}

# Response schemas.

class Detection(BaseModel):
    """A single detected oil spill region."""
    id:         int
    cls:        str    # class name: rainbow | sheen | truecolor
    confidence: float  # model confidence score (0–1)
    bbox:       List[float]  # [x1, y1, x2, y2] in pixels
    area_m2:    float  # estimated real-world area in square metres


class PredictResponse(BaseModel):
    """Full inference response for one image."""
    filename:        str
    detections:      List[Detection]
    total_area_m2:   float   # sum of all detected spill areas
    inference_ms:    float   # server-side inference time in milliseconds
    model:           str     # weights file used
    annotated_image: str     # base64-encoded annotated JPEG with masks overlaid


class HealthResponse(BaseModel):
    """Service liveness response."""
    status:       str
    model_loaded: bool
    weights:      str
    classes:      List[str]


# Application lifespan — load model once at startup

# Module-level model handle — populated during startup
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads the YOLOv8 weights at startup so the first request is not slow.
    Logs a warning if the weights file is missing — the /predict endpoint
    will return a 503 in that case rather than crashing the server.
    """
    global _model
    logger.info("Starting oil spill detection service...")

    if not WEIGHTS_PATH.exists():
        logger.warning(f"Weights not found at {WEIGHTS_PATH} — /predict will return 503")
    else:
        from ultralytics import YOLO
        _model = YOLO(str(WEIGHTS_PATH))
        logger.info(f"Model loaded: {WEIGHTS_PATH}")

    yield  # server runs here

    logger.info("Shutting down oil spill detection service.")


# FastAPI app

app = FastAPI(
    title       = "Oil Spill Detection API",
    description = (
        "YOLOv8 instance segmentation API for detecting and classifying "
        "oil spills in aerial/drone imagery. Returns per-region class labels, "
        "confidence scores, bounding boxes, and estimated spill area in m²."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)


# Endpoints

@app.get(
    "/health",
    response_model = HealthResponse,
    summary        = "Service health check",
    tags           = ["monitoring"],
)
async def health():
    """
    Returns the current service status and model metadata.
    Use this endpoint for container health checks and load balancer probes.
    """
    return HealthResponse(
        status       = "ok" if _model is not None else "degraded",
        model_loaded = _model is not None,
        weights      = str(WEIGHTS_PATH),
        classes      = list(CLASS_NAMES.values()),
    )


@app.post(
    "/predict",
    response_model = PredictResponse,
    summary        = "Run oil spill segmentation on an uploaded image",
    tags           = ["inference"],
)
async def predict(file: UploadFile = File(..., description="JPEG or PNG aerial/drone image")):
    """
    Accepts a JPEG or PNG image upload and returns oil spill detections.

    Each detection includes:
    - **cls** — spill type: `rainbow`, `sheen`, or `truecolor`
    - **confidence** — model confidence score (0–1)
    - **bbox** — bounding box coordinates [x1, y1, x2, y2] in pixels
    - **area_m2** — estimated real-world spill area in square metres

    The `total_area_m2` field sums all detected spill areas in the image,
    giving an immediate estimate of the total affected surface area.
    """
    # --- Model availability check ---
    if _model is None:
        raise HTTPException(
            status_code = 503,
            detail      = "Model not loaded. Check server logs for details.",
        )

    # --- Content type validation ---
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code = 415,
            detail      = f"Unsupported file type '{file.content_type}'. "
                          f"Accepted: {ALLOWED_TYPES}",
        )

    # --- File size validation ---
    contents = await file.read()
    size_mb  = len(contents) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code = 413,
            detail      = f"File too large ({size_mb:.1f} MB). Max: {MAX_FILE_SIZE_MB} MB",
        )

    # --- Decode image from bytes ---
    np_arr = np.frombuffer(contents, np.uint8)
    image  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code = 422,
            detail      = "Could not decode image. Ensure the file is a valid JPEG or PNG.",
        )

    # --- Save to a temp file for predict_image() ---
    # predict_image() expects a file path; we write to /tmp to avoid
    # persisting user uploads on the server.
    tmp_path = Path("runs/predictions/tmp_upload.jpg")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_bytes(contents)

    # --- Run inference ---
    logger.info(f"Running inference on: {file.filename} ({size_mb:.2f} MB)")
    t0     = time.perf_counter()
    result = predict_image(
        image_path       = str(tmp_path),
        weights          = str(WEIGHTS_PATH),
        conf             = DEFAULT_CONF,
        save             = False,   # don't write to disk in API mode
        metres_per_pixel = METRES_PER_PIXEL,
    )
    inference_ms = round((time.perf_counter() - t0) * 1000, 1)

    # --- Clean up temp file ---
    tmp_path.unlink(missing_ok=True)

    logger.info(
        f"Done: {len(result['detections'])} detections, "
        f"{result['total_area_m2']} m², {inference_ms}ms"
    )

    # --- Build response ---
    detections = [
        Detection(
            id         = d["id"],
            cls        = d["class"],
            confidence = d["confidence"],
            bbox       = d["bbox"],
            area_m2    = d["area_m2"],
        )
        for d in result["detections"]
    ]

    # Encode annotated image as base64 so the dashboard can display it directly
    annotated_bgr  = result["annotated"]
    _, buffer      = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    annotated_b64  = base64.b64encode(buffer).decode("utf-8")

    return PredictResponse(
        filename        = file.filename or "unknown",
        detections      = detections,
        total_area_m2   = result["total_area_m2"],
        inference_ms    = inference_ms,
        model           = WEIGHTS_PATH.name,
        annotated_image = annotated_b64,
    )

@app.get(
    "/",
    response_class    = HTMLResponse,
    summary           = "Web dashboard",
    tags              = ["monitoring"],
    include_in_schema = False,
    )

async def dashboard():
    """
    Serves the visual web dashboard for interactive oil spill detection.
    Allows users to upload an image and see annotated results with a
    detection table and spill area estimates.
    """
    html_path = ROOT / "api" / "dashboard.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))