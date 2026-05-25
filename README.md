# Oil Spill Detection & Segmentation

> End-to-end computer vision system for detecting, classifying, and estimating
> the surface area of oil spills in aerial and drone imagery using YOLOv8
> instance segmentation.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-segmentation-green)
![FastAPI](https://img.shields.io/badge/FastAPI-1.0-teal)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![mAP50](https://img.shields.io/badge/Mask%20mAP50-0.772-brightgreen)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-yellow?style=flat-square&logo=huggingface)](https://emakporpaul-oil-spill-detection.hf.space)

---

## What this project does

Oil spills are one of the most damaging environmental incidents affecting
marine ecosystems. Rapid detection and accurate area estimation are critical
for deploying the right cleanup response.

This system takes a single drone or aerial image and returns:

- **Spill type** — Rainbow, Sheen, or True Color (maps to oil thickness)
- **Confidence score** — how certain the model is per detection
- **Pixel-level segmentation mask** — exact spill boundaries, not just boxes
- **Estimated surface area** — in square metres, derived from drone altitude
- **Severity rating** — Minor / Moderate / Severe based on total area
- **Cleanup recommendation** — specific response method per spill type

What traditionally required a trained environmental scientist reviewing footage
manually — a process that could take hours — this system does in under one
second.

## Research context

Oil spills remain one of the most destructive environmental disasters, threatening
marine ecosystems, coastal economies, wildlife habitats, and human health.
Even small spills can spread rapidly across the ocean surface, contaminate
vast areas, and require extensive resources for cleanup and containment.

Traditional detection approaches — manual inspection of satellite imagery,
rule-based thresholding, and classical machine learning classifiers — are
limited by:

- Environmental variability (wave patterns, cloud shadows, sun glint)
- Slow manual evaluation that delays emergency response
- Poor generalisation across different sensors and geographic regions
- Inability to distinguish oil thickness without expert analysis

Deep learning, and specifically **instance segmentation**, addresses these
limitations by learning pixel-level spatial features that distinguish oil
slicks from water — including colour gradients, texture discontinuities,
and shape patterns that vary by spill type and thickness.

This project implements **YOLOv8 instance segmentation** — a single-stage
real-time approach — rather than the two-stage U-Net + classifier pipelines
common in academic literature. This gives:

- **Faster inference** — sub-second on CPU, ~14ms on GPU
- **Richer output** — per-instance masks, not just semantic regions
- **Three-class thickness classification** in a single forward pass
- **Direct area estimation** from mask pixel counts
---

## System architecture

```
Drone Image (JPEG/PNG)
        │
        ▼
┌─────────────────────┐
│   FastAPI endpoint  │  POST /predict
│   api/main.py       │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  YOLOv8s-seg model  │  Instance segmentation
│  runs/segment/      │  3 classes · 640×640
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Inference pipeline │  src/predict.py
│  + Area estimation  │  src/utils.py
└────────┬────────────┘
         │
         ▼
JSON response + base64 annotated image
{
  detections: [...],
  total_area_m2: 539.33,
  severity: "moderate",
  annotated_image: "base64..."
}
```

---

## Model performance

| Metric | Score |
|---|---|
| Mask mAP50 | **0.772** |
| Mask mAP50-95 | 0.504 |
| Box mAP50 | 0.806 |
| Box mAP50-95 | 0.609 |

**Per-class breakdown:**

| Class | Mask mAP50 | Description |
|---|---|---|
| rainbow | 0.995 | Thin iridescent film < 0.3 microns |
| truecolor | 0.909 | Thick continuous layer > 5 microns |
| sheen | 0.411 | Thin film 0.3–5 microns |

> `sheen` is the hardest class — thin optical films with low contrast
> boundaries. This is consistent with published results on oil spill datasets.

---

## Project structure

```
oil_spill_detection/
├── api/
│   ├── main.py          # FastAPI application — /health + /predict + /dashboard
│   └── dashboard.html   # Web dashboard — upload, detect, visualise
├── configs/
│   ├── yolov8s.yaml     # Baseline training config (50 epochs, SGD)
│   └── yolov8m.yaml     # Production training config (100 epochs, AdamW)
├── data/
│   └── raw/             # Downloaded dataset (git-ignored)
├── notebooks/
│   ├── 01_eda.ipynb         # Exploratory data analysis
│   ├── 02_train.ipynb       # Google Colab training notebook
│   └── 03_evaluate.ipynb    # Evaluation, metrics, visualisations
├── runs/
│   └── segment/
│       └── yolov8s_baseline/
│           └── yolov8s_best.pt   # Trained weights (git-ignored)
├── src/
│   ├── dataset.py   # Dataset download and validation
│   ├── predict.py   # Inference pipeline + area estimation
│   ├── train.py     # Training script (local/Colab)
│   └── utils.py     # Mask rendering, area estimation, helpers
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Quick start

### 1. Clone and set up environment

```bash
git clone https://github.com/Emakporpaul/oil-spill-detection.git
cd oil-spill-detection

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
```

### 2. Add your credentials

Create a `.env` file:

```
ROBOFLOW_API_KEY=YQ02J3NwbND7LA298wtr
PROJECT_NAME=oil-spill-segmentation
WORKSPACE=emakpor-paul
```

### 3. Download the dataset

```bash
python src/dataset.py
```

### 4. Run the API locally

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` for the dashboard.
Open `http://localhost:8000/docs` for the Swagger API docs.

### 5. Run with Docker

```bash
docker build -t oil-spill-api .
docker run -p 8000:8000 oil-spill-api
```

---

## API reference

### `GET /health`

Returns service status and model metadata.

```json
{
  "status": "ok",
  "model_loaded": true,
  "weights": "yolov8s_best.pt",
  "classes": ["rainbow", "sheen", "truecolor"]
}
```

### `POST /predict`

Upload a JPEG or PNG image. Returns detections with area estimates and
a base64-encoded annotated image.

```bash
curl -X POST "http://localhost:8000/predict"
     -F "file=@your_image.jpg"
```

**Response:**

```json
{
  "filename": "drone_image.jpg",
  "detections": [
    {
      "id": 0,
      "cls": "truecolor",
      "confidence": 0.87,
      "bbox": [120.5, 45.2, 380.1, 290.8],
      "area_m2": 2847.5
    }
  ],
  "total_area_m2": 2847.5,
  "inference_ms": 540.2,
  "model": "yolov8s_best.pt",
  "annotated_image": "<base64 string>"
}
```

---

## Training

Training was done on Google Colab (Tesla T4 GPU, ~12 minutes for 50 epochs).
Open `notebooks/02_train.ipynb` in Colab and run all cells.

**Key training decisions:**

- Started with `yolov8s-seg` (small) as baseline — fast iteration
- `amp=False` — required for PyTorch 2.10+ compatibility
- Heavy augmentation (mosaic, flipud, fliplr, HSV) — compensates for small dataset (212 training images)
- MLflow experiment tracking — every run logged with hyperparams and metrics

---

## Real-world deployment notes

**Area estimation accuracy** depends on drone altitude and camera FOV.
The default `metres_per_pixel = 0.15` assumes:
- Drone altitude: ~100m
- Horizontal FOV: ~84°
- Image size: 640×640px

For accurate field deployment, calibrate `METRES_PER_PIXEL` in `api/main.py`
based on your specific drone and altitude.

**Severity thresholds:**

| Level | Total Area | Response |
|---|---|---|
| 🟢 Minor | < 500 m² | Monitor and assess |
| 🟡 Moderate | 500–5,000 m² | Activate response team |
| 🔴 Severe | > 5,000 m² | Full emergency response |

---

## Tech stack

| Component | Technology |
|---|---|
| Model | YOLOv8s-seg (Ultralytics) |
| Training | Google Colab T4 GPU |
| Experiment tracking | MLflow |
| API | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS |
| Containerisation | Docker |
| Dataset | Roboflow Universe |
| Language | Python 3.10 |

---

## Author

**Paul Emakpor**
AI/ML Engineer · Computer Vision · MLOps

---

## License

MIT License — see `LICENSE` for details.