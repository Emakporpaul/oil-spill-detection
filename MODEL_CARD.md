# Model Card — Oil Spill Segmentation (YOLOv8s-seg)

## Model details

| Field | Value |
|---|---|
| Model name | oil-spill-yolov8s-seg |
| Architecture | YOLOv8s instance segmentation |
| Version | 1.0.0 |
| Parameters | 10,494,617 |
| Input size | 640 × 640 px |
| Output | Segmentation masks + bounding boxes + class labels |
| Weights file | yolov8s_best.pt (21.3 MB) |
| Framework | Ultralytics 8.3.0 · PyTorch 2.10 |
| Author | Emakpor Paul |
| GitHub | https://github.com/emakporpaul |

---

## Intended use

### Primary use case
Automated detection and classification of oil spills in aerial and drone
imagery for environmental monitoring and emergency response coordination.

### Intended users
- Environmental response teams
- Coast guard and maritime authorities
- Drone operators conducting sea surface surveys
- Environmental researchers and analysts

### Out-of-scope uses
- Underwater imagery detection
- Satellite imagery (different resolution characteristics)
- Non-oil surface contamination (chemicals, algae)
- Real-time video without model optimisation

---

## Training data

| Property | Value |
|---|---|
| Dataset | Oil Spill Segmentation v1 (Roboflow Universe) |
| Source workspace | tim-4ijf0 |
| Total images | 249 |
| Train split | 212 images (85%) |
| Validation split | 24 images (10%) |
| Test split | 13 images (5%) |
| Annotation type | Instance segmentation polygons |
| Image format | JPEG · 640 × 640 px |

### Class distribution (training split)

| Class | Approx. Instances | Description |
|---|---|---|
| rainbow | ~25 | Thin iridescent film · < 0.3 microns |
| sheen | ~89 | Thin oil layer · 0.3–5 microns |
| truecolor | ~148 | Thick continuous oil · > 5 microns |

---

## Training configuration

```yaml
model:         yolov8s-seg.pt
epochs:        50
imgsz:         640
batch:         16
optimizer:     SGD
lr0:           0.01
momentum:      0.937
weight_decay:  0.0005
warmup_epochs: 3
mosaic:        1.0
fliplr:        0.5
flipud:        0.1
amp:           false
device:        0  # Tesla T4 on Google Colab
```

Training time: ~12 minutes on Tesla T4 GPU.

---

## Evaluation results

### Overall (validation split — 24 images)

| Metric | Score |
|---|---|
| Box mAP50 | 0.806 |
| Box mAP50-95 | 0.608 |
| Mask mAP50 | **0.772** |
| Mask mAP50-95 | 0.504 |
| Mask Precision | 0.899 |
| Mask Recall | 0.705 |
| Inference — CPU | ~556 ms/image |
| Inference — T4 GPU | ~14 ms/image |

### Per-class (validation split)

| Class | Box mAP50 | Mask mAP50 | Precision | Recall |
|---|---|---|---|---|
| rainbow | 0.995 | 0.995 | 0.990 | 1.000 |
| sheen | 0.500 | 0.411 | 0.735 | 0.316 |
| truecolor | 0.923 | 0.909 | 0.972 | 0.800 |

### Test set (13 images)

| Metric | Value |
|---|---|
| Total detections | 20 |
| Total estimated spill area | 46,334 m² |
| Images with zero detections | 2 |

---

## Limitations

**Sheen underperformance** — Mask mAP50 of 0.411 reflects the difficulty
of detecting thin iridescent films with low contrast. Addressed by collecting
more labelled sheen examples and retraining with yolov8m-seg.

**Small training set** — 212 images. Augmentation compensates but performance
on significantly different conditions (night, fog, shallow water) is unknown.

**Area estimation is approximate** — Default scale assumes 100m drone altitude.
Must be calibrated per deployment for accurate results.

**CPU latency** — 556ms per image. Suitable for batch processing.
GPU or ONNX/TensorRT export recommended for real-time deployment.

---

## Ethical considerations

This model is designed to assist human decision-making, not replace it.
All detections should be reviewed by a qualified environmental responder
before deploying cleanup resources.

The default confidence threshold of 0.25 prioritises recall over precision —
a missed spill carries higher environmental risk than a false alarm.

---

## Improvement roadmap

| Action | Expected gain |
|---|---|
| Collect more sheen examples | +0.15–0.20 sheen mAP50 |
| Train yolov8m-seg | +0.03–0.05 overall mAP50 |
| Export to ONNX / TensorRT | 10–40× inference speedup |
| Add SAR satellite imagery | Broader deployment scenarios |
| Fine-tune on regional data | Better localisation accuracy |

---

## Referenced literature

Ayyagari, V. S. (2025). Oil Spill Detection Using Deep Learning.
Preprints.org. DOI: 10.20944/preprints202512.0015.v1

---

## Citation

If you use this model or code in your work please cite:
Emakpor Paul (2026). Oil Spill Detection & Segmentation.
GitHub: https://github.com/emakporpaul/oil-spill-detection

---