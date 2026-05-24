# Dockerfile — Oil Spill Detection API
# Multi-stage approach:
#   Stage 1 (builder) — installs Python dependencies into a clean layer
#   Stage 2 (runtime) — copies only what's needed, keeping the image lean
# Build:  docker build -t oil-spill-api .
# Run:    docker run -p 8000:8000 oil-spill-api
# Test:   curl http://localhost:8000/health

# Stage 1 — dependency builder
FROM python:3.10-slim AS builder

WORKDIR /install

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --prefix=/install/deps --no-cache-dir \
    ultralytics==8.3.0 \
    fastapi \
    uvicorn \
    python-multipart \
    opencv-python-headless \
    numpy \
    Pillow \
    PyYAML \
    python-dotenv \
    pydantic


# Stage 2 — runtime image
FROM python:3.10-slim AS runtime

WORKDIR /app

# System libs needed at runtime by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder stage
COPY --from=builder /install/deps /usr/local

# Copy application source
COPY src/       ./src/
COPY api/       ./api/
COPY runs/segment/yolov8s_baseline/yolov8s_best.pt ./runs/segment/yolov8s_baseline/yolov8s_best.pt

# Create temp directory for image uploads
RUN mkdir -p /tmp

# Expose API port
EXPOSE 8000

# Health check — Docker will mark container unhealthy if this fails
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Start the FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]