# Use PyTorch official image; override BASE_IMAGE for CPU-only builds
ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install Python dependencies (PyTorch already in base image)
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code (done last for better layer caching)
COPY src ./src
COPY data_generation ./data_generation
COPY model_artifacts ./model_artifacts
COPY test_files ./test_files

ENTRYPOINT ["python", "src/inference.py"]
