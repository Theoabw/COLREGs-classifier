# syntax=docker/dockerfile:1.4

# Use PyTorch official image; override BASE_IMAGE for CPU-only builds
ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Create a non-root user to match host permissions (optional but recommended for Linux)
ARG USER_ID=1000
ARG GROUP_ID=1000
RUN groupadd -g ${GROUP_ID} appuser || true && \
    useradd -m -u ${USER_ID} -g ${GROUP_ID} -s /bin/bash appuser || true

WORKDIR /app

# Copy and install Python dependencies (PyTorch already in base image)
COPY requirements.txt ./  
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src ./src
COPY data_generation ./data_generation
COPY model_artifacts ./model_artifacts
COPY web ./web

# Optionally include local test/sample audio if present (non-fatal if absent)
RUN --mount=type=bind,source=test_files,target=/mnt/test_files,readonly,optional=true \
    --mount=type=bind,source=sample_sounds,target=/mnt/sample_sounds,readonly,optional=true \
    mkdir -p /app/test_files /app/sample_sounds && \
    if [ -d /mnt/test_files ]; then cp -r /mnt/test_files/. /app/test_files/; fi && \
    if [ -d /mnt/sample_sounds ]; then cp -r /mnt/sample_sounds/. /app/sample_sounds/; fi

# Ensure the non-root user owns the app directory
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

ENTRYPOINT ["python", "src/inference.py"]
