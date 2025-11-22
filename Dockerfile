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
COPY test_files ./test_files
COPY sample_sounds ./sample_sounds

# Ensure the non-root user owns the app directory
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

ENTRYPOINT ["python", "src/inference.py"]
