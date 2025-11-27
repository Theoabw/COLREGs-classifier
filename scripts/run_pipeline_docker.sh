#!/usr/bin/env bash
# Run the full COLREGS pipeline inside Docker, auto-building image and enabling GPU if available.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_NAME="${COLREGS_IMAGE_NAME:-kongsberg_entry}"
BASE_IMAGE="${COLREGS_BASE_IMAGE:-}"
PLATFORM="${COLREGS_DOCKER_PLATFORM:-}"
BUILD_IMAGE=0
GPU_FLAG=()
GPU_READY=0

if [ "${1:-}" = "--build" ]; then
  BUILD_IMAGE=1
  shift
fi

cd "${ROOT_DIR}"

PIPELINE_ARGS=("$@")

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or not on PATH." >&2
  exit 1
fi

if [ "${BUILD_IMAGE}" -eq 1 ] || ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  echo "Building Docker image (${IMAGE_NAME})..."
  build_cmd=(docker build -t "${IMAGE_NAME}")
  if [ -n "${PLATFORM}" ]; then
    build_cmd+=(--platform "${PLATFORM}")
  fi
  if [ -n "${BASE_IMAGE}" ]; then
    build_cmd+=(--build-arg "BASE_IMAGE=${BASE_IMAGE}")
  fi
  
  # Pass host UID/GID to avoid root-owned files on Linux
  build_cmd+=(--build-arg "USER_ID=$(id -u)")
  build_cmd+=(--build-arg "GROUP_ID=$(id -g)")
  
  build_cmd+=("${ROOT_DIR}")
  "${build_cmd[@]}"
fi

# Detect GPU support
if command -v nvidia-smi >/dev/null 2>&1; then
  if docker run --help 2>/dev/null | grep -q -- "--gpus"; then
    if docker run --rm --gpus all --entrypoint true "${IMAGE_NAME}" >/dev/null 2>&1; then
      GPU_FLAG=(--gpus all)
      GPU_READY=1
    fi
  fi
  if [ "${GPU_READY}" -eq 0 ] && docker info 2>/dev/null | grep -q "Runtimes:.*nvidia"; then
    GPU_FLAG=(--runtime=nvidia)
    GPU_READY=1
  fi
  if [ "${GPU_READY}" -eq 0 ]; then
    echo "GPU detected but Docker lacks GPU support; continuing with CPU." >&2
  fi
fi

# Use Windows path if running under Git Bash; fallback to POSIX path.
if (cd "${ROOT_DIR}" && pwd -W >/dev/null 2>&1); then
  HOST_PWD=$(cd "${ROOT_DIR}" && pwd -W)
else
  HOST_PWD="${ROOT_DIR}"
fi

echo "Running pipeline inside Docker (image: ${IMAGE_NAME})..."
run_args=(--rm -it)
if [ -n "${PLATFORM}" ]; then
  run_args+=(--platform "${PLATFORM}")
fi
if [ "${#GPU_FLAG[@]}" -gt 0 ]; then
  run_args+=("${GPU_FLAG[@]}")
fi
run_args+=(-v "${HOST_PWD}:/workspace" -w /workspace --shm-size=8g --entrypoint python "${IMAGE_NAME}" src/run_full_pipeline.py)
docker run "${run_args[@]}" "${PIPELINE_ARGS[@]}"
