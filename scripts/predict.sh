#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: ./predict.sh <path_to_wav_file> [options]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INPUT_FILE="$(realpath "$1")"
INPUT_DIR="$(dirname "$INPUT_FILE")"
INPUT_NAME="$(basename "$INPUT_FILE")"
shift

IMAGE_NAME="${COLREGS_IMAGE_NAME:-kongsberg_entry}"

# Check if image exists
if ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
    echo "Image ${IMAGE_NAME} not found. Building..."
    "${SCRIPT_DIR}/run_pipeline_docker.sh" --build --skip-generation --skip-training --skip-eval
fi

echo "Predicting on: ${INPUT_NAME}"
docker run --rm -it \
  -v "${INPUT_DIR}:/input" \
  -v "${ROOT_DIR}/model_artifacts:/app/model_artifacts" \
  -v "${ROOT_DIR}/visualizations:/visualizations" \
  -v "${ROOT_DIR}/src:/app/src" \
  --shm-size=8g \
  "${IMAGE_NAME}" \
  "/input/${INPUT_NAME}" --save-cam-dir /visualizations "$@"
