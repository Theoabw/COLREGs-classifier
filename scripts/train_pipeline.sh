#!/usr/bin/env bash
# Wrapper to run the generation and training pipeline.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
"${SCRIPT_DIR}/run_pipeline_docker.sh" --skip-eval "$@"
