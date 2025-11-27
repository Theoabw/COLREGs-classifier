# Source this file to get a shell function that builds (if needed) and runs the full pipeline inside Docker.

# Clear any existing alias/function to avoid conflicts on zsh/bash
unset -f colregs_pipeline 2>/dev/null || true
unalias colregs_pipeline 2>/dev/null || true

colregs_pipeline() {
  local script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  local root_dir="$(cd "${script_dir}/.." && pwd)"
  local image_name="${COLREGS_IMAGE_NAME:-kongsberg_entry}"
  local base_image="${COLREGS_BASE_IMAGE:-}"
  local platform="${COLREGS_DOCKER_PLATFORM:-}"
  local gpu_flag=()
  local gpu_ready=0
  local build_cmd=(docker build -t "${image_name}")

  if [ -n "${platform}" ]; then
    build_cmd+=(--platform "${platform}")
  fi
  if [ -n "${base_image}" ]; then
    build_cmd+=(--build-arg "BASE_IMAGE=${base_image}")
  fi
  build_cmd+=("${root_dir}")

  # Build image if it does not exist or if --build is passed
  if [ "$1" = "--build" ]; then
    shift
    "${build_cmd[@]}"
  else
    if ! docker image inspect "${image_name}" >/dev/null 2>&1; then
      echo "Image ${image_name} not found. Building..."
      "${build_cmd[@]}"
    fi
  fi

  # Enable GPU if available; prefer --gpus, fall back to --runtime=nvidia
  if command -v nvidia-smi >/dev/null 2>&1; then
    if docker run --help 2>/dev/null | grep -q -- "--gpus"; then
      # Probe whether daemon actually accepts --gpus
      if docker run --rm --gpus all --entrypoint true "${image_name}" >/dev/null 2>&1; then
        gpu_flag=(--gpus all)
        gpu_ready=1
      fi
    fi
    if [ "${gpu_ready}" -eq 0 ] && docker info 2>/dev/null | grep -q "Runtimes:.*nvidia"; then
      gpu_flag=(--runtime=nvidia)
      gpu_ready=1
    fi
    if [ "${gpu_ready}" -eq 0 ]; then
      echo "GPU detected but Docker lacks GPU support; running on CPU." >&2
    fi
  fi

  local run_args=(--rm -it)
  if [ -n "${platform}" ]; then
    run_args+=(--platform "${platform}")
  fi
  if [ "${#gpu_flag[@]}" -gt 0 ]; then
    run_args+=("${gpu_flag[@]}")
  fi
  run_args+=(-v "${root_dir}":/workspace -w /workspace --entrypoint python "${image_name}" src/run_full_pipeline.py)

  docker run "${run_args[@]}" "$@"
}
