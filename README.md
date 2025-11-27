## Kongsberg Hackathon Submission

CNN-based COLREGs whistle classifier packaged for single-command inference + training inside Docker.

### Repository Layout
- `Dockerfile` - builds the single container judges will run.
- `requirements.txt` - Torch + torchaudio + pydub dependencies.
- `src/` - Python package code (`colregs` package + CLI wrappers in `train.py` / `inference.py` / `evaluate.py`).
- `scripts/` - user-facing launcher scripts for Docker pipelines and prediction (POSIX + Windows).
- `tools/` - local helper utilities (CUDA probe, test-audio generators).
- `data_generation/` - reproducible audio generation toolkit with source WAVs under `source_audio/`.
- `model_artifacts/` - committed `colregs_model.pth` and `class_mapping.json`.
- `test_files/` - tiny WAVs the judges can mount for smoke tests.
- `one_pager.pdf` - (not committed) add your own 1-page summary for submission.

### Logging
- Set `COLREGS_LOG_LEVEL=DEBUG` to see detailed pipeline progress (default: INFO).
- Docker scripts surface logs from inside the container so you can track generation/training steps.

### Class Mappings
The model classifies audio into one of 12 categories (0-11). Here is the meaning of each class:

| ID | Class Name | Meaning / Signal |
| :--- | :--- | :--- |
| **0** | `background` | No whistle detected (background / ambient) |
| **1** | `alter_starboard` | I am altering my course to STARBOARD |
| **2** | `alter_port` | I am altering my course to PORT |
| **3** | `astern` | Engines operating ASTERN propulsion |
| **4** | `turn_starboard` | I intend to OVERTAKE on your STARBOARD side |
| **5** | `turn_port` | I intend to OVERTAKE on your PORT side |
| **6** | `doubt_danger` | I doubt your intentions — DANGER signal |
| **7** | `underway` | I am underway and making way |
| **8** | `nuc_maneuver` | I am a NUC vessel — MANEUVER WITH CAUTION |
| **9** | `overtake_stbd` | Requesting to overtake on your STARBOARD side |
| **10** | `overtake_port` | Requesting to overtake on your PORT side |
| **11** | `agree_overtake` | Agreement: you may overtake as requested |

### Build
The Docker build process is now platform-agnostic and handles file permissions automatically.

```bash
# Linux / macOS
./scripts/run_pipeline_docker.sh --build

# Windows
scripts\run_pipeline_docker.bat --build
```

Manual build (if needed):
```bash
# Linux (passes host UID/GID to fix permissions)
docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t kongsberg_entry .

# Windows / Mac
docker build -t kongsberg_entry .
```

### Platform Notes
- **Linux**: The helper script `./scripts/run_pipeline_docker.sh` automatically passes your user ID to the container. This ensures that any files generated (datasets, models) are owned by you, not `root`.
- **Windows**: Use `scripts\run_pipeline_docker.bat`. It defaults to a standard user ID (1000), which works seamlessly with Docker Desktop's file sharing.
- **Apple Silicon**: The scripts automatically detect your architecture. If you need to force a specific platform (e.g., for CUDA emulation), set `COLREGS_DOCKER_PLATFORM=linux/amd64`.
- **CPU Support**: The project is fully compatible with CPU-only environments (e.g., standard Linux servers). It automatically detects if a GPU is missing and falls back to CPU.

### Quick Start Aliases
We provide convenient scripts for common tasks:

**1. Train Pipeline (Generate -> Train)**
```bash
# Windows
scripts\train_pipeline.bat

# Linux / macOS
./scripts/train_pipeline.sh

# To push GPU harder (more loader workers/prefetch, TF32 on CUDA):
./scripts/train_pipeline.sh --throughput

# Control dataset caching:
#   --dataset-cache auto|disk|ram|gpu
#     auto: prefer GPU cache if available (fallback to RAM then disk)
#     ram: preload waveforms into CPU RAM
#     gpu: preload waveforms into GPU memory (fallback will be logged if OOM)
#     disk: stream from disk (default when auto falls back)
# System snapshots: add -b / --system-benchmark to log resource usage before/mid/after training.
```

**2. Predict (Inference)**
```bash
# Windows
scripts\predict.bat path\to\audio.wav

# Linux / macOS
./scripts/predict.sh path/to/audio.wav
```

### Inference (Manual)
Mount the test folder and pass an input WAV path:
```bash
docker run -v $(pwd)/test_files:/input kongsberg_entry /input/test_sample_1.wav
```
Output is always human readable:
```
Processing: /input/test_sample_1.wav
---------------------------------------
DETECTED [Class 1]: I am altering my course to STARBOARD (98.5%) [0.0s-6.0s]
Grad-CAM saved to: /visualizations/test_sample_1_class-1_alter_starboard_window0.png
---------------------------------------
```
Use your own recordings the same way (`/input/<file>.wav`).

**Visualizations**: The `predict` scripts automatically save Grad-CAM heatmaps to the `visualizations/` folder in your project root. These images show exactly which part of the spectrogram the model focused on.

CLI knobs (for local runs: `python src/inference.py <file>.wav ...`):
- `--threshold` (default 0.3) – per-class confidence cutoff.
- `--window-stride` (default 10s) – sliding stride when audio exceeds the 20s model window.
- `--save-cam-dir <folder>` – saves Grad-CAM overlays for the detected/top class to help interpret predictions.

### Training (Priority #2)
Mount your dataset so the container sees it at `/training_data`:
```bash
docker run \
  -v $(pwd)/dataset_output:/training_data \
  --entrypoint python \
  kongsberg_entry \
  src/train.py --data_dir /training_data --output_dir /app/model_artifacts
```
- `src/train.py` automatically splits train/val, reports accuracy, and rewrites `model_artifacts/colregs_model.pth`.
- Override `--epochs`, `--batch-size`, and `--lr` if needed.
- Defaults: 50 epochs, batch size 128, Adam + BCEWithLogitsLoss with LR scheduler.
- Multi-label aware loader: understands per-class folders (e.g., `dataset_output/0_background/*.wav`) and mixtures named like `sample_0001_labels_2_9.wav` (labels embedded in filename). Missing labels default to background class 0.

### Full Pipeline (Generate -> Train -> Evaluate)
One command runs the entire workflow with 100 training epochs by default:
```bash
./scripts/run_pipeline_docker.sh --clean
# Short flags also work:
# -c (clean), -g (skip generation), -t (skip training), -e (skip eval)
```
- Generates fresh source horns/backgrounds, builds a synthetic multi-label dataset to `dataset_multilabel/`, trains, then evaluates on the generated set — all inside Docker with GPU if available.
- Override knobs passed through to `src/run_full_pipeline.py`: `--epochs`, `--num-samples`, `--data-dir` (dataset target), `--output-dir` (model artifacts), `--skip-generation`, `--skip-training`, `--skip-eval`. Add `--build` to force image rebuild.

### Evaluation
To score a trained model against a labeled folder, run:
```bash
python src/evaluate.py --data_dir dataset_multilabel
```
Flags mirror `train.py` (`--model-path`, `--mapping-path`, `--batch-size`, `--num-workers`, `--threshold`) so you can point at custom checkpoints. The script prints a multilabel classification report plus per-class confusion stats (TP/FP/FN/TN).

### Data Generation Story
### Data Generation Story
No public dataset was provided, so the `data_generation` folder is our secret weapon:
1. `python data_generation/create_clean_sources.py` builds 4 diverse synthetic horns (Low, High, Mid, Chord) + sea-noise ingredients.
2. `python data_generation/generator_multilabel.py` creates 20s scenes with 0-3 vessels: realistic short/long/gap patterns, per-ship pitch/volume shifts, and random sea-noise backgrounds. Files are written to `dataset_multilabel/sample_<id>_labels_<c1>_<c2>.wav` (5k by default).
3. Legacy single-signal pipeline remains in `data_generation/generator_single.py` / `dataset_output/` but the training loop targets the multi-label generator by default.
Point `src/train.py` at `dataset_multilabel` to retrain from scratch.
### Model & Interpretability
- Architecture: `AudioResNet` (ResNet-18 backbone) with on-device MelSpectrogram + AmplitudeToDB front-end, 12 logits for multi-label COLREGs classes. Frequency/time masking applied during training.
- Interpretability: `src/inference.py --save-cam-dir <folder>` saves Grad-CAM overlays for detected/top classes on the mel spectrogram.

### Notes for Judges
- `model_artifacts/colregs_model.pth` is committed and synced with `class_mapping.json` (12 classes: background + 11 COLREGs signals).
- Requirements stay small; Docker image installs `ffmpeg` + `libsndfile1` only. GPU is optional; everything runs on CPU.
- Optional helpers: `data_generation/create_dummy_sources.py` (NumPy tone generator), `src/utils.py` (audio preprocessing/shared transforms).
