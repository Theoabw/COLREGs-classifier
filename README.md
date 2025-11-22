## Kongsberg Hackathon Submission

CNN-based COLREGs whistle classifier packaged for single-command inference + training inside Docker.

### Repository Layout
- `Dockerfile` – builds the single container judges will run.
- `requirements.txt` – Torch + torchaudio + pydub dependencies.
- `src/` – training + inference code (`inference.py`, `train.py`, shared `model.py` & `utils.py`).
- `data_generation/` – reproducible audio generation toolkit with source WAVs under `source_audio/`.
- `model_artifacts/` – committed `colregs_model.pth` and `class_mapping.json`.
- `test_files/` – tiny WAVs the judges can mount for smoke tests.
- `one_pager.pdf` – (not committed) add your own 1-page summary for submission.

### Build
```bash
docker build -t kongsberg_entry .
```

CPU-only build (smaller pull; uses PyTorch CPU runtime):
```bash
docker build -t kongsberg_entry:cpu --build-arg BASE_IMAGE=pytorch/pytorch:2.6.0-runtime .
```
Apple Silicon / ARM hosts: force the CUDA image to build/run under emulation with `COLREGS_DOCKER_PLATFORM=linux/amd64` (all helper scripts honor it), e.g.:
```bash
COLREGS_DOCKER_PLATFORM=linux/amd64 docker build -t kongsberg_entry .
```
Helper scripts `run_pipeline_docker.sh`, `run_pipeline_docker.bat`, and `docker_pipeline_alias.sh` respect `COLREGS_IMAGE_NAME` (default `kongsberg_entry`), `COLREGS_BASE_IMAGE`, and `COLREGS_DOCKER_PLATFORM` so you can target CPU/GPU tags and cross-platform builds consistently.

### Platform Notes
- Linux / macOS: run `./run_pipeline_docker.sh` (or `source docker_pipeline_alias.sh` for the `colregs_pipeline` function). Apple Silicon should export `COLREGS_DOCKER_PLATFORM=linux/amd64` for CUDA-based images.
- Windows (Command Prompt / PowerShell): use `run_pipeline_docker.bat`. The same env vars work: set `COLREGS_IMAGE_NAME`, `COLREGS_BASE_IMAGE`, or `COLREGS_DOCKER_PLATFORM` before running.
- WSL2: either use the Linux script inside WSL, or call the Windows `.bat` from Windows with the repo path mounted (the scripts already normalize the working directory for volume mounts).

### Inference (Priority #1)
Mount the test folder and pass an input WAV path:
```bash
docker run -v $(pwd)/test_files:/input kongsberg_entry /input/test_sample_1.wav
```
Output is always human readable:
```
Processing: /input/test_sample_1.wav
---------------------------------------
DETECTED SIGNAL: I am altering my course to STARBOARD
CONFIDENCE: 98.5%
---------------------------------------
```
Use your own recordings the same way (`/input/<file>.wav`).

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
./run_pipeline_docker.sh --clean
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
No public dataset was provided, so the `data_generation` folder is our “secret weapon”:
1. `python data_generation/create_clean_sources.py` builds horn + sea-noise ingredients (fade-out fix applied).
2. `python data_generation/generator_multilabel.py` creates 20s scenes with 0–3 vessels: realistic short/long/gap patterns, per-ship pitch/volume shifts, and random sea-noise backgrounds. Files are written to `dataset_multilabel/sample_<id>_labels_<c1>_<c2>.wav` (5k by default).
3. Legacy single-signal pipeline remains in `data_generation/generator.py` / `dataset_output/` but the training loop targets the multi-label generator by default.
Point `src/train.py` at `dataset_multilabel` to retrain from scratch.

### Model & Interpretability
- Architecture: `AudioResNet` (ResNet-18 backbone) with on-device MelSpectrogram + AmplitudeToDB front-end, 12 logits for multi-label COLREGs classes. Frequency/time masking applied during training.
- Interpretability: `src/inference.py --save-cam-dir <folder>` saves Grad-CAM overlays for detected/top classes on the mel spectrogram.

### Notes for Judges
- `model_artifacts/colregs_model.pth` is committed and synced with `class_mapping.json` (12 classes: background + 11 COLREGs signals).
- Requirements stay small; Docker image installs `ffmpeg` + `libsndfile1` only. GPU is optional; everything runs on CPU.
- Optional helpers: `data_generation/create_dummy_sources.py` (NumPy tone generator), `src/utils.py` (audio preprocessing/shared transforms).
