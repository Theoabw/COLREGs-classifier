## Kongsberg Hackathon Submission

CNN-based COLREGs whistle classifier packaged for single-command inference + training inside Docker.

### Repository Layout
- `Dockerfile` – builds the single container judges will run.
- `requirements.txt` – Torch + torchaudio + pydub dependencies.
- `src/` – training + inference code (`inference.py`, `train.py`, shared `model.py` & `utils.py`).
- `data_generation/` – reproducible audio generation toolkit with source WAVs under `source_audio/`.
- `model_artifacts/` – committed `colregs_model.pth` and `class_mapping.json`.
- `test_files/` – tiny WAVs the judges can mount for smoke tests.
- `one_pager.pdf` – 1-page strategy summary.

### Build
```bash
docker build -t kongsberg_entry .
```

CPU-only build (smaller pull; uses PyTorch CPU runtime):
```bash
docker build -t kongsberg_entry:cpu --build-arg BASE_IMAGE=pytorch/pytorch:2.6.0-runtime .
```
Helper scripts `run_pipeline_docker.sh` and `docker_pipeline_alias.sh` respect `COLREGS_IMAGE_NAME` (default `kongsberg_entry`) so you can target the CPU tag when needed; set `COLREGS_BASE_IMAGE` to propagate a different base image into their auto-build step.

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
- The dataset loader now understands both per-class folders (e.g., `dataset_output/0_background/*.wav`) and multi-label mixtures named like `sample_0001_labels_2_9.wav`.

### Full Pipeline (Generate -> Train -> Evaluate)
One command runs the entire workflow with 100 training epochs by default:
```bash
python src/run_full_pipeline.py --clean
```
- Generates fresh source horns/backgrounds, builds a synthetic multi-label dataset, trains, then evaluates on the generated set.
- Override knobs: `--epochs`, `--num-samples`, `--data-dir` (dataset target), `--output-dir` (model artifacts), `--skip-generation`, `--skip-training`, `--skip-eval`.

### Evaluation
To score a trained model against a labeled folder, run:
```bash
python src/evaluate.py --data_dir dataset_output
```
Flags mirror `train.py` (`--model-path`, `--mapping-path`, `--batch-size`, `--num-workers`) so you can point at custom checkpoints. The script prints a single accuracy percentage for the entire dataset.

### Data Generation Story
No public dataset was provided, so the `data_generation` folder is our “secret weapon”:
1. `python data_generation/create_clean_sources.py` builds horn + sea-noise ingredients (fade-out fix applied).
2. `python data_generation/generator.py` composes 12 COLREGs classes (short/long/gap patterns) into `dataset_output/<class>/...wav`.
3. Point `src/train.py` at `dataset_output` to retrain from scratch.
The README plus scripts document the full data pipeline so judges can regenerate 5,000+ samples on demand.

### Notes for Judges
- `model_artifacts/colregs_model.pth` is committed and synced with `class_mapping.json`.
- Requirements stay tiny—CPU inference only.
- `requirements.txt` already includes torch, torchaudio, pydub, numpy, scipy, and soundfile; Dockerfile installs `ffmpeg` + `libsndfile1`.
- Optional helpers: `data_generation/create_dummy_sources.py` (NumPy tone generator) and `src/utils.py` for shared audio preprocessing.
