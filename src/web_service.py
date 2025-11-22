from __future__ import annotations

import asyncio
import base64
import os
import sys
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Ensure src/ is on the path when running under uvicorn
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from inference import (  # type: ignore  # noqa: E402
    GradCAM,
    collect_detections,
    determine_cam_targets,
    load_model,
    overlay_and_save_cam,
    prepare_windows,
)
from utils import (  # type: ignore  # noqa: E402
    TARGET_SAMPLE_RATE,
    humanize_label,
    load_class_mapping,
    pattern_label,
    repo_root,
    safe_load_audio,
)


ROOT = repo_root()
MODEL_PATH = ROOT / "model_artifacts/colregs_model.pth"
MAPPING_PATH = ROOT / "model_artifacts/class_mapping.json"
WEB_DIR = ROOT / "web"
DEFAULT_VIS_DIR = ROOT / "visualizations" / "web"
SAMPLES_DIR = ROOT / "sample_sounds"

app = FastAPI(
    title="COLREGs Whistle Classifier",
    description="Upload audio, run inference, and view Grad-CAM overlays.",
    version="1.0.0",
)

# Load model + class mapping once at startup (CPU-only, sequential processing)
idx_to_class = load_class_mapping(MAPPING_PATH)
model = load_model(MODEL_PATH, idx_to_class)
cam_helper = GradCAM(model)
model.eval()

# Ensure only one inference runs at a time (matches sequential UX)
processing_lock = asyncio.Lock()


def _resolve_vis_dir() -> Path:
    """
    Pick a writable visualization output directory.
    Falls back to /tmp if the repo path is not writable (e.g., read-only volume).
    """
    candidate = Path(os.environ.get("VIS_DIR", DEFAULT_VIS_DIR))
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except PermissionError:
        fallback = Path(tempfile.gettempdir()) / "colregs_visualizations" / "web"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


VIS_DIR = _resolve_vis_dir()


def _encode_image(path: Path) -> str:
    """Return a data URL for the given image file."""
    with path.open("rb") as fh:
        encoded = base64.b64encode(fh.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _serialize_detection(detection) -> Dict[str, Any]:
    """Convert Detection dataclass into a JSON-friendly dict."""
    span_start, span_end = detection.span
    return {
        "class_idx": detection.class_idx,
        "label": detection.label,
        "human_label": humanize_label(detection.label),
        "confidence": detection.confidence,
        "span_samples": detection.span,
        "span_seconds": [
            round(span_start / TARGET_SAMPLE_RATE, 2),
            round(span_end / TARGET_SAMPLE_RATE, 2),
        ],
        "window_idx": detection.window_idx,
        "pattern": pattern_label(detection.label),
    }


@app.get("/api/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/infer")
async def infer_audio(
    file: UploadFile = File(...), threshold: float = 0.3, window_stride: float = 10.0
) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is required.")

    suffix = Path(file.filename).suffix or ".wav"
    stem = Path(file.filename).stem or "audio"
    safe_stem = "".join(ch for ch in stem if ch.isalnum() or ch in ("-", "_"))[:32] or "audio"
    unique_name = f"{safe_stem}_{uuid.uuid4().hex[:8]}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="colregs_"))
    tmp_path = tmp_dir / f"{unique_name}{suffix}"

    try:
        contents = await file.read()
        tmp_path.write_bytes(contents)
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to store upload: {exc}") from exc

    try:
        waveform, sr = safe_load_audio(tmp_path)
        duration_sec = round(waveform.shape[1] / sr, 2) if sr else 0.0
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Could not read audio: {exc}") from exc

    try:
        input_tensor, spans = prepare_windows(waveform, sr, window_stride)
    except ValueError as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    VIS_DIR.mkdir(parents=True, exist_ok=True)

    async with processing_lock:
        # Keep gradients on for Grad-CAM
        output = model(input_tensor)
        probabilities = torch.sigmoid(output)
        max_probs, best_windows = torch.max(probabilities, dim=0)  # per class

        detections = collect_detections(max_probs, best_windows, idx_to_class, spans, threshold)
        cam_targets = determine_cam_targets(detections, probabilities, spans, idx_to_class)

        cam_payloads: List[Dict[str, Any]] = []
        for detection in cam_targets:
            window_waveform = input_tensor[detection.window_idx]
            mel_spec = model.mel_spectrogram(window_waveform)
            mel_db = model.amplitude_to_db(mel_spec).squeeze(0).cpu()

            class_score = output[detection.window_idx, detection.class_idx]
            cam = cam_helper.compute_cam(class_score)

            outfile = VIS_DIR / f"{tmp_path.stem}_class-{detection.label}_window{detection.window_idx}.png"
            overlay_and_save_cam(
                mel_db,
                cam.cpu(),
                outfile,
                title=f"[{detection.class_idx}] {humanize_label(detection.label)} ({detection.confidence*100:.1f}%)",
            )

            cam_payloads.append(
                {
                    **_serialize_detection(detection),
                    "image": _encode_image(outfile),
                    "filename": outfile.name,
                }
            )

        # Free leftover gradients between requests
        model.zero_grad(set_to_none=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    response: Dict[str, Any] = {
        "file_name": file.filename,
        "duration_seconds": duration_sec,
        "threshold": threshold,
        "window_stride": window_stride,
        "detections": [_serialize_detection(d) for d in detections],
        "cam_images": cam_payloads,
        "max_probabilities": [float(p) for p in max_probs.cpu()],
    }
    return JSONResponse(response)


@app.get("/")
async def serve_frontend() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found. Did you copy the web assets?")
    return FileResponse(index_path)


if WEB_DIR.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/api/sample-files")
async def list_sample_files() -> JSONResponse:
    """Return available sample audio files from the repo's test_files directory."""
    if not SAMPLES_DIR.exists():
        return JSONResponse({"files": []})
    wavs = sorted([p for p in SAMPLES_DIR.glob("*.wav") if p.is_file()])
    payload = [{"name": p.name, "size_bytes": p.stat().st_size} for p in wavs]
    return JSONResponse({"files": payload})


@app.get("/api/sample/{filename}")
async def get_sample_file(filename: str) -> FileResponse:
    """Serve a sample WAV from test_files with basic path safety."""
    safe_name = filename.replace("/", "").replace("\\", "")
    file_path = SAMPLES_DIR / safe_name
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    return FileResponse(file_path, media_type="audio/wav", filename=file_path.name)
