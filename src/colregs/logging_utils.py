"""Lightweight logging helpers for the COLREGs project."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Optional

import torch

try:
    import psutil  # type: ignore
except Exception:  # noqa: BLE001
    psutil = None


def _default_level() -> int:
    env_level = os.environ.get("COLREGS_LOG_LEVEL", "").upper()
    if env_level in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        return getattr(logging, env_level)
    return logging.INFO


def _configure_root(level: int) -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def get_logger(name: Optional[str] = None) -> logging.Logger:
    level = _default_level()
    _configure_root(level)
    logger = logging.getLogger(name or "colregs")
    logger.setLevel(level)
    return logger


def snapshot_resources(label: str) -> dict[str, object]:
    """
    Capture a lightweight snapshot of system/GPU state for benchmarking.
    CPU and RAM are collected if psutil is available; GPU metrics via torch.cuda.
    """
    snapshot: dict[str, object] = {"label": label, "timestamp": datetime.utcnow().isoformat()}

    if psutil:
        vm = psutil.virtual_memory()
        snapshot.update(
            {
                "cpu_percent": psutil.cpu_percent(interval=0.0),
                "ram_used_mb": round(vm.used / (1024 * 1024), 1),
                "ram_total_mb": round(vm.total / (1024 * 1024), 1),
            }
        )
    else:
        snapshot.update({"cpu_percent": None, "ram_used_mb": None, "ram_total_mb": None})

    if torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info()
            used = total - free
            snapshot.update(
                {
                    "gpu_total_mb": round(total / (1024 * 1024), 1),
                    "gpu_used_mb": round(used / (1024 * 1024), 1),
                    "gpu_free_mb": round(free / (1024 * 1024), 1),
                }
            )
        except Exception:  # noqa: BLE001
            snapshot.update({"gpu_total_mb": None, "gpu_used_mb": None, "gpu_free_mb": None})
    else:
        snapshot.update({"gpu_total_mb": None, "gpu_used_mb": None, "gpu_free_mb": None})

    return snapshot


def summarize_snapshots(snapshots: list[dict[str, object]]) -> str:
    """Return a concise multi-line summary of benchmark snapshots."""
    if not snapshots:
        return "No snapshots recorded."

    def fmt_mb(val):
        return f"{val:.1f} MB" if isinstance(val, (int, float)) else "n/a"

    lines = ["label | cpu% | ram used / total | gpu used / total"]
    for snap in snapshots:
        label = snap.get("label", "?")
        cpu = snap.get("cpu_percent")
        ram_used = snap.get("ram_used_mb")
        ram_total = snap.get("ram_total_mb")
        gpu_used = snap.get("gpu_used_mb")
        gpu_total = snap.get("gpu_total_mb")

        cpu_str = f"{cpu:.1f}%" if isinstance(cpu, (int, float)) else "n/a"
        ram_str = f"{fmt_mb(ram_used)} / {fmt_mb(ram_total)}"
        gpu_str = f"{fmt_mb(gpu_used)} / {fmt_mb(gpu_total)}"
        lines.append(f"{label} | {cpu_str} | {ram_str} | {gpu_str}")

    return "\n".join(lines)
