"""Small shared helpers: hardware reporting, check reporting, GIF writing, JSON IO."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np


def hardware_report() -> str:
    """Best-effort hardware summary using only the standard library + torch."""
    lines = [
        f"  os              {platform.platform()}",
        f"  machine         {platform.machine()}",
        f"  python          {sys.version.split()[0]}",
        f"  cpu count       {__import__('os').cpu_count()}",
    ]
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        lines.append(f"  ram total       {status.ullTotalPhys / 1e9:.1f} GB")
        lines.append(f"  ram available   {status.ullAvailPhys / 1e9:.1f} GB")
    except Exception:  # pragma: no cover - non-Windows / restricted environment
        lines.append("  ram             unavailable")
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            lines.append(f"  gpu             {props.name} ({props.total_memory / 1e9:.1f} GB)")
        else:
            lines.append("  gpu             none (CPU execution)")
    except Exception:  # pragma: no cover
        lines.append("  gpu             unavailable")
    return "\n".join(lines)


def check(name: str, passed: bool, detail: str = "") -> bool:
    """Print a single PASS/FAIL line and return the boolean."""
    status = "PASS" if passed else "FAIL"
    suffix = f"  [{detail}]" if detail else ""
    print(f"  [{status}] {name}{suffix}")
    return bool(passed)


def save_gif(frames: list[np.ndarray], path: str | Path, fps: int = 12) -> Path:
    """Write an animated GIF from uint8 HxWx3 frames using Pillow."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in frames]
    duration = max(1, int(1000 / fps))
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0)
    return path


def save_frames(frames: list[np.ndarray], out_dir: str | Path, prefix: str = "frame") -> list[Path]:
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(frames):
        p = out / f"{prefix}_{i:03d}.png"
        Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(p)
        paths.append(p)
    return paths


def write_json(payload: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_default), encoding="utf-8")
    return path


def _default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def write_csv(rows: list[dict], path: str | Path) -> Path:
    """Write a list of flat dicts to CSV (union of keys, stable order)."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    keys: list[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    return path
