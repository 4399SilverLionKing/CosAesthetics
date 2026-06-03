from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2


RUNS_DIR = Path(__file__).resolve().parents[1] / "data" / "runs"


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_rgb_image(path: Path, image_rgb: Any) -> None:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), image_bgr)


def _crop_roi(image_rgb: Any, roi: list[int] | None) -> Any | None:
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    if x2 <= x1 or y2 <= y1:
        return None
    return image_rgb[y1:y2, x1:x2]


def save_run(
    source_path: Path,
    prepared: Any,
    detections: dict,
    rois: dict,
    metrics: dict,
    findings: list,
    analysis: dict,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = RUNS_DIR / timestamp
    debug_dir = run_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    if source_path.exists():
        shutil.copy2(source_path, run_dir / source_path.name)

    _write_rgb_image(run_dir / "normalized.jpg", prepared.image_rgb)

    _write_json(run_dir / "detections.json", detections)
    _write_json(run_dir / "rois.json", rois)
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "findings.json", findings)
    analysis["output"] = {"run_dir": str(run_dir)}
    _write_json(run_dir / "analysis.json", analysis)

    for name, roi in rois.items():
        cropped = _crop_roi(prepared.image_rgb, roi)
        if cropped is not None:
            _write_rgb_image(debug_dir / f"{name}.jpg", cropped)

    return run_dir
