from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


RUNS_DIR = Path(__file__).resolve().parents[1] / "data" / "runs"


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_run(
    source_path: Path,
    prepared: Any,
    detections: dict,
    rois: dict,
    metrics: dict,
    findings: list,
    analysis: dict,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / timestamp
    debug_dir = run_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    if source_path.exists():
        shutil.copy2(source_path, run_dir / source_path.name)

    if prepared.normalized_path is not None and prepared.normalized_path.exists():
        shutil.copy2(prepared.normalized_path, run_dir / "normalized.jpg")

    _write_json(run_dir / "detections.json", detections)
    _write_json(run_dir / "rois.json", rois)
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "findings.json", findings)
    _write_json(run_dir / "analysis.json", analysis)

    return run_dir
