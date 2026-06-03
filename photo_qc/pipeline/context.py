from __future__ import annotations

from dataclasses import dataclass

from pipeline.preprocess import PreparedImage


@dataclass(frozen=True)
class AnalysisContext:
    prepared: PreparedImage
    detections: dict
    rois: dict
