from __future__ import annotations

from pipeline.context import AnalysisContext


class ExposureMetrics:
    name = "exposure"

    def compute(self, context: AnalysisContext) -> dict:
        return {}
