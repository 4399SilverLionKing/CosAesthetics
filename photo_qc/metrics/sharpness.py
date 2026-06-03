from __future__ import annotations

from pipeline.context import AnalysisContext


class SharpnessMetrics:
    name = "sharpness"

    def compute(self, context: AnalysisContext) -> dict:
        return {}
