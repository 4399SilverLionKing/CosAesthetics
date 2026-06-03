from __future__ import annotations

from pipeline.context import AnalysisContext


class EyeMetrics:
    name = "eyes"

    def compute(self, context: AnalysisContext) -> dict:
        return {}
