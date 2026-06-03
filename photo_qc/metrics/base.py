from __future__ import annotations

from typing import Protocol

from pipeline.context import AnalysisContext


class MetricModule(Protocol):
    name: str

    def compute(self, context: AnalysisContext) -> dict:
        ...


class MetricRunner:
    def __init__(self, modules: list[MetricModule]) -> None:
        self.modules = modules

    def compute_all(self, context: AnalysisContext) -> dict:
        results = {}
        for module in self.modules:
            results[module.name] = module.compute(context)
        return results
