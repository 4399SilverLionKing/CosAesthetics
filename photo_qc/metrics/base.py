from __future__ import annotations

from typing import Protocol

import numpy as np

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


def round_float(value: float | np.floating, digits: int = 4) -> float:
    return round(float(value), digits)


def round_ratio(value: float | np.floating) -> float:
    return round(float(value), 6)


def crop_roi(image: np.ndarray, roi: list[int] | None) -> np.ndarray | None:
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def laplacian_variance(gray: np.ndarray) -> float:
    import cv2

    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def tenengrad(gray: np.ndarray) -> float:
    import cv2

    if gray.size == 0:
        return 0.0
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    return float(np.mean(magnitude))
