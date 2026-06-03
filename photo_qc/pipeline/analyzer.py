from __future__ import annotations

from pathlib import Path

from detection.face_landmarker import FaceLandmarker
from detection.roi_builder import build_rois
from metrics.base import MetricRunner
from metrics.exposure import ExposureMetrics
from metrics.sharpness import SharpnessMetrics
from metrics.eyes import EyeMetrics
from pipeline.context import AnalysisContext
from pipeline.output import save_run
from pipeline.preprocess import preprocess_image
from rules.engine import RuleEngine


class ImageAnalyzer:
    def __init__(self) -> None:
        self.face_detector = FaceLandmarker()
        self.metric_runner = MetricRunner(
            modules=[
                ExposureMetrics(),
                SharpnessMetrics(),
                EyeMetrics(),
            ]
        )
        self.rule_engine = RuleEngine()

    def analyze(self, image_path: Path | str) -> dict:
        prepared = preprocess_image(Path(image_path))
        detections = self.face_detector.detect(prepared.image_rgb)
        rois = build_rois(prepared, detections)

        context = AnalysisContext(
            prepared=prepared,
            detections=detections,
            rois=rois,
        )

        metrics = self.metric_runner.compute_all(context)
        findings = self.rule_engine.evaluate(metrics)

        analysis = {
            "image": prepared.metadata,
            "detections": detections,
            "rois": rois,
            "metrics": metrics,
            "findings": findings,
        }

        output_dir = save_run(
            source_path=Path(image_path),
            prepared=prepared,
            detections=detections,
            rois=rois,
            metrics=metrics,
            findings=findings,
            analysis=analysis,
        )

        analysis["output"] = {"run_dir": str(output_dir)}
        return analysis
