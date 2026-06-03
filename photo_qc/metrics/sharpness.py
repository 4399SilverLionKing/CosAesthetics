from __future__ import annotations

from pipeline.context import AnalysisContext
from metrics.base import crop_roi, laplacian_variance, round_float, tenengrad


class SharpnessMetrics:
    name = "sharpness"

    def compute(self, context: AnalysisContext) -> dict:
        gray = context.prepared.image_gray
        face_gray = crop_roi(gray, context.rois.get("face"))

        result = {
            "global_laplacian_var": round_float(laplacian_variance(gray)),
            "global_tenengrad": round_float(tenengrad(gray)),
        }

        if face_gray is not None:
            result.update(
                {
                    "face_laplacian_var": round_float(laplacian_variance(face_gray)),
                    "face_tenengrad": round_float(tenengrad(face_gray)),
                }
            )
        else:
            result.update(
                {
                    "face_laplacian_var": None,
                    "face_tenengrad": None,
                }
            )

        return result
