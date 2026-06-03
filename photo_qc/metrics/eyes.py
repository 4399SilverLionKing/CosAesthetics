from __future__ import annotations

import numpy as np

from pipeline.context import AnalysisContext
from metrics.base import crop_roi, laplacian_variance, round_float, round_ratio


class EyeMetrics:
    name = "eyes"

    def compute(self, context: AnalysisContext) -> dict:
        gray = context.prepared.image_gray
        l_channel = context.prepared.image_lab[:, :, 0]

        left_eye_gray = crop_roi(gray, context.rois.get("left_eye"))
        right_eye_gray = crop_roi(gray, context.rois.get("right_eye"))
        eye_pair_l = crop_roi(l_channel, context.rois.get("eye_pair"))

        left_var = None
        right_var = None
        if left_eye_gray is not None:
            left_var = round_float(laplacian_variance(left_eye_gray))
        if right_eye_gray is not None:
            right_var = round_float(laplacian_variance(right_eye_gray))

        valid_vars = [value for value in [left_var, right_var] if value is not None]
        eye_mean = round_float(np.mean(valid_vars)) if valid_vars else None

        result = {
            "left_eye_laplacian_var": left_var,
            "right_eye_laplacian_var": right_var,
            "eye_laplacian_mean": eye_mean,
        }

        if eye_pair_l is not None:
            result.update(
                {
                    "eye_brightness_mean": round_float(np.mean(eye_pair_l)),
                    "eye_highlight_ratio": round_ratio(np.mean(eye_pair_l >= 250)),
                }
            )
        else:
            result.update(
                {
                    "eye_brightness_mean": None,
                    "eye_highlight_ratio": None,
                }
            )

        return result
