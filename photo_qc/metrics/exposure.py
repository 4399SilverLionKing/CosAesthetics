from __future__ import annotations

import numpy as np

from pipeline.context import AnalysisContext
from metrics.base import crop_roi, round_float, round_ratio


class ExposureMetrics:
    name = "exposure"

    def compute(self, context: AnalysisContext) -> dict:
        l_channel = context.prepared.image_lab[:, :, 0]
        face_l = crop_roi(l_channel, context.rois.get("face"))
        eye_l = crop_roi(l_channel, context.rois.get("eye_pair"))

        result = {
            "global_l_mean": round_float(np.mean(l_channel)),
            "global_l_std": round_float(np.std(l_channel)),
            "global_highlight_ratio": round_ratio(np.mean(l_channel >= 250)),
            "global_shadow_ratio": round_ratio(np.mean(l_channel <= 5)),
        }

        if face_l is not None:
            result.update(
                {
                    "face_l_mean": round_float(np.mean(face_l)),
                    "face_l_std": round_float(np.std(face_l)),
                    "face_highlight_ratio": round_ratio(np.mean(face_l >= 250)),
                    "face_shadow_ratio": round_ratio(np.mean(face_l <= 5)),
                }
            )
        else:
            result.update(
                {
                    "face_l_mean": None,
                    "face_l_std": None,
                    "face_highlight_ratio": None,
                    "face_shadow_ratio": None,
                }
            )

        if eye_l is not None:
            result["eye_l_mean"] = round_float(np.mean(eye_l))
        else:
            result["eye_l_mean"] = None

        return result
