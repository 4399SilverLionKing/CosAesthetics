from __future__ import annotations

import numpy as np


class FaceLandmarker:
    def detect(self, image_rgb: np.ndarray) -> dict:
        raise NotImplementedError("MediaPipe Face Landmarker integration is not implemented yet.")
