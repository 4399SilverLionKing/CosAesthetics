from __future__ import annotations

from pathlib import Path

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"


class FaceLandmarker:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model file is missing: {model_path}. "
                "Download face_landmarker.task into the models directory."
            )

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, image_rgb: np.ndarray) -> dict:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return {
                "face_detected": False,
                "face_bbox": None,
                "landmarks": [],
                "num_faces": 0,
            }

        height, width = image_rgb.shape[:2]
        face_landmarks = result.face_landmarks[0]
        landmarks = [
            {
                "x": round(float(point.x), 6),
                "y": round(float(point.y), 6),
                "z": round(float(point.z), 6),
            }
            for point in face_landmarks
        ]

        xs = [point["x"] * width for point in landmarks]
        ys = [point["y"] * height for point in landmarks]
        face_bbox = [
            max(0, int(round(min(xs)))),
            max(0, int(round(min(ys)))),
            min(width, int(round(max(xs)))),
            min(height, int(round(max(ys)))),
        ]

        output = {
            "face_detected": True,
            "face_bbox": face_bbox,
            "landmarks": landmarks,
            "num_faces": len(result.face_landmarks),
        }

        if result.facial_transformation_matrixes:
            matrix = result.facial_transformation_matrixes[0]
            output["facial_transformation_matrix"] = [
                [round(float(value), 6) for value in row] for row in matrix
            ]

        return output
