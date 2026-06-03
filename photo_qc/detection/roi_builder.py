from __future__ import annotations

from pipeline.preprocess import PreparedImage


LEFT_EYE_INDICES = [33, 133, 159, 145, 153, 154, 155, 173, 157, 158, 160, 161]
RIGHT_EYE_INDICES = [362, 263, 386, 374, 380, 381, 382, 398, 384, 385, 387, 388]
SKIN_CANDIDATE_INDICES = [50, 101, 118, 123, 147, 187, 205, 206, 207, 216, 330, 347, 352, 411, 425, 426, 427, 436]


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(value, upper))


def _landmark_points(prepared: PreparedImage, detections: dict, indices: list[int]) -> list[tuple[int, int]]:
    landmarks = detections.get("landmarks", [])
    points = []
    for index in indices:
        if index >= len(landmarks):
            continue
        point = landmarks[index]
        x = int(round(point["x"] * prepared.width))
        y = int(round(point["y"] * prepared.height))
        points.append((x, y))
    return points


def _bbox_from_points(
    points: list[tuple[int, int]],
    width: int,
    height: int,
    padding_ratio: float,
) -> list[int] | None:
    if not points:
        return None

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    pad_x = int(round(box_width * padding_ratio))
    pad_y = int(round(box_height * padding_ratio))

    return [
        _clamp(x1 - pad_x, 0, width),
        _clamp(y1 - pad_y, 0, height),
        _clamp(x2 + pad_x, 0, width),
        _clamp(y2 + pad_y, 0, height),
    ]


def _merge_bboxes(boxes: list[list[int] | None], width: int, height: int, padding_ratio: float) -> list[int] | None:
    valid_boxes = [box for box in boxes if box is not None]
    if not valid_boxes:
        return None

    points = []
    for x1, y1, x2, y2 in valid_boxes:
        points.extend([(x1, y1), (x2, y2)])
    return _bbox_from_points(points, width, height, padding_ratio)


def _expand_bbox(box: list[int] | None, width: int, height: int, padding_ratio: float) -> list[int] | None:
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return _bbox_from_points([(x1, y1), (x2, y2)], width, height, padding_ratio)


def build_rois(prepared: PreparedImage, detections: dict) -> dict:
    if not detections.get("face_detected"):
        return {
            "face": None,
            "left_eye": None,
            "right_eye": None,
            "eye_pair": None,
            "skin_candidate": None,
        }

    face = _expand_bbox(
        detections.get("face_bbox"),
        prepared.width,
        prepared.height,
        padding_ratio=0.08,
    )
    left_eye = _bbox_from_points(
        _landmark_points(prepared, detections, LEFT_EYE_INDICES),
        prepared.width,
        prepared.height,
        padding_ratio=0.65,
    )
    right_eye = _bbox_from_points(
        _landmark_points(prepared, detections, RIGHT_EYE_INDICES),
        prepared.width,
        prepared.height,
        padding_ratio=0.65,
    )
    eye_pair = _merge_bboxes(
        [left_eye, right_eye],
        prepared.width,
        prepared.height,
        padding_ratio=0.15,
    )
    skin_candidate = _bbox_from_points(
        _landmark_points(prepared, detections, SKIN_CANDIDATE_INDICES),
        prepared.width,
        prepared.height,
        padding_ratio=0.2,
    )

    return {
        "face": face,
        "left_eye": left_eye,
        "right_eye": right_eye,
        "eye_pair": eye_pair,
        "skin_candidate": skin_candidate,
    }
