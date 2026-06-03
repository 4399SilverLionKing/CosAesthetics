from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


DEFAULT_MAX_SIDE = 1600


@dataclass(frozen=True)
class PreparedImage:
    image_rgb: np.ndarray
    image_gray: np.ndarray
    image_lab: np.ndarray
    image_hsv: np.ndarray
    width: int
    height: int
    image_hash: str
    normalized_path: Path | None = None

    @property
    def metadata(self) -> dict:
        return {
            "hash": self.image_hash,
            "width": self.width,
            "height": self.height,
        }


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resize_to_max_side(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    longest_side = max(width, height)

    if longest_side <= max_side:
        return image

    scale = max_side / longest_side
    new_size = (
        int(round(width * scale)),
        int(round(height * scale)),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _load_rgb_image(image_path: Path, max_side: int) -> Image.Image:
    with Image.open(image_path) as image:
        corrected = ImageOps.exif_transpose(image)
        rgb = corrected.convert("RGB")
        return _resize_to_max_side(rgb, max_side=max_side)


def preprocess_image(image_path: Path, max_side: int = DEFAULT_MAX_SIDE) -> PreparedImage:
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    if not image_path.is_file():
        raise ValueError(f"Image path is not a file: {image_path}")
    if max_side <= 0:
        raise ValueError("max_side must be a positive integer.")

    image_hash = _hash_file(image_path)
    pil_rgb = _load_rgb_image(image_path, max_side=max_side)
    image_rgb = np.asarray(pil_rgb, dtype=np.uint8)

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected an RGB image, got shape: {image_rgb.shape}")

    height, width = image_rgb.shape[:2]
    image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    image_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    return PreparedImage(
        image_rgb=image_rgb,
        image_gray=image_gray,
        image_lab=image_lab,
        image_hsv=image_hsv,
        width=width,
        height=height,
        image_hash=image_hash,
    )
