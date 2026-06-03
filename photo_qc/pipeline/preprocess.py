from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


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


def preprocess_image(image_path: Path) -> PreparedImage:
    raise NotImplementedError("Image preprocessing will be implemented in the next step.")
