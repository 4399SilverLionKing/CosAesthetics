from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pipeline.analyzer import ImageAnalyzer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic image quality analysis for a local image."
    )
    parser.add_argument("image_path", type=Path, help="Path to the image to analyze.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyzer = ImageAnalyzer()
    analysis = analyzer.analyze(args.image_path)
    summary = {
        "image": analysis["image"],
        "face_detected": analysis["detections"]["face_detected"],
        "num_faces": analysis["detections"]["num_faces"],
        "metrics": analysis["metrics"],
        "findings": analysis["findings"],
        "output": analysis["output"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
