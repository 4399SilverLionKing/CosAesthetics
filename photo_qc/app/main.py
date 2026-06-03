from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
