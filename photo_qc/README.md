# Photo QC

Deterministic image analysis pipeline for cosplay portrait photography.

## Setup

```bash
uv sync
```

The MediaPipe model file is expected at:

```text
models/face_landmarker.task
```

## Run

```bash
uv run python -m app.main path\to\image.jpg
```

Each run writes output to:

```text
data/runs/{timestamp}/
```

The run directory includes:

```text
analysis.json
detections.json
rois.json
metrics.json
findings.json
normalized.jpg
debug/
```

## Current Metrics

```text
exposure
sharpness
eyes
```
