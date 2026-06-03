# CosAesthetics Technical Architecture

## 1. Project Positioning

CosAesthetics is a deterministic image analysis engine for anime and cosplay portrait photography.

The first version does not attempt subjective aesthetic judgment, composition scoring, character-likeness evaluation, or multimodal model-based review. Its purpose is to provide a stable and extensible foundation for measurable image quality analysis.

Core requirement:

```text
Same image + same dependencies + same parameters = same analysis result
```

## 2. First-Version Scope

The first version should support:

```text
1. Input one local image.
2. Normalize the image.
3. Use MediaPipe Face Landmarker to locate face landmarks.
4. Build face, eye, and skin-related ROI regions.
5. Run multiple metric analysis modules.
6. Generate basic findings through rule evaluation.
7. Save all outputs for this analysis run locally.
```

The first version should not include:

```text
SQLite or database storage
Historical result lookup
Cache reuse
Composition scoring
Character-likeness judgment
Multimodal model aesthetic scoring
Versioned output directories
```

## 3. Architecture Overview

```text
app/main.py
  ↓
pipeline/analyzer.py
  ↓
pipeline/preprocess.py
  ↓
detection/face_landmarker.py
  ↓
detection/roi_builder.py
  ↓
pipeline/context.py
  ↓
metrics/*
  ↓
rules/engine.py
  ↓
pipeline/output.py
  ↓
data/runs/{timestamp}/
```

The system is divided into five layers:

```text
1. Entry layer: app/
2. Pipeline orchestration layer: pipeline/
3. Detection layer: detection/
4. Metric extraction layer: metrics/
5. Rule interpretation layer: rules/
```

## 4. Recommended Directory Structure

```text
photo_qc/
  app/
    main.py

  pipeline/
    analyzer.py
    preprocess.py
    context.py
    output.py

  detection/
    face_landmarker.py
    roi_builder.py

  metrics/
    base.py
    exposure.py
    sharpness.py
    eyes.py

  rules/
    engine.py
    default_rules.yaml

  models/
    face_landmarker.task

  data/
    runs/
```

## 5. Module Responsibilities

### 5.1 `app/main.py`

The entry point of the program.

The first version can be implemented as a CLI.

Responsibilities:

```text
Read image path from command-line arguments.
Initialize ImageAnalyzer.
Call analyze(image_path).
Print a short analysis summary.
```

Example command:

```bash
python -m app.main ./sample.jpg
```

### 5.2 `pipeline/analyzer.py`

The main orchestration module.

Responsibilities:

```text
1. Receive an image path.
2. Call preprocess to create a PreparedImage.
3. Call FaceLandmarker to create detections.
4. Call roi_builder to create ROI regions.
5. Build AnalysisContext.
6. Call all MetricModule instances.
7. Call RuleEngine.
8. Call output to save the run.
9. Return the full analysis dictionary.
```

This module should orchestrate the workflow only. It should not contain low-level image algorithms.

Suggested flow:

```python
class ImageAnalyzer:
    def analyze(self, image_path: str) -> dict:
        prepared = preprocess_image(image_path)

        detections = self.face_detector.detect(prepared.image_rgb)

        rois = build_rois(prepared, detections)

        context = AnalysisContext(
            prepared=prepared,
            detections=detections,
            rois=rois,
        )

        metrics = self.metric_runner.compute_all(context)

        findings = self.rule_engine.evaluate(metrics)

        analysis = {
            "image": prepared.metadata,
            "detections": detections,
            "rois": rois,
            "metrics": metrics,
            "findings": findings,
        }

        output_dir = save_run(
            source_path=image_path,
            prepared=prepared,
            detections=detections,
            rois=rois,
            metrics=metrics,
            findings=findings,
            analysis=analysis,
        )

        analysis["output"] = {
            "run_dir": str(output_dir)
        }

        return analysis
```

### 5.3 `pipeline/preprocess.py`

Image normalization module.

Responsibilities:

```text
Read image.
Apply EXIF orientation correction.
Convert to RGB.
Create OpenCV-compatible ndarray.
Create grayscale image.
Create Lab image.
Create HSV image.
Apply fixed resize strategy.
Calculate image hash.
Return PreparedImage.
```

Suggested data structure:

```python
from dataclasses import dataclass
import numpy as np

@dataclass
class PreparedImage:
    image_rgb: np.ndarray
    image_gray: np.ndarray
    image_lab: np.ndarray
    image_hsv: np.ndarray
    width: int
    height: int
    image_hash: str
```

The goal is to avoid repeated image conversion in downstream modules.

### 5.4 `pipeline/context.py`

Defines the analysis context object.

Purpose:

```text
Package all shared analysis data into one object.
Avoid passing a long parameter list to every metric module.
Make future extension easier.
```

Suggested data structure:

```python
from dataclasses import dataclass

@dataclass
class AnalysisContext:
    prepared: PreparedImage
    detections: dict
    rois: dict
```

Each metric module should receive only `context`.

### 5.5 `pipeline/output.py`

Local output module.

Responsibilities:

```text
Create one run directory for each analysis.
Save normalized image.
Save detections.json.
Save rois.json.
Save metrics.json.
Save findings.json.
Save analysis.json.
Save debug ROI images.
```

Output layout:

```text
data/runs/20260603_153012/
  normalized.jpg
  detections.json
  rois.json
  metrics.json
  findings.json
  analysis.json
  debug/
    face_roi.jpg
    left_eye_roi.jpg
    right_eye_roi.jpg
```

The first version should not check whether an image has already been analyzed. Every run should perform analysis again and save a new output directory.

## 6. Detection Layer

### 6.1 `detection/face_landmarker.py`

Uses MediaPipe Face Landmarker.

Responsibilities:

```text
Load face_landmarker.task.
Run face detection and landmark detection.
Return face landmarks.
Return a basic face bounding box.
Return face pose information if available.
```

Suggested output:

```json
{
  "face_detected": true,
  "face_bbox": [320, 240, 780, 920],
  "landmarks": [
    {"x": 0.51, "y": 0.32, "z": -0.01}
  ],
  "num_faces": 1
}
```

Notes:

```text
The model is only used for localization.
The model should not be used for subjective aesthetic scoring.
Coordinates should be converted to integer pixel coordinates where needed.
```

### 6.2 `detection/roi_builder.py`

Builds ROI regions from landmarks.

Responsibilities:

```text
Build face ROI.
Build left eye ROI.
Build right eye ROI.
Build eye-pair ROI.
Build skin candidate ROI.
Clamp all ROI coordinates to image boundaries.
```

Suggested output:

```json
{
  "face": [320, 240, 780, 920],
  "left_eye": [410, 430, 500, 480],
  "right_eye": [610, 430, 700, 480],
  "eye_pair": [400, 420, 710, 500],
  "skin_candidate": [390, 500, 720, 760]
}
```

ROI coordinates should use:

```text
[x1, y1, x2, y2]
```

All ROI values should be integers.

## 7. Metric Layer

`metrics/` is the main extension point of the system.

It should contain algorithm modules for different analysis dimensions. It should not store analysis results.

### 7.1 Base Interface

`metrics/base.py`

```python
class MetricModule:
    name: str

    def compute(self, context: AnalysisContext) -> dict:
        raise NotImplementedError
```

Unified execution:

```python
modules = [
    ExposureMetrics(),
    SharpnessMetrics(),
    EyeMetrics(),
]

metrics = {}

for module in modules:
    metrics[module.name] = module.compute(context)
```

### 7.2 `metrics/exposure.py`

Exposure-related analysis.

Example output:

```json
{
  "global_highlight_ratio": 0.012,
  "global_shadow_ratio": 0.034,
  "face_l_mean": 72.4,
  "face_l_std": 13.8
}
```

Potential metrics:

```text
Global highlight clipping ratio.
Global shadow clipping ratio.
Face L-channel mean.
Face L-channel standard deviation.
Eye region brightness.
```

### 7.3 `metrics/sharpness.py`

Sharpness-related analysis.

Example output:

```json
{
  "global_laplacian_var": 218.5,
  "face_laplacian_var": 176.2,
  "face_tenengrad": 42.1
}
```

Potential metrics:

```text
Laplacian variance.
Tenengrad gradient strength.
Face sharpness.
Eye sharpness.
Face-to-global sharpness ratio.
```

### 7.4 `metrics/eyes.py`

Eye-region analysis.

Example output:

```json
{
  "left_eye_laplacian_var": 184.2,
  "right_eye_laplacian_var": 171.5,
  "eye_laplacian_mean": 177.85,
  "eye_brightness_mean": 64.2
}
```

Potential metrics:

```text
Left eye sharpness.
Right eye sharpness.
Mean eye sharpness.
Eye brightness.
Eye highlight ratio.
```

### 7.5 Future Metric Modules

Future modules can include:

```text
skin.py         Skin tone and skin texture metrics.
color.py        Color distribution metrics.
noise.py        Noise estimation metrics.
retouching.py   Retouching artifact risk metrics.
background.py   Background distraction metrics.
hair.py         Hair color region metrics.
```

To add a new analysis dimension:

```text
1. Create metrics/xxx.py.
2. Implement the MetricModule interface.
3. Register the module in analyzer.py.
4. Optionally add interpretation rules to rules/default_rules.yaml.
```

## 8. Rule Layer

The rule layer interprets metric values into findings.

It should not calculate image metrics.

### 8.1 `rules/engine.py`

Responsibilities:

```text
Load default_rules.yaml.
Read metric values through metric paths.
Evaluate operators and thresholds.
Generate findings.
```

Input:

```json
{
  "exposure": {},
  "sharpness": {},
  "eyes": {}
}
```

Output:

```json
[
  {
    "id": "eye_sharpness_low",
    "severity": "medium",
    "message": "Eye sharpness is low. Check focus or local sharpening."
  }
]
```

### 8.2 `rules/default_rules.yaml`

Example:

```yaml
eye_sharpness_low:
  metric_path: eyes.eye_laplacian_mean
  operator: "<"
  threshold: 120
  severity: medium
  message: "Eye sharpness is low. Check focus or local sharpening."
```

Separation of metrics and rules:

```text
metrics/ extracts objective numbers.
rules/ turns numbers into explainable findings.
```

This allows threshold and message changes without modifying metric algorithms.

## 9. Final Analysis Output

Recommended `analysis.json` structure:

```json
{
  "image": {
    "hash": "...",
    "width": 1200,
    "height": 1800
  },
  "detections": {
    "face_detected": true,
    "face_bbox": [320, 240, 780, 920],
    "num_faces": 1
  },
  "rois": {
    "face": [320, 240, 780, 920],
    "left_eye": [410, 430, 500, 480],
    "right_eye": [610, 430, 700, 480]
  },
  "metrics": {
    "exposure": {},
    "sharpness": {},
    "eyes": {}
  },
  "findings": [],
  "output": {
    "run_dir": "data/runs/20260603_153012"
  }
}
```

## 10. Determinism Principles

To keep analysis stable:

```text
Fix Python version.
Fix mediapipe version.
Fix OpenCV and NumPy versions.
Fix face_landmarker.task file.
Fix resize strategy.
Fix color space conversion.
Fix ROI expansion ratios.
Fix rule thresholds.
Round all coordinates consistently.
Round all floating-point metric values consistently.
```

Recommended rounding:

```text
Coordinates: int
Ratios: 6 decimal places
Means and variances: 4 decimal places
Final report scores, if added later: 2 decimal places
```

## 11. First Implementation Order

```text
1. Create project directories.
2. Implement pipeline/preprocess.py.
3. Integrate MediaPipe Face Landmarker.
4. Implement detection/roi_builder.py.
5. Implement metrics/base.py.
6. Implement metrics/exposure.py.
7. Implement metrics/sharpness.py.
8. Implement metrics/eyes.py.
9. Implement rules/engine.py.
10. Implement pipeline/output.py.
11. Implement pipeline/analyzer.py.
12. Implement app/main.py.
13. Run the same image three times and compare metrics for exact consistency.
```

## 12. Summary

The first version should keep the architecture small and deterministic:

```text
pipeline/  orchestrates the workflow.
detection/ localizes face and ROI regions.
metrics/   extracts objective numeric values.
rules/     explains numeric values.
output/    saves the current run.
```

This design keeps the system lightweight while preserving extensibility. Future analysis dimensions can be added as new modules under `metrics/` without rewriting the main pipeline.
