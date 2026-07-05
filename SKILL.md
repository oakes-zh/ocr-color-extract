---
name: ocr-color-extract
description: "Offline OCR text detection and per-box text color extraction using RapidOCR and K-Means clustering. This skill should be used when the user wants to detect text boxes in an image and extract the foreground text color for each box, fully offline with no network calls. Triggers include OCR 颜色识别, 文字颜色提取, detect text color, OCR color extraction, 识别图片文字颜色."
agent_created: true
---

# OCR Color Extract

## Overview

Detect text boxes in an image using RapidOCR (onnxruntime, fully offline), then extract the foreground text color for each box via K-Means (k=2) pixel clustering on the original image region. Output a JSON file with structured results and a white-canvas PNG with boxes and colored text rendered.

## Dependencies

Install once into the Python venv:

```bash
pip install rapidocr-onnxruntime pillow numpy
```

## Usage

Run the bundled script directly:

```bash
python <skill_dir>/scripts/ocr_color_extract.py <input_image> [--output-dir <dir>] [--output-prefix <name>]
```

- `<input_image>` — path to the image to process (JPG, PNG, etc.)
- `--output-dir` — directory for output files (default: current directory)
- `--output-prefix` — filename prefix for outputs (default: input filename without extension)

### Example

```bash
python ~/.workbuddy/skills/ocr-color-extract/scripts/ocr_color_extract.py /path/to/screenshot.jpg --output-dir ./output --output-prefix result
```

## Outputs

Two files are produced:

### 1. JSON (`<prefix>.json`)

```json
{
  "image": { "path": "/abs/path/to/input.jpg", "width": 1216, "height": 2688 },
  "ocr_elapsed_ms": 1525.0,
  "color_elapsed_ms": 346.0,
  "total_elapsed_ms": 1871.0,
  "box_count": 72,
  "items": [
    {
      "index": 0,
      "text": "11:27",
      "confidence": 0.742,
      "box": [[60, 38], [188, 36], [189, 78], [61, 80]],
      "bbox": [60, 36, 189, 80],
      "text_color": { "r": 62, "g": 42, "b": 45 },
      "bg_color": { "r": 240, "g": 181, "b": 190 }
    }
  ]
}
```

Fields:
- `image` — original image path and dimensions (width × height)
- `ocr_elapsed_ms` / `color_elapsed_ms` / `total_elapsed_ms` — timing
- `box_count` — number of detected text regions
- `items[].box` — 4-point polygon coordinates (TL, TR, BR, BL)
- `items[].bbox` — axis-aligned bounding box [x_min, y_min, x_max, y_max]
- `items[].text_color` — extracted foreground (text) RGB
- `items[].bg_color` — extracted background RGB

### 2. PNG (`<prefix>.png`)

White canvas with the same pixel dimensions as the input image. Each detected box is drawn as a light-gray outlined polygon with the recognized text rendered inside using the extracted foreground color.

## Algorithm

1. **OCR**: RapidOCR (onnxruntime) detects text boxes and recognizes text — fully offline, ONNX models loaded locally.
2. **Color extraction**: For each box, crop the corresponding region from the original image. Run K-Means (k=2) on the pixel RGB values. The cluster whose centroid is closer to white (255,255,255) is the background; the other cluster is the text color. If both centroids are nearly identical (low contrast), the smaller cluster is treated as text.
3. **Rendering**: Draw all boxes and text onto a white canvas matching the input dimensions.

## Performance

Typical performance on a 1216×2688 image (72 boxes):

| Stage | Time |
|-------|------|
| OCR | ~1.5s |
| Color extraction (all boxes) | ~350ms |
| Per-box color extraction | ~5ms |
| Total | ~1.9s |
