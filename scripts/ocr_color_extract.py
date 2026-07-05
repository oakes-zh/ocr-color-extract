#!/usr/bin/env python3
"""
OCR + Text Color Extraction

Uses RapidOCR (onnxruntime) to detect text boxes in an image, then extracts
the text color for each box via K-Means (k=2) clustering on the original pixels.

Outputs:
  1. <output_prefix>.json   - structured OCR results (size, boxes, texts, colors)
  2. <output_prefix>.png    - white canvas with boxes + colored text rendered

Usage:
  python ocr_color_extract.py <input_image> [--output-dir <dir>] [--output-prefix <name>]

Dependencies (install once):
  pip install rapidocr-onnxruntime pillow numpy
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidocr import RapidOCR


# ---------- K-Means (k=2) ----------
def kmeans2(pixels, n_iter=20, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(pixels), 2, replace=False)
    centroids = pixels[idx].astype(np.float64)
    for _ in range(n_iter):
        d0 = np.sum((pixels - centroids[0]) ** 2, axis=1)
        d1 = np.sum((pixels - centroids[1]) ** 2, axis=1)
        labels = (d1 < d0).astype(int)
        for k in range(2):
            members = pixels[labels == k]
            if len(members) > 0:
                centroids[k] = members.mean(axis=0)
            else:
                centroids[k] = pixels[rng.randint(len(pixels))]
    labels = (
        np.sum((pixels - centroids[1]) ** 2, axis=1)
        < np.sum((pixels - centroids[0]) ** 2, axis=1)
    ).astype(int)
    return labels, centroids


def extract_text_color(crop_np):
    """Extract (text_rgb, bg_rgb) from a cropped text region via K-Means k=2."""
    pixels = crop_np.reshape(-1, 3).astype(np.float64)

    # Downsample for speed if region is large
    if len(pixels) > 5000:
        idx = np.random.RandomState(0).choice(len(pixels), 5000, replace=False)
        sample = pixels[idx]
    else:
        sample = pixels

    labels, centroids = kmeans2(sample)

    # Background = cluster closer to white
    dist_to_white = [np.linalg.norm(centroids[k] - [255, 255, 255]) for k in range(2)]
    bg_cluster = 0 if dist_to_white[0] < dist_to_white[1] else 1
    text_cluster = 1 - bg_cluster

    # Edge case: if both clusters are nearly identical, pick the smaller cluster as text
    if np.linalg.norm(centroids[0] - centroids[1]) < 15:
        counts = [np.sum(labels == k) for k in range(2)]
        text_cluster = 0 if counts[0] < counts[1] else 1
        bg_cluster = 1 - text_cluster

    text_rgb = [int(v) for v in np.clip(centroids[text_cluster], 0, 255)]
    bg_rgb = [int(v) for v in np.clip(centroids[bg_cluster], 0, 255)]
    return text_rgb, bg_rgb


def find_cjk_font():
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def main():
    parser = argparse.ArgumentParser(description="OCR + Text Color Extraction")
    parser.add_argument("input_image", help="Path to input image")
    parser.add_argument(
        "--output-dir", default=".", help="Output directory (default: current dir)"
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output file prefix (default: input filename without extension)",
    )
    args = parser.parse_args()

    img_path = args.input_image
    if not os.path.exists(img_path):
        print(f"Error: image not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    if args.output_prefix is None:
        args.output_prefix = os.path.splitext(os.path.basename(img_path))[0]

    os.makedirs(args.output_dir, exist_ok=True)

    # Load image
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)
    W, H = img.size

    # OCR
    t0 = time.perf_counter()
    engine = RapidOCR()
    result = engine(img_np)
    t_ocr = time.perf_counter() - t0

    # Color extraction + JSON data
    t_color_start = time.perf_counter()
    font_path = find_cjk_font()

    canvas = Image.new("RGB", img.size, (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    items = []
    for i, (box, txt, conf) in enumerate(zip(result.boxes, result.txts, result.scores)):
        pts = [[int(p[0]), int(p[1])] for p in box]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x_min, x_max = max(0, min(xs)), min(W, max(xs))
        y_min, y_max = max(0, min(ys)), min(H, max(ys))

        crop = img_np[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            continue

        text_rgb, bg_rgb = extract_text_color(crop)

        item = {
            "index": i,
            "text": txt.strip(),
            "confidence": round(float(conf), 3),
            "box": pts,
            "bbox": [x_min, y_min, x_max, y_max],
            "text_color": {"r": text_rgb[0], "g": text_rgb[1], "b": text_rgb[2]},
            "bg_color": {"r": bg_rgb[0], "g": bg_rgb[1], "b": bg_rgb[2]},
        }
        items.append(item)

        # Draw on white canvas
        draw.polygon([(p[0], p[1]) for p in pts], outline=(180, 180, 180), width=1)

        box_w = x_max - x_min
        box_h = y_max - y_min
        font_size = max(10, int(box_h * 0.65))
        try:
            font = (
                ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
            )
        except Exception:
            font = ImageFont.load_default()

        text = txt.strip()
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        if tw > box_w and font_path:
            font_size = max(8, int(font_size * box_w / tw * 0.9))
            try:
                font = ImageFont.truetype(font_path, font_size)
                bbox = draw.textbbox((0, 0), text, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
            except Exception:
                pass

        tx = x_min + (box_w - tw) // 2
        ty = y_min + (box_h - th) // 2
        draw.text((tx, ty), text, fill=tuple(text_rgb), font=font)

    t_color = time.perf_counter() - t_color_start

    # Build JSON output
    output_data = {
        "image": {
            "path": os.path.abspath(img_path),
            "width": W,
            "height": H,
        },
        "ocr_elapsed_ms": round(t_ocr * 1000, 1),
        "color_elapsed_ms": round(t_color * 1000, 1),
        "total_elapsed_ms": round((t_ocr + t_color) * 1000, 1),
        "box_count": len(items),
        "items": items,
    }

    json_path = os.path.join(args.output_dir, f"{args.output_prefix}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    img_path_out = os.path.join(args.output_dir, f"{args.output_prefix}.png")
    canvas.save(img_path_out)

    print(f"Image: {W} x {H}, {len(items)} boxes detected")
    print(f"OCR: {t_ocr*1000:.0f} ms | Color: {t_color*1000:.0f} ms | Total: {(t_ocr+t_color)*1000:.0f} ms")
    print(f"JSON: {json_path}")
    print(f"Image: {img_path_out}")


if __name__ == "__main__":
    main()
