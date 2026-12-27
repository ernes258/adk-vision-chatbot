# Copyright 2026 ernes258
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Computer vision helpers using Pillow and NumPy."""

import io
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def ensure_sample_images(sample_dir: Path) -> None:
    """Create synthetic sample PNG images if sample_dir does not contain them yet."""
    sample_dir.mkdir(parents=True, exist_ok=True)

    shapes_path = sample_dir / "geometric_scene.png"
    if not shapes_path.exists():
        img = Image.new("RGB", (640, 400), color=(245, 247, 250))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 60, 220, 240], fill=(46, 134, 193), outline=(27, 79, 114), width=4)
        draw.ellipse([260, 80, 420, 240], fill=(231, 76, 60), outline=(146, 43, 33), width=4)
        draw.polygon([(520, 60), (600, 240), (440, 240)], fill=(40, 180, 99), outline=(20, 90, 50))
        draw.text((40, 270), "ADK Vision Sample: Blue Square, Red Circle, Green Triangle", fill=(33, 47, 61))
        img.save(shapes_path, format="PNG")

    chart_path = sample_dir / "quarterly_chart.png"
    if not chart_path.exists():
        img = Image.new("RGB", (640, 400), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.line([(70, 330), (590, 330)], fill=(50, 50, 50), width=3)
        draw.line([(70, 60), (70, 330)], fill=(50, 50, 50), width=3)
        bars = [("Q1", 120, (52, 152, 219)), ("Q2", 165, (46, 204, 113)), ("Q3", 210, (241, 196, 15)), ("Q4", 250, (155, 89, 182))]
        for idx, (label, height, color) in enumerate(bars):
            x0 = 110 + idx * 120
            x1 = x0 + 70
            y0 = 330 - height
            draw.rectangle([x0, y0, x1, 330], fill=color)
            draw.text((x0 + 25, 342), label, fill=(30, 30, 30))
        draw.text((180, 25), "Quarterly Revenue Index (2024)", fill=(20, 20, 20))
        img.save(chart_path, format="PNG")


def compute_image_stats(image_path: Path) -> dict[str, Any]:
    """Compute resolution, brightness, contrast, edge density, and dominant colors."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        arr = np.asarray(rgb, dtype=np.float32)

        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))

        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge_magnitude = np.sqrt(gx**2 + gy**2)
        edge_density = float(np.mean(edge_magnitude > 20.0))

        # Quantize colors to 32-step buckets for fast dominant color summary
        quantized = (arr.astype(np.int32) // 32) * 32 + 16
        pixels = [tuple(int(c) for c in px) for px in quantized.reshape(-1, 3)]
        total_px = max(len(pixels), 1)
        top_colors = [
            {
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "percentage": round(100.0 * count / total_px, 2),
            }
            for (r, g, b), count in Counter(pixels).most_common(3)
        ]

        return {
            "filename": image_path.name,
            "width": width,
            "height": height,
            "aspect_ratio": round(width / max(height, 1), 3),
            "mean_brightness_0_255": round(mean_brightness, 2),
            "contrast_std": round(contrast_std, 2),
            "edge_density_ratio": round(edge_density, 4),
            "dominant_colors": top_colors,
        }


def crop_image_region(image_path: Path, x1: int, y1: int, x2: int, y2: int) -> bytes:
    """Crop a bounding box (x1, y1, x2, y2) and return PNG bytes."""
    with Image.open(image_path) as img:
        width, height = img.size
        cx1 = max(0, min(x1, width - 1))
        cy1 = max(0, min(y1, height - 1))
        cx2 = max(cx1 + 1, min(x2, width))
        cy2 = max(cy1 + 1, min(y2, height))
        cropped = img.crop((cx1, cy1, cx2, cy2))
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue()
