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

"""Computer vision tools for inspecting, analyzing, and cropping images."""

from pathlib import Path
from typing import Any

from google.adk.tools import ToolContext
from google.genai import types

from .vision_utils import compute_image_stats, crop_image_region, ensure_sample_images

_SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_images"
ensure_sample_images(_SAMPLE_DIR)


def list_sample_images() -> dict[str, Any]:
    """List available sample images in the local sample_images directory.

    Returns:
        Dictionary containing the list of image filenames.
    """
    ensure_sample_images(_SAMPLE_DIR)
    files = sorted(
        f.name
        for f in _SAMPLE_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    return {"status": "success", "sample_images": files}


def analyze_image_properties(image_name: str) -> dict[str, Any]:
    """Compute pixel-level computer vision statistics for a sample image.

    Args:
        image_name: Filename of the image inside sample_images/.

    Returns:
        Dictionary with resolution, brightness, contrast, edge density, and dominant colors.
    """
    target = _SAMPLE_DIR / image_name
    if not target.exists():
        return {"status": "error", "error": f"Image '{image_name}' not found in sample_images/."}
    return {"status": "success", **compute_image_stats(target)}


async def crop_and_save_roi(
    image_name: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Crop a Region of Interest (ROI) from a sample image and save it as an ADK artifact.

    Args:
        image_name: Filename of the image inside sample_images/.
        x1: Left pixel coordinate.
        y1: Top pixel coordinate.
        x2: Right pixel coordinate.
        y2: Bottom pixel coordinate.

    Returns:
        Dictionary with saved artifact name and version.
    """
    target = _SAMPLE_DIR / image_name
    if not target.exists():
        return {"status": "error", "error": f"Image '{image_name}' not found in sample_images/."}

    png_bytes = crop_image_region(target, x1, y1, x2, y2)
    artifact_name = f"crop_{target.stem}_{x1}_{y1}_{x2}_{y2}.png"
    part = types.Part(inline_data=types.Blob(mime_type="image/png", data=png_bytes))
    version = await tool_context.save_artifact(artifact_name, part)
    return {
        "status": "success",
        "artifact_name": artifact_name,
        "version": version,
        "bytes": len(png_bytes),
    }


async def load_sample_image_for_inspection(
    image_name: str, tool_context: ToolContext
) -> dict[str, Any]:
    """Save a sample image into session artifacts so it can be inspected in ADK Web.

    Args:
        image_name: Filename of the image inside sample_images/.

    Returns:
        Dictionary confirming artifact load.
    """
    target = _SAMPLE_DIR / image_name
    if not target.exists():
        return {"status": "error", "error": f"Image '{image_name}' not found in sample_images/."}

    data = target.read_bytes()
    mime = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
    part = types.Part(inline_data=types.Blob(mime_type=mime, data=data))
    version = await tool_context.save_artifact(image_name, part)
    return {"status": "success", "artifact_name": image_name, "version": version}
