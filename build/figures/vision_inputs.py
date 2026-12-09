from __future__ import annotations

import base64

import io

import json

import math

import mimetypes

import re

from pathlib import Path

from typing import Any

from PIL import Image

def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[rank]

def load_manifest(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]

def locate_inputs(item: dict[str, Any]) -> tuple[Path, Path]:
    image: Path | None = None
    context: Path | None = None
    for record in item["inputs"]:
        target = Path(record["target"])
        if target.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            image = target
        elif target.name.endswith("_vlm_input_context.json"):
            context = target
    if image is None or context is None:
        raise FileNotFoundError(f"Missing image or context for {item['figure_id']}")
    return image, context

IMAGE_DATA_URI_MIN_SHORT_SIDE = 512

IMAGE_DATA_URI_MAX_PIXELS = 1_003_520

def image_data_uri_dimensions(
    width: int,
    height: int,
    min_short_side: int = IMAGE_DATA_URI_MIN_SHORT_SIDE,
    max_pixels: int = IMAGE_DATA_URI_MAX_PIXELS,
) -> tuple[int, int]:
    """Return the exact raster dimensions emitted by ``image_data_uri``."""
    if width <= 0 or height <= 0 or min_short_side <= 0 or max_pixels <= 0:
        raise ValueError("Image dimensions and limits must be positive")
    encoded_width, encoded_height = width, height
    short_side = min(width, height)
    if short_side < min_short_side:
        scale_for_short_side = min_short_side / short_side
        scale_for_pixels = math.sqrt(max_pixels / (width * height))
        scale = min(scale_for_short_side, scale_for_pixels)
        if scale > 1.01:
            encoded_width = max(1, round(width * scale))
            encoded_height = max(1, round(height * scale))
    return encoded_width, encoded_height

def image_data_uri(
    path: Path,
    min_short_side: int = IMAGE_DATA_URI_MIN_SHORT_SIDE,
    max_pixels: int = IMAGE_DATA_URI_MAX_PIXELS,
) -> str:
    payload = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
        encoded_width, encoded_height = image_data_uri_dimensions(
            width,
            height,
            min_short_side=min_short_side,
            max_pixels=max_pixels,
        )
        if (encoded_width, encoded_height) != (width, height):
            resized = image.convert("RGB").resize(
                (encoded_width, encoded_height),
                Image.Resampling.LANCZOS,
            )
            buffer = io.BytesIO()
            resized.save(buffer, format="PNG", optimize=False)
            payload = buffer.getvalue()
            mime = "image/png"
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime};base64,{encoded}"

def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        value = json.loads(stripped[start : end + 1])
        if isinstance(value, dict):
            return value
    raise ValueError("Response is not a JSON object")
