"""Gemini AI-powered blueprint scanner.

Uses Google Gemini Vision API to analyze floor plan images and extract
wall/obstacle positions with much higher accuracy than pure OpenCV.
Gemini can understand room labels, door positions, and structural elements.
"""

import base64
import json
import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Gemini API key — set via environment variable or .env file
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Try loading from .env file if not in environment
if not GEMINI_API_KEY:
    _env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
    if os.path.isfile(_env_path):
        with open(_env_path, "r", encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line.startswith("GEMINI_API_KEY="):
                    GEMINI_API_KEY = _line.split("=", 1)[1].strip()
                    break


def scan_blueprint_with_gemini(
    image_path: str,
    rows: int = 50,
    cols: int = 80,
) -> "np.ndarray | None":
    """Analyze a blueprint image using Gemini Vision and return an obstacle grid.

    Gemini understands architectural drawings — it can identify:
    - Structural walls (thick black lines)
    - Doors (gaps in walls)
    - Room labels (ignored for grid)
    - Furniture (ignored for grid)
    - Windows (treated as walls)

    Parameters
    ----------
    image_path : str
        Path to the blueprint image (PNG, JPG).
    rows : int
        Target grid rows.
    cols : int
        Target grid columns.

    Returns
    -------
    np.ndarray | None
        Binary obstacle grid (rows, cols) with 1=wall, 0=walkable.
        Returns None on failure.
    """
    try:
        import requests
    except ImportError:
        logger.error("requests library not installed. pip install requests")
        return None

    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY not set")
        return None

    if not os.path.isfile(image_path):
        logger.error("Image file not found: %s", image_path)
        return None

    # Read and encode image
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    # Determine MIME type
    ext = os.path.splitext(image_path)[1].lower()
    mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
    mime_type = mime_map.get(ext, "image/jpeg")

    # Build Gemini API request
    prompt = f"""Analyze this architectural floor plan image and convert it to a {rows}x{cols} grid.

For each cell in the grid, determine if it is a WALL (1) or WALKABLE space (0).

Rules:
- Thick black lines are structural walls → mark as 1
- Thin lines, text labels, dimensions, furniture outlines → ignore (mark as 0)
- Doors are gaps in walls → mark as 0 (walkable)
- Windows are part of walls → mark as 1
- Outside the building boundary → mark as 1
- Inside rooms (empty space) → mark as 0

Return ONLY a JSON object with this exact format:
{{"grid": [[0,1,1,...], [0,0,0,...], ...]}}

The grid must have exactly {rows} rows and {cols} columns.
Each value must be 0 or 1.
Do not include any explanation, just the JSON."""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": image_data,
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 65536,
        },
    }

    try:
        logger.info("Sending blueprint to Gemini for analysis...")
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()

        result = response.json()
        text = result["candidates"][0]["content"]["parts"][0]["text"]

        # Parse JSON from response (handle markdown code blocks)
        text = text.strip()
        if text.startswith("```"):
            # Remove markdown code block markers
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])

        grid_data = json.loads(text)
        grid = grid_data.get("grid", [])

        if not grid:
            logger.error("Gemini returned empty grid")
            return None

        # Convert to numpy array
        arr = np.array(grid, dtype=np.uint8)

        # Resize if dimensions don't match exactly
        if arr.shape != (rows, cols):
            logger.warning(
                "Gemini returned %s grid, resizing to (%d, %d)",
                arr.shape, rows, cols,
            )
            import cv2
            arr = cv2.resize(arr, (cols, rows), interpolation=cv2.INTER_NEAREST)
            arr = (arr > 0).astype(np.uint8)

        logger.info("Gemini blueprint analysis complete: %d wall cells detected", arr.sum())
        return arr

    except Exception as e:
        logger.error("Gemini API error: %s", e)
        return None
