"""Select an object or a continuous patch in board space. All prediction is local."""

from __future__ import annotations

import logging

import cv2
import numpy as np


def _connected_tone(rgb: np.ndarray, inside: np.ndarray, x: float, y: float,
                    tolerance: float) -> np.ndarray:
    """Seeded Lab region for graphic shapes and objects outside the model's vocabulary."""
    height, width = rgb.shape[:2]
    scale = min(1, 960 / max(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    allowed = cv2.resize(inside, size, interpolation=cv2.INTER_NEAREST_EXACT)
    sx, sy = min(size[0] - 1, int(x * size[0])), min(size[1] - 1, int(y * size[1]))
    lab = cv2.cvtColor(cv2.bilateralFilter(small, 7, 28, 4), cv2.COLOR_RGB2LAB).astype(np.float32)
    difference = lab - lab[sy, sx]
    difference[..., 0] *= .53
    distance = np.linalg.norm(difference, axis=2)
    candidates = ((distance <= 26 * tolerance) & (allowed > 0)).astype(np.uint8)
    if tolerance > 1.1:
        radius = max(1, round(4 * (tolerance - 1)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, kernel)
        candidates[allowed == 0] = 0
    candidates[sy, sx] = 1
    cv2.floodFill(candidates, None, (sx, sy), 2, flags=4)
    selected = (candidates == 2).astype(np.uint8) * 255
    return cv2.resize(selected, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)


def select_region(rgb: np.ndarray, inside: np.ndarray, x: float, y: float,
                  tolerance: float) -> tuple[np.ndarray, str]:
    h, w = inside.shape
    sx, sy = min(w - 1, int(x * w)), min(h - 1, int(y * h))
    if not inside[sy, sx]:
        return np.zeros_like(inside), "outside"
    try:
        from .semantic_select import semantic_mask

        selected = semantic_mask(rgb, x, y, tolerance)
        if selected is not None and selected.shape == inside.shape and selected[sy, sx]:
            return np.where((selected > 0) & (inside > 0), 255, 0).astype(np.uint8), "semantic"
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
        logging.getLogger(__name__).warning("Using connected-color selection: %s", exc)
    return _connected_tone(rgb, inside, x, y, tolerance) & inside, "color"
