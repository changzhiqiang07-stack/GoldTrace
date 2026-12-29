"""Top-left, millimetre board profiles for the studio's artwork templates."""

from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon, box

from .models import DrillHole, ProcessConfig
from .semantic_select import subject_mask


BADGE_ASPECT = 86.0 / 54.0
_SLOT_FRACTION = .40


def _header_y(height: float) -> float:
    return min(6.5, max(5.0, height * .10))


def badge_drills(width: float, height: float, config: ProcessConfig) -> list[DrillHole]:
    """Use two unplated corner drills on the centreline of the routed slot."""
    y = _header_y(height)
    x = min(7.0, max(3.25, width / 16))
    if config.shape_allow_cutouts:
        # Keep a 2 mm bridge on either side even for the smallest badge.
        x = min(x, width * (1 - _SLOT_FRACTION) / 4)
    diameter = 2.5 if x >= 3.25 else 2.0
    if min(y, height - y, x) < diameter / 2 + 2:
        raise ValueError("工作证角孔空间不足，请增大板型。")
    return [DrillHole(cx, y, diameter, False, 0.0) for cx in (x, width - x)]


def _work_badge(width: float, height: float, cutouts: bool) -> Polygon:
    """Round the card corners and centre the slot between the small top drills."""
    from .shapes import _rounded

    badge = _rounded(box(0, 0, width, height), min(3.0, width * .08, height * .10))
    if not cutouts:
        return badge

    # A routed capsule has one continuous boundary, not two drilled holes.
    slot_length = width * _SLOT_FRACTION
    slot_radius = 1.8
    run = slot_length / 2 - slot_radius
    center_x = width / 2
    center_y = _header_y(height)
    centerline = LineString([(center_x - run, center_y), (center_x + run, center_y)])
    slot = centerline.buffer(slot_radius, 16)
    if not badge.contains(slot) or badge.boundary.distance(slot) < 2:
        raise ValueError("工作证上方空间不足，请增大板型或关闭内部镂空。")
    return Polygon(badge.exterior, [slot.exterior])


def _chamfer_card(width: float) -> Polygon:
    """One diagonal cut at the upper right in the upright front view."""
    height = width / BADGE_ASPECT
    cut = 8.0 * width / 86.0
    radius = min(.8, cut * .15)
    outline = Polygon([
        (0, 0), (width - cut, 0), (width, cut), (width, height), (0, height),
    ])
    return outline.buffer(-radius).buffer(radius, 8).intersection(box(0, 0, width, height))


def template_subject(
    rgb: np.ndarray, alpha: np.ndarray | None, config: ProcessConfig, width: float, height: float,
    *, lineart_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Honor supplied transparency, flat backdrops, AI anime matting (+ lineart fusion), and GrabCut."""
    from .shapes import _subject, extract_foreground_mask

    foreground = extract_foreground_mask(rgb, alpha, lineart_mask=lineart_mask)
    return _subject(foreground.astype(np.uint8), width, height, config.shape_margin_mm)


def _portrait_frame(
    rgb: np.ndarray, alpha: np.ndarray | None, config: ProcessConfig, width: float, height: float,
    *, lineart_mask: np.ndarray | None = None,
) -> Polygon:
    """Join the upper silhouette to a rounded lower panel without moving the artwork."""
    from .shapes import _rounded, _route

    mask = template_subject(rgb, alpha, config, width, height, lineart_mask=lineart_mask)
    rows, cols = mask.shape
    dx, dy = width / cols, height / rows
    radius = max(1.0, config.shape_smoothness_mm)

    # Use a point inside a substantial stroke for the joint. A short portrait
    # otherwise floats above the panel and is lost when disconnected parts are removed.
    rx = max(1, round(radius / dx))
    ry = max(1, round(radius / dy))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))
    core = cv2.erode(mask, kernel)
    occupied = np.flatnonzero(core.any(axis=1))
    if not occupied.size:
        raise ValueError("立绘轮廓过细，请调大异形留边或增大板宽。")
    row = int(occupied[np.argmin(np.abs(occupied - .56 * rows))])
    columns = np.flatnonzero(core[row])
    col = int(columns[np.argmin(np.abs(columns - .5 * cols))])
    anchor_x, anchor_y = (col + .5) * dx, (row + .5) * dy

    inset = min(9.0, width * .10)
    overlap = 2 * radius + 1
    left = max(0.0, min(inset, anchor_x - overlap))
    right = min(width, max(width - inset, anchor_x + overlap))
    top = max(0.0, min(anchor_y - overlap, height - 2 * overlap))
    panel = _rounded(box(left, top, right, height), min(3.0, width * .09))
    # Keep sleeves, hair and other contours that reach beyond the lower panel.
    return _route(mask, width, height, radius, config.shape_allow_cutouts, panel)


def template_shape(
    mode: str, rgb: np.ndarray, alpha: np.ndarray | None, config: ProcessConfig,
    *, lineart_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return unclosed exterior and window rings in the same canvas used by the renderer."""
    from .shapes import _rings

    rows, cols = rgb.shape[:2]
    if not rows or not cols:
        raise ValueError("板型模板需要有效的正面图。")
    width = config.board_width_mm
    if mode == "work_badge":
        height = config.board_height_mm or width / BADGE_ASPECT
        profile = _work_badge(width, height, config.shape_allow_cutouts)
    elif mode == "chamfer_card":
        profile = _chamfer_card(width)
    elif mode == "portrait_frame":
        height = config.board_height_mm or width * rows / cols
        profile = _portrait_frame(rgb, alpha, config, width, height, lineart_mask=lineart_mask)
    else:
        raise ValueError(f"未知板型模板 {mode}")
    return _rings(profile)
