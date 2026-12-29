"""Subject-following windowed frames and optional native material ornaments."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .art_templates import template_subject
from .models import BoardGeometry, BoardShapeMode, CraftMode, ProcessConfig
from .shapes import _rounded, _route


def _rails(width: float, height: float) -> tuple[float, float, float, float, float]:
    return .105 * width, .16 * height, .895 * width, .945 * height, min(5., max(3., .055 * min(width, height)))


def open_frame(rgb: np.ndarray, alpha: np.ndarray | None, config: ProcessConfig,
               width: float, height: float, *, lineart_mask: np.ndarray | None = None) -> Polygon:
    """Join the silhouette to a continuous border, opening negative space around it."""
    if min(width, height) < 24:
        raise ValueError("镂空画框的短边至少需要 24 mm，请增大画面或调整板宽。")
    mask = template_subject(rgb, alpha, config, width, height, lineart_mask=lineart_mask)
    x0, y0, x1, y1, rail = _rails(width, height)
    frame = _rounded(box(x0, y0, x1, y1), 2)
    if config.shape_allow_cutouts:
        frame = frame.difference(_rounded(box(x0 + rail, y0 + rail, x1 - rail, y1 - rail), 1.6))
    # Two crossbars make contact with the figure even when it floats inside
    # the frame. Keep the selected subject and the original art registered.
    row_widths = np.count_nonzero(mask, axis=1)
    occupied = np.flatnonzero(row_widths > .4 * row_widths.max())
    joint = occupied[np.argmin(np.abs(occupied / len(mask) - .68))]
    level = (joint + .5) * height / len(mask)
    center = np.median(np.flatnonzero(mask[joint])) * width / mask.shape[1]
    radius = rail * .40
    crossbar = _rounded(box(min(center, x0) - radius, level - radius,
                            max(center, x1) + radius, level + radius), radius)
    brace = box(x0, min(level, y0), x0 + rail, max(level, y1))
    lintel = _rounded(box(.045 * width, y0 - .35 * rail, .955 * width, y0 + .68 * rail), 1.2)
    support = unary_union([frame, crossbar, brace, lintel])
    return _route(mask, width, height, config.shape_smoothness_mm, config.shape_allow_cutouts, support)


def _line_distance(lines: np.ndarray, config: ProcessConfig, width: int, height: int) -> np.ndarray:
    gray = cv2.cvtColor(lines, cv2.COLOR_RGB2GRAY) if lines.ndim == 3 else lines
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_LINEAR)
    if config.top_gold_mask_polarity == "light_on_dark" or (
            config.top_gold_mask_polarity == "auto" and np.median(gray[::8, ::8]) < 128):
        gray = 255 - gray
    # Include the faint edge of the model's prediction in the protected zone.
    background = gray > max(185, 255 * config.top_gold_mask_threshold)
    distance = cv2.distanceTransform(background.astype(np.uint8), cv2.DIST_L2, 5)
    return distance * (config.board_width_mm / width)


def _diagonal_label(canvas: np.ndarray, text: str, distance: np.ndarray) -> None:
    """Place a short word in the quieter half of a white card, behind its linework."""
    if not text.strip():
        return
    h, w = canvas.shape
    try:
        font = ImageFont.truetype("msyhbd.ttc" if not text.isascii() else "ariblk.ttf", 400)
    except OSError:
        from .color_craft import _font
        font = _font(400, False, not text.isascii())
    x0, y0, x1, y1 = font.getbbox(text)
    if x1 <= x0 or y1 <= y0:
        return
    label = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(label).text((-x0, -y0), text, font=font, fill=255)
    label = label.rotate(23, resample=Image.Resampling.BICUBIC, expand=True)
    label = label.crop(label.getbbox())
    # Fit the whole word. A solid word that does not fit is omitted instead of
    # cutting letters into fragments around individual strands of hair.
    for fraction in (.49, .43, .37, .31, .25, .19):
        ratio = min(w * fraction / label.width, h * .54 / label.height)
        size = max(1, round(label.width * ratio)), max(1, round(label.height * ratio))
        ink = np.asarray(label.resize(size, Image.Resampling.LANCZOS)) >= 128
        dh, dw = ink.shape
        for anchor_y in (.55, .63, .42, .72, .30):
            y = int(np.clip(round(h * anchor_y - dh / 2), .07*h, .93*h - dh))
            for x in (round(.94*w) - dw, round(.06*w)):
                if x + dw > .89*w and y < .17*h:
                    continue
                if not np.any(ink & (distance[y:y+dh, x:x+dw] < .70)):
                    canvas[y:y+dh, x:x+dw][ink] = 40
                    return


def front_materials(board: BoardGeometry, config: ProcessConfig, artwork: np.ndarray | None,
                    lines: np.ndarray | None = None) -> np.ndarray | None:
    """Generate accents on a fixed grid. Explicit user edits always win."""
    edits = None if artwork is None else artwork[..., 3]
    mode = config.board_shape
    lines_only = config.subtractive_style == "unified" and not config.enable_copper_silhouette
    if (not config.template_accents or not (lines_only or config.subtractive_style == "regions")
            or mode not in (BoardShapeMode.OPEN_FRAME, BoardShapeMode.PORTRAIT_FRAME,
                            BoardShapeMode.CHAMFER_CARD)):
        return edits
    width, height = board.width_mm, board.height_mm
    scale = 2048 / max(width, height)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    accents = np.zeros((h, w), np.uint8)
    metal = config.craft_mode == CraftMode.MASK_SILK_ENIG
    if mode == BoardShapeMode.CHAMFER_CARD:
        if not metal or lines is None or config.subtractive_style != "regions":
            return edits
        _diagonal_label(accents, config.front_label, _line_distance(lines, config, w, h))
    else:
        # Work in millimetres so the thin railing stays consistent across sizes.
        if mode == BoardShapeMode.OPEN_FRAME:
            left, top, right, bottom, rail = _rails(width, height)
            inset = rail / 2
        else:
            left, top, right, bottom = .10 * width, .57 * height, .90 * width, height
            inset = 1.65
        tone = 40 if metal else 31
        if min(bottom - top, right - left) < 2 * inset + 3:
            return edits
        rect = _rounded(box(left + inset, top + inset, right - inset, bottom - inset), 1.35)
        path = np.rint(np.asarray(rect.exterior.coords) * scale).astype(np.int32)
        cv2.polylines(accents, [path], True, tone, max(2, round(.23 * scale)))
        for x in (left + inset, right - inset):
            for y in (top + inset, bottom - inset):
                diamond = np.array([(x - 1, y), (x, y - 1), (x + 1, y), (x, y + 1)])
                cv2.fillConvexPoly(accents, np.rint(diamond * scale).astype(np.int32), tone)
        if lines is not None:
            # Let hair and clothing pass in front of the frame. Suppress the
            # short decorative fragments that would sit between nearby strands.
            distance = _line_distance(lines, config, w, h)
            accents[distance < 1.3] = 0
            _, groups, stats, _ = cv2.connectedComponentsWithStats(accents)
            lengths = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
            accents[lengths[groups] < 5 * scale] = 0
    if edits is not None:
        overlay = cv2.resize(edits, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        accents[overlay != 0] = overlay[overlay != 0]
    return accents if accents.any() else None
