"""Editable automatic card backs. Coordinates are upright in the back view."""

from __future__ import annotations

from math import ceil, cos, pi, sin
from textwrap import wrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .art_templates import _header_y
from .color_craft import _font
from .models import BoardGeometry, BoardShapeMode, CraftMode, ProcessConfig


# The same independent material grid is traced for previews and exports.
_WIDTH = 2048
_SCALE = _WIDTH / 86
_HEIGHT = round(54 * _SCALE)
_INK = 30
_METAL = 40


def _face(size: int, text: str, bold: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cjk = any(ord(c) > 0x2ff for c in text)
    if bold:
        try:
            return ImageFont.truetype("msyhbd.ttc" if cjk else "segoeuib.ttf", size)
        except OSError:
            pass
    return _font(size, title=False, cjk=cjk)


def _label(
    draw: ImageDraw.ImageDraw, text: str, x: float, y: float, width: float, height: float,
    size: float, tracking: float, *, bold: bool = False, centered: bool = False,
) -> None:
    """Fit longer names on several lines without moving the adjacent graphics."""
    text = " ".join(text.split())
    if not text:
        return
    trial = _face(round(_SCALE * size), text, bold)
    advances = {ch: trial.getlength(ch) for ch in set(text)}
    choices = []
    for count in (1, 2, 3):
        lines = wrap(text, width=ceil(len(text) / count), break_on_hyphens=False)
        widest = max(sum(advances[ch] for ch in line) + (len(line) - 1) * tracking * _SCALE
                     for line in lines)
        factor = min(1., width * _SCALE / max(1, widest), height / (size * len(lines) * 1.16))
        choices.append((factor, lines))
        if factor >= .78:
            break
    factor, lines = max(choices, key=lambda item: item[0])
    em = max(1, int(size * _SCALE * factor))
    font = _face(em, text, bold)
    advances = {ch: font.getlength(ch) for ch in set(text)}
    gap = tracking * _SCALE * factor
    for row, line in enumerate(lines):
        start = x * _SCALE
        if centered:
            start -= (sum(advances[ch] for ch in line) + gap * (len(line) - 1)) / 2
        _, top, _, bottom = draw.textbbox((0, 0), line, font=font)
        baseline = y * _SCALE + (row - (len(lines) - 1) / 2) * em * 1.16 - (top + bottom) / 2
        for ch in line:
            draw.text((start, baseline), ch, font=font, fill=255)
            start += advances[ch] + gap


def _aurora(draw: ImageDraw.ImageDraw, config: ProcessConfig) -> np.ndarray:
    """A sun, polar star and a horizon cut into tapering reflective bands."""
    _label(draw, config.back_title, 62, 20.4, 36, 10.8, 6.05, .47, centered=True)
    _label(draw, config.back_subtitle, 62, 29, 36, 6.4, 2.65, .27, centered=True)
    # Decorative stripes only. No encoded payload or personal identifier.
    bars = (3, 1, 2, 2, 1, 1, 4, 1, 2, 1, 1, 3, 1, 2, 4, 1, 3, 1, 1, 1, 2, 1, 4, 2, 1, 3, 1, 2)
    x = 49 * _SCALE
    unit = 26 * _SCALE / (sum(bars) + 1.5 * (len(bars) - 1))
    for width in bars:
        draw.rectangle((x, 35 * _SCALE, x + width * unit, 38.3 * _SCALE), fill=255)
        x += (width + 1.5) * unit

    radius = 15.4
    y, x = np.ogrid[:_HEIGHT, :_WIDTH]
    x = x.astype(np.float32) / _SCALE - 24
    y = y.astype(np.float32) / _SCALE - 27
    radius_sq = x * x + y * y
    disk = radius_sq < radius**2
    star = np.sqrt(np.abs((x - 3.5) / 5.0)) + np.sqrt(np.abs((y + 7.5) / 5.1)) < 1
    level = y + 2.1 * np.sin(.19 * x)
    spacing = 2.2
    bands = (level >= 0) & (level % spacing < 1.34 - .055 * level)
    arc = (radius_sq > (radius - .9)**2) & (level < -.72)
    return disk & (arc | star | bands)


def _pass(draw: ImageDraw.ImageDraw, config: ProcessConfig) -> None:
    """A typographic pass with a radial black mark below the lanyard."""
    _label(draw, config.back_title, 8, 26, 45, 13.8, 7.1, .04, bold=True)
    _label(draw, config.back_subtitle, 8, 37.5, 45, 7, 3.1, .38)
    for y in (14, 47):
        draw.line((8 * _SCALE, y * _SCALE, 78 * _SCALE, y * _SCALE),
                  fill=255, width=round(.27 * _SCALE))
    for i in range(12):
        angle = i * pi / 6
        points = []
        for x, y in [(3.2, .3), (10.45, .3), (10.45, 3.25), (6, 3.25)]:
            px = 67 + x * cos(angle) - y * sin(angle)
            py = 30.5 + x * sin(angle) + y * cos(angle)
            points.append((px * _SCALE, py * _SCALE))
        draw.polygon(points, fill=255)


def build_card_back(
    board: BoardGeometry, config: ProcessConfig, artwork: np.ndarray | None = None,
) -> np.ndarray:
    """Produce board-space material edits. The native tracer clips and mirrors once."""
    image = Image.new("L", (_WIDTH, _HEIGHT))
    draw = ImageDraw.Draw(image)
    result = np.zeros((_HEIGHT, _WIDTH), np.uint8)
    if config.board_shape == BoardShapeMode.CHAMFER_CARD:
        emblem = _aurora(draw, config)
        result[emblem] = _INK if config.craft_mode == CraftMode.MASK_SILK_ONLY else _METAL
    elif config.board_shape == BoardShapeMode.WORK_BADGE:
        _pass(draw, config)
        # The router uses a fixed slot diameter, even on a reduced-size badge.
        top_mm = _header_y(board.height_mm) + 1.8 + config.edge_clearance_mm
        top = round(_HEIGHT * top_mm / board.height_mm)
        if top > 8 * _SCALE:
            content = image.crop((0, round(8 * _SCALE), _WIDTH, _HEIGHT))
            content.thumbnail((_WIDTH, max(1, _HEIGHT - top)), Image.Resampling.LANCZOS)
            image.paste(0, (0, 0, _WIDTH, _HEIGHT))
            image.paste(content, ((_WIDTH - content.width) // 2, top))
    else:
        raise ValueError("该板型没有白卡自动背面。")
    result[np.asarray(image) >= 128] = _INK

    if artwork is not None:
        codes = artwork[..., 3] if artwork.ndim == 3 else artwork
        edits = cv2.resize(codes, image.size, interpolation=cv2.INTER_NEAREST_EXACT)
        # The odd-valued brushes tint the ground and retain the printed motif.
        tint = edits % 10 == 1
        if np.any(tint):
            radius = max(1, round(.25 * _WIDTH / board.width_mm))
            protected = cv2.dilate(result, np.ones((2 * radius + 1,) * 2, np.uint8)) > 0
            edits[tint & protected] = 0
            edits[tint & ~protected] -= 1
        result[edits != 0] = edits[edits != 0]
    return result
