"""Tests for corner watermark stripping, WORK_BADGE rotation, and EPRO validation."""
from __future__ import annotations

import cv2
import numpy as np

from pcb_art.epro_export import export_epro_bytes, validate_epro_bytes
from pcb_art.models import BoardShapeMode, ProcessConfig
from pcb_art.pipeline import process_artwork
from pcb_art.shape_fit import _place
from pcb_art.shapes import build_shaped_board_geometry
from pcb_art.source_guard import strip_corner_watermark


def test_strip_corner_watermark_removes_isolated_star_only() -> None:
    h, w = 900, 600
    ink = np.full((h, w), 255, dtype=np.uint8)
    # Main drawing far from corner
    cv2.rectangle(ink, (120, 120), (480, 700), 0, 4)
    # Small isolated star inside bottom-right 8.5% x 8.5% corner
    star = np.array([
        [w - 24, h - 38], [w - 19, h - 27], [w - 10, h - 22], [w - 19, h - 17],
        [w - 24, h - 6], [w - 29, h - 17], [w - 38, h - 22], [w - 29, h - 27],
    ], dtype=np.int32)
    cv2.fillPoly(ink, [star], 30)

    cleaned = strip_corner_watermark(ink)
    assert np.count_nonzero(ink[h - 60:, w - 60:] < 200) > 100
    assert np.count_nonzero(cleaned[h - 60:, w - 60:] < 200) == 0
    assert np.array_equal(cleaned[100:720, 100:500], ink[100:720, 100:500])


def test_work_badge_portrait_auto_rotates_with_focus_rect() -> None:
    h, w = 900, 600
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.ellipse(rgb, (300, 230), (95, 115), 0, 0, 360, (250, 224, 208), -1)
    cv2.rectangle(rgb, (180, 350), (420, 820), (100, 70, 95), -1)

    cfg = ProcessConfig(
        board_shape=BoardShapeMode.WORK_BADGE,
        shape_fit="smart",
        shape_auto_rotate=True,
        top_focus_rect=(0.30, 0.12, 0.70, 0.36),
        top_ink_zones=[{"kind": "keep", "rect": [0.32, 0.15, 0.68, 0.32]}],
    )
    board = build_shaped_board_geometry(rgb, cfg)
    placement = _place(board, cfg, rgb, None, False)
    assert placement.clockwise is True


def test_rounded_rect_epro_export_passes_validation() -> None:
    h, w = 480, 340
    rgb = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.circle(rgb, (170, 180), 80, (210, 140, 120), -1)
    ink = np.full((h, w), 255, dtype=np.uint8)
    cv2.circle(ink, (170, 180), 80, 0, 3)
    cv2.line(ink, (80, 300), (260, 400), 0, 3)

    cfg = ProcessConfig(board_shape=BoardShapeMode.ROUNDED_RECT, mono_shading_mode="none")
    out = process_artwork(rgb, cfg, mode='export', top_gold_mask_raw=ink)
    epro_bytes = export_epro_bytes(out.layers, out.config, "UnitTestBoard")
    report = validate_epro_bytes(
        epro_bytes,
        min_spacing_mm=out.config.min_copper_spacing_mm,
        edge_clearance_mm=out.config.edge_clearance_mm,
    )
    assert report["valid"] is True, report["errors"]
