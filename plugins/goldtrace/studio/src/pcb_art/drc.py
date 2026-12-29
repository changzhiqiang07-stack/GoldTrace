"""Compose positive-polarity manufacturing masks in top-left-origin millimetres."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from .models import (
    BoardGeometry, DRCCheckItem, DRCReport, DrillHole, GoldLineResult, HolePreset,
    ManufacturingLayers, ProcessConfig, SegmentationResult,
)


@dataclass
class _ConfiguredBoard(BoardGeometry):
    # build_board_mask accepts only geometry. Keep the chosen rule with the board.
    edge_clearance_mm: float = 0.35
    back_view: bool = False


def build_board_geometry(
    img_width_px: int, img_height_px: int, config: ProcessConfig,
) -> BoardGeometry:
    """Size the substrate and place drills, including clearance at rounded corners."""
    if img_width_px <= 0 or img_height_px <= 0:
        raise ValueError("Board image dimensions must be positive.")
    w = config.board_width_mm
    h = config.board_height_mm
    if h <= 0:
        h = w * img_height_px / img_width_px
    radius = min(config.corner_radius_mm, 0.45 * min(w, h))
    diameter = config.hole_diameter_mm
    ring = diameter + 2.0 if config.hole_gold_ring else 0.0
    preset = config.hole_preset
    holes: list[DrillHole] = []
    if preset != HolePreset.NONE:
        land_radius = max(diameter, ring) / 2
        inset = max(diameter / 2 + 1.5, land_radius + config.edge_clearance_mm)
        margin = max(config.hole_margin_mm, inset)
        if preset == HolePreset.TOP_CENTER:
            centers = [(w / 2, margin)]
        else:
            # On the 45-degree bisector the inset corner arc has radius R - inset.
            if radius > inset:
                margin = max(margin, radius - (radius - inset) / math.sqrt(2))
            if margin > min(w / 2, h / 2) and preset == HolePreset.FOUR_CORNERS:
                raise ValueError("Corner hole margin exceeds half the board size.")
            if margin > w / 2:
                raise ValueError("Corner hole margin exceeds half the board width.")
            centers = [(margin, margin), (w - margin, margin)]
            if preset == HolePreset.FOUR_CORNERS:
                centers.extend([(margin, h - margin), (w - margin, h - margin)])
        for x, y in centers:
            # Signed distance to the rounded outline, positive inside.
            qx = abs(x - w / 2) - (w / 2 - radius)
            qy = abs(y - h / 2) - (h / 2 - radius)
            distance = radius - math.hypot(max(qx, 0), max(qy, 0)) - min(max(qx, qy), 0)
            if distance + 1e-9 < inset:
                raise ValueError("Board is too small for the selected hole and margin.")
            if any(math.hypot(x - p.x_mm, y - p.y_mm) < 2 * land_radius for p in holes):
                raise ValueError("Mounting holes or their annular rings overlap.")
            holes.append(DrillHole(x, y, diameter, config.hole_gold_ring, ring))
    return _ConfiguredBoard(w, h, radius, img_width_px / w, img_width_px,
                            img_height_px, holes, edge_clearance_mm=config.edge_clearance_mm)


def _geometry_masks(
    board: BoardGeometry, clearance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize the substrate, the artwork-safe area and the optional top lands."""
    w, h, radius = board.width_mm, board.height_mm, board.corner_radius_mm
    dx, dy = w / board.width_px, h / board.height_px
    x = (np.arange(board.width_px) + 0.5) * dx
    y = (np.arange(board.height_px) + 0.5) * dy

    def outline(inset: float, half_x: float, half_y: float) -> np.ndarray:
        # For copper check the outermost corner of each pixel footprint.
        qx = np.abs(x - w / 2) + half_x - (w / 2 - radius)
        qy = (np.abs(y - h / 2) + half_y - (h / 2 - radius))[:, None]
        limit = radius - inset
        if limit <= 0:
            return (qx <= limit + 1e-12) & (qy <= limit + 1e-12)
        return np.maximum(qx, 0)**2 + np.maximum(qy, 0)**2 <= limit**2 + 1e-12

    def inset_mask(substrate: np.ndarray) -> np.ndarray:
        distance = distance_transform_edt(np.pad(substrate, 1), sampling=(dy, dx))
        return substrate & (distance[1:-1, 1:-1] >= clearance)

    if board.outline_mm is None:
        interior = outline(0, 0, 0)
        outer_safe = outline(clearance, dx / 2, dy / 2)
    else:
        raster = np.zeros((board.height_px, board.width_px), np.uint8)
        for index, points in enumerate([board.outline_mm, *board.cutouts_mm]):
            pixels = np.rint(points / (dx, dy) - 0.5).astype(np.int32)
            cv2.fillPoly(raster, [pixels], 1 if index == 0 else 0)
        if isinstance(board, _ConfiguredBoard) and board.back_view:
            raster = cv2.flip(raster, 1)
        interior = raster.astype(bool)
        outer_safe = inset_mask(interior)
    safe = outer_safe.copy()
    rings = np.zeros_like(interior)
    for hole in board.holes:
        drill_r = hole.diameter_mm / 2
        ring_r = hole.ring_outer_diameter_mm / 2 if hole.plated_gold_ring else 0.0
        reach = max(drill_r + clearance, ring_r) + max(dx, dy)
        cols = slice(*np.searchsorted(x, [hole.x_mm - reach, hole.x_mm + reach]))
        rows = slice(*np.searchsorted(y, [hole.y_mm - reach, hole.y_mm + reach]))
        rx = np.abs(x[cols] - hole.x_mm)
        ry = np.abs(y[rows, None] - hole.y_mm)
        dist_sq = rx**2 + ry**2
        interior[rows, cols] &= dist_sq > drill_r**2
        nearest_sq = np.maximum(rx - dx / 2, 0)**2 + np.maximum(ry - dy / 2, 0)**2
        safe[rows, cols] &= nearest_sq >= (drill_r + clearance)**2
        if ring_r > drill_r:
            rings[rows, cols] |= dist_sq <= ring_r**2
    rings &= interior & outer_safe
    if board.outline_mm is not None and board.holes:
        safe = inset_mask(interior)
    return (interior.astype(np.uint8) * 255, safe.astype(np.uint8) * 255,
            rings.astype(np.uint8) * 255)


def build_board_mask(board: BoardGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Return the routed board and its copper/silk keepout interior as 0/255 masks."""
    clearance = (board.edge_clearance_mm if isinstance(board, _ConfiguredBoard)
                 else ProcessConfig().edge_clearance_mm)
    interior, safe, _ = _geometry_masks(board, clearance)
    return interior, safe


def _halo(mask: np.ndarray, mm: float, dx: float, dy: float) -> np.ndarray:
    """Dilate by physical distance between pixel footprints (outward rounding)."""
    if mm <= 0 or not cv2.countNonZero(mask):
        return mask
    h, w = mask.shape
    nx, ny = min(w - 1, math.ceil(mm / dx)), min(h - 1, math.ceil(mm / dy))
    x = np.maximum(np.abs(np.arange(-nx, nx + 1)) - 1, 0) * dx
    y = np.maximum(np.abs(np.arange(-ny, ny + 1)) - 1, 0) * dy
    kernel = (x**2 + y[:, None]**2 < mm**2).astype(np.uint8)
    return cv2.dilate(mask, kernel)


def _open_strokes(mask: np.ndarray, width: float, dx: float, dy: float) -> np.ndarray:
    """Open with a physical disk. Reflect the anchor for even-sized footprints."""
    nx, ny = math.ceil(width / dx - 1e-12), math.ceil(width / dy - 1e-12)
    if nx > mask.shape[1] or ny > mask.shape[0]:
        return np.zeros_like(mask)
    nx, ny = max(1, nx), max(1, ny)
    if nx == ny == 1:
        return mask
    # Even sample counts straddle the disk axis. Include both central rows
    # or columns so a highly anisotropic grid still spans the required width.
    x = (np.abs(2 * np.arange(nx) + 1 - nx) - int(nx % 2 == 0)) / nx
    y = (np.abs(2 * np.arange(ny) + 1 - ny) - int(ny % 2 == 0)) / ny
    kernel = (x**2 + y[:, None]**2 <= 1).astype(np.uint8)
    ax, ay = nx // 2, ny // 2
    eroded = cv2.erode(mask, kernel, anchor=(ax, ay), borderType=cv2.BORDER_CONSTANT,
                       borderValue=0)
    return cv2.dilate(eroded, kernel, anchor=(nx - ax - 1, ny - ay - 1),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)


def _remove_islands(
    mask: np.ndarray, min_area_px: int, protected: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    if min_area_px <= 1:
        return mask, 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    discard = stats[:, cv2.CC_STAT_AREA] < min_area_px
    discard[0] = False
    if protected is not None:
        discard[labels[protected != 0]] = False
    count = int(np.count_nonzero(discard))
    if count:
        return mask * ~discard[labels], count
    return mask, 0


def compose_and_enforce_drc(
    seg: SegmentationResult, gold_lines: GoldLineResult, config: ProcessConfig,
    board: BoardGeometry,
) -> ManufacturingLayers:
    """Compose all fabrication layers from the supplied material and stroke masks."""
    interior, safe, rings = _geometry_masks(board, config.edge_clearance_mm)
    dx, dy = board.width_mm / board.width_px, board.height_mm / board.height_px
    area_px = math.ceil(config.min_island_mm**2 / (dx * dy) - 1e-10)
    for mask in (seg.gold_fill_mask, gold_lines.gold_line_mask, seg.copper_under_mask,
                 seg.silk_mask, seg.bare_fr4_mask):
        if mask.shape != safe.shape or mask.dtype != np.uint8:
            raise ValueError("Each manufacturing input must be a board-sized uint8 mask.")

    protected = (gold_lines.gold_line_mask & safe) | rings
    gold, removed = _remove_islands((seg.gold_fill_mask & safe) | protected, area_px, protected)
    moat = max(config.solder_mask_expansion_mm + 0.05, min(config.min_copper_spacing_mm, 0.10))
    # Frame exposed gold cleanly without carving oversized trenches through fine artwork.
    under = seg.copper_under_mask & safe & ~_halo(gold, moat, dx, dy)
    mask_open = _halo(gold, config.solder_mask_expansion_mm, dx, dy) & interior
    if config.enable_bare_fr4:
        bare = seg.bare_fr4_mask & safe
        mask_open |= bare
        under &= ~bare
    under, copper_dust = _remove_islands(under, area_px)
    opened = _open_strokes(under, config.min_copper_width_mm, dx, dy)
    copper_slivers = cv2.countNonZero(under) - cv2.countNonZero(opened)
    under, under_removed = _remove_islands(opened, area_px)
    top_copper = under | gold

    silk = seg.silk_mask & safe
    knockout = silk & _halo(mask_open, config.silk_clearance_mm, dx, dy)
    silk, silk_dust = _remove_islands(silk & ~knockout, area_px)
    opened = _open_strokes(silk, 0.12, dx, dy)
    sliver_pixels = cv2.countNonZero(silk) - cv2.countNonZero(opened)
    silk, fragments = _remove_islands(opened, area_px)
    removed += copper_dust + under_removed + silk_dust + fragments

    bottom_open = np.zeros_like(interior)
    bottom_copper = safe.copy() if config.back_copper_solid else np.zeros_like(safe)
    if config.back_mask_window:
        # Keep at least 1 mm of the safe interior as a structural frame.
        _, window_area, _ = _geometry_masks(board, config.edge_clearance_mm + 1.0)
        bottom_open = (seg.silk_mask | gold) & window_area
        bottom_copper = safe & ~(bottom_open if config.back_copper_solid else window_area)

    promo = board.width_mm <= 100 + 1e-6 and board.height_mm <= 100 + 1e-6
    widths = [line.width_mm for line in gold_lines.polylines]
    min_trace = min(widths, default=config.min_copper_width_mm)
    knockout_pixels = cv2.countNonZero(knockout)
    trace_detail = (f"Narrowest vector stroke: {min_trace:g} mm." if widths
                    else f"No vector strokes; configured copper minimum {min_trace:g} mm.")
    checks = [
        DRCCheckItem(name="Board dimensions / JLCPCB 100 × 100 mm promo",
                     status="pass" if promo else "warn",
                     detail=f"{board.width_mm:g} × {board.height_mm:g} mm; "
                            f"{'inside' if promo else 'outside'} the promo envelope."),
        DRCCheckItem(name="Minimum ENIG gold trace width",
                     status="pass" if min_trace >= max(0.12, config.min_copper_width_mm - 1e-6) else "warn",
                     detail=trace_detail),
        DRCCheckItem(name="Minimum copper spacing and gold framing",
                     status="pass" if config.min_copper_spacing_mm >= 0.12 else "warn",
                     detail=f"Selected spacing {config.min_copper_spacing_mm:g} mm; "
                            f"masked copper cleared {moat:g} mm around exposed gold."),
        DRCCheckItem(name="Silkscreen-to-mask knockout",
                     status="warn" if config.silk_clearance_mm < 0.03 else
                            ("fixed" if knockout_pixels else "pass"),
                     detail=f"{config.silk_clearance_mm:g} mm clearance; "
                            f"{knockout_pixels} overlapping silk pixels removed."),
        DRCCheckItem(name="Board-edge copper keepout",
                     status="pass" if config.edge_clearance_mm >= 0.30 else "warn",
                     detail=f"{config.edge_clearance_mm:g} mm at the outline and around drills, "
                            "with drill-side exceptions for annular rings."),
        DRCCheckItem(name="Micro-island and sliver cleanup",
                     status="fixed" if removed or sliver_pixels or copper_slivers else "pass",
                     detail=f"{removed} islands below {config.min_island_mm**2:g} mm² removed; "
                            f"stroke opening removed {sliver_pixels} silk and {copper_slivers} copper pixels."),
    ]
    if board.outline_mm is not None:
        checks.append(DRCCheckItem(
            name="Shaped board CNC outline & cutouts", status="pass",
            detail=f"Shape: {board.shape_mode}; outer vertices={len(board.outline_mm)}, "
                   f"interior cutouts={len(board.cutouts_mm)}, edge keepout={config.edge_clearance_mm:g} mm.",
        ))
    report = DRCReport(
        passed=all(item.status != "warn" for item in checks[1:]),
        jlcpcb_promo_eligible=promo, board_width_mm=board.width_mm, board_height_mm=board.height_mm,
        min_trace_width_mm=min_trace, min_spacing_mm=config.min_copper_spacing_mm,
        silk_clearance_mm=config.silk_clearance_mm, gold_stroke_count=len(widths),
        gold_total_length_mm=gold_lines.total_length_mm, removed_islands_count=removed,
        silk_knockout_pixels=knockout_pixels, checks=checks,
    )
    return ManufacturingLayers(
        board=board, top_copper=top_copper, top_mask_open=mask_open, top_silk=silk,
        bottom_copper=bottom_copper, bottom_mask_open=bottom_open, board_mask=interior,
        gold_surface_mask=gold, gold_polylines=gold_lines.polylines, drc_report=report,
    )
