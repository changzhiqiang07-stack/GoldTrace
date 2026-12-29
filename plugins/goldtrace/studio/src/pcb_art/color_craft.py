"""Selective UV print and physical foil artwork, in each side's own viewing orientation."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely import get_parts, line_merge
from shapely.geometry import LineString, Point, Polygon

from .drc import (
    _geometry_masks, _halo, _open_strokes, _remove_islands, compose_and_enforce_drc,
)
from .gold_lines import _inside_board, extract_gold_lines
from .frame_clearance import RESERVE, required_gap
from .models import (
    BackSideMode, BoardGeometry, BoardShapeMode, CraftMode, FrameStyle, GoldLineResult, GoldPolyline,
    ManufacturingLayers, ProcessConfig, SegmentationResult, SurfaceFinish,
)
from .segmentation import segment_image_to_layers


def _pitch(board: BoardGeometry) -> tuple[float, float]:
    return board.width_mm / board.width_px, board.height_mm / board.height_px


def _path(points: np.ndarray | list, width: float, closed: bool = False) -> GoldPolyline:
    return GoldPolyline(np.asarray(points, np.float64), width, closed=closed)


def _clip_decoration(paths: list[GoldPolyline], board: BoardGeometry,
                     config: ProcessConfig) -> list[GoldPolyline]:
    """Cut real vector gaps, including round end caps and the annular land."""
    result = []
    for width in dict.fromkeys(p.width_mm for p in paths):
        inset = config.edge_clearance_mm + width / 2
        domain = _inside_board(board, inset)
        for hole in board.holes:
            diameter = max(hole.diameter_mm, hole.ring_outer_diameter_mm
                           if hole.plated_gold_ring else 0)
            radius = diameter / 2 + max(0.65, config.min_copper_spacing_mm,
                                        config.silk_clearance_mm + config.solder_mask_expansion_mm) + width / 2
            domain = domain.difference(Point(hole.x_mm, hole.y_mm).buffer(
                radius / math.cos(math.pi / 128), quad_segs=32))
        for path in paths:
            if path.width_mm != width:
                continue
            pts = path.points_mm
            curve = LineString(np.vstack((pts, pts[0])) if path.closed else pts)
            if domain.covers(curve):
                result.append(path)
                continue
            cut = domain.intersection(curve)
            if cut.geom_type == "MultiLineString":
                cut = line_merge(cut)
            for part in get_parts(cut):
                if part.geom_type == "LineString" and part.length > width * 2:
                    points = np.asarray(part.coords)
                    result.append(_path(points[:-1] if part.is_closed else points,
                                        width, part.is_closed))
    return result


def generate_frame_polylines(board: BoardGeometry, config: ProcessConfig) -> list[GoldPolyline]:
    """Generate the frame in top-left mm near the outer board edge, leaving drilled corners clear."""
    if config.frame_style == FrameStyle.NONE:
        return []
    w, h = board.width_mm, board.height_mm
    ornate = config.frame_style == FrameStyle.SSR_ORNATE
    if ornate:
        outer_w = max(0.22, config.min_copper_width_mm)
        outer_inset = max(0.85, config.edge_clearance_mm + outer_w / 2.0 + 0.35)
        rails = [(outer_inset, outer_w), (outer_inset + 1.10, max(0.15, config.min_copper_width_mm))]
    else:
        min_w = max(0.18, config.min_copper_width_mm)
        rails = [(max(0.75, config.edge_clearance_mm + min_w / 2.0 + 0.25), min_w)]
    paths = []
    for inset, width in rails:
        width = max(width, config.min_copper_width_mm)
        inset = max(inset, config.edge_clearance_mm + width / 2 + 0.01)
        if 2 * inset >= min(w, h):
            continue
        radius = min(max(board.corner_radius_mm - inset, 0.8), (min(w, h) - 2 * inset) / 2)
        corners = [(w-inset-radius, h-inset-radius), (inset+radius, h-inset-radius),
                   (inset+radius, inset+radius), (w-inset-radius, inset+radius)]
        arcs = []
        for i, center in enumerate(corners):
            angle = np.linspace(i * math.pi / 2, (i+1) * math.pi / 2, 24)
            arcs.append(center + radius * np.column_stack((np.cos(angle), np.sin(angle))))
        paths.append(_path(np.concatenate(arcs), width, True))
    if ornate and min(w, h) >= 20:
        for x, y, sx, sy in [(0, 0, 1, 1), (w, 0, -1, 1), (0, h, 1, -1), (w, h, -1, -1)]:
            if any(abs(p.x_mm-x) < w/2 and abs(p.y_mm-y) < h/2
                   and math.hypot(p.x_mm-x, p.y_mm-y) < max(15, 2 * config.hole_margin_mm)
                   for p in board.holes):
                continue
            # The small diagonal and the inner rail are separate copper
            # objects. Keep their round ends out of both the rail and the star.
            if not paths:
                continue
            nib = max(.18, config.min_copper_width_mm)
            inner_width = max(rails[-1][1], config.min_copper_width_mm)
            inner = max(rails[-1][0], config.edge_clearance_mm + inner_width/2 + .01)
            clearance = required_gap(config) + RESERVE
            end = inner + (inner_width + nib)/2 + clearance
            star = [(6.8, 5.2), (7.15, 6.45), (8.4, 6.8), (7.15, 7.15),
                    (6.8, 8.4), (6.45, 7.15), (5.2, 6.8), (6.45, 6.45)]
            # Distance to a 45-degree stroke x+y=c is |x+y-c| / sqrt(2).
            diagonal = min(11.4, min(a+b for a, b in star) - math.sqrt(2)*(nib+clearance))
            motifs = [(star, True)]
            if diagonal - 2*end > 2*nib:
                motifs.insert(0, ([(end, diagonal-end), (diagonal-end, end)], False))
            for motif, closed in motifs:
                candidate = _path(np.array((x, y)) + np.array(motif) * (sx, sy), nib, closed)
                centerline = LineString(np.vstack((candidate.points_mm, candidate.points_mm[0]))
                                        if closed else candidate.points_mm)
                if all(centerline.distance(LineString(np.vstack((p.points_mm, p.points_mm[0]))
                           if p.closed else p.points_mm)) >= required_gap(config) + (nib+p.width_mm)/2 + .005
                       for p in paths):
                    paths.append(candidate)
    return _clip_decoration(paths, board, config)


def artwork_frame_paths(board: BoardGeometry, config: ProcessConfig) -> list[GoldPolyline]:
    """One source of physical decoration for placement, previews and manufacturing."""
    if config.frame_style == FrameStyle.NONE:
        return []
    if board.outline_mm is None:
        return generate_frame_polylines(board, config)
    boundary = Polygon(board.outline_mm)
    if len(board.outline_mm) > 1500:
        boundary = boundary.simplify(.025, preserve_topology=True)
    width = max(.20, config.min_copper_width_mm)
    inset = boundary.buffer(-max(0.70, config.edge_clearance_mm + width/2 + .20))
    parts = [inset] if isinstance(inset, Polygon) else inset.geoms
    paths = [_path(part.exterior.coords[:-1], width, True) for part in parts if not part.is_empty]
    if board.shape_mode == BoardShapeMode.ARKNIGHTS_PASS.value:
        for hole_loop in board.cutouts_mm:
            width = max(.22, config.min_copper_width_mm)
            collar = Polygon(hole_loop).buffer(max(.75, config.edge_clearance_mm + width/2 + .04), 16)
            if isinstance(collar, Polygon) and not collar.is_empty:
                paths.append(_path(collar.exterior.coords[:-1], width, True))
    return paths


def _raster_coverage(paths: list[GoldPolyline], board: BoardGeometry) -> np.ndarray:
    """Return smooth float32 [0, 1] coverage from a 4x supersampled stroke raster."""
    dx, dy = _pitch(board)
    if not paths:
        return np.zeros((board.height_px, board.width_px), np.float32)
    scale = 4
    raster = np.zeros((scale * board.height_px, scale * board.width_px), np.uint8)
    for p in paths:
        pts = p.points_mm
        curve = LineString(np.vstack((pts, pts[0])) if p.closed else pts)
        land = curve.buffer(max(p.width_mm, min(dx, dy) * 0.90) / 2, quad_segs=12)
        parts = (land,) if land.geom_type == "Polygon" else getattr(land, "geoms", ())
        for part in parts:
            if part.geom_type != "Polygon" or part.is_empty:
                continue
            contours = [np.rint((np.asarray(r.coords) * scale / (dx, dy) - 0.5) * 256).astype(np.int32)
                        for r in (part.exterior, *part.interiors)]
            cv2.fillPoly(raster, contours, 255, shift=8)
    coverage = cv2.resize(raster, (board.width_px, board.height_px), interpolation=cv2.INTER_AREA)
    return coverage.astype(np.float32) * (1.0 / 255.0)


def _raster(paths: list[GoldPolyline], board: BoardGeometry) -> np.ndarray:
    if not paths:
        return np.zeros((board.height_px, board.width_px), np.uint8)
    cov = _raster_coverage(paths, board)
    return cv2.threshold((cov * 255.0).astype(np.uint8), 103, 255, cv2.THRESH_BINARY)[1]


def raster_polylines_viewport(
    paths: list[GoldPolyline],
    board: BoardGeometry,
    rect_mm: tuple[float, float, float, float],
    width: int,
    height: int,
    *,
    bottom: bool = False,
) -> np.ndarray:
    """Rasterize decorative polylines directly in the proof viewport at 4x SSAA -> float32 [0, 1].

    `bottom_gold_polylines` are already stored in upright bottom viewing mm coordinates,
    so no extra horizontal flip is applied here.
    """
    del board, bottom
    if not paths or width <= 0 or height <= 0:
        return np.zeros((max(0, height), max(0, width)), np.float32)
    x0, y0, x1, y1 = map(float, rect_mm)
    span_x, span_y = x1 - x0, y1 - y0
    if span_x <= 1e-6 or span_y <= 1e-6:
        return np.zeros((height, width), np.float32)
    scale = 4
    sw, sh = width * scale, height * scale
    ppm_x = sw / span_x
    ppm_y = sh / span_y
    view_box = Polygon([(x0 - 1.0, y0 - 1.0), (x1 + 1.0, y0 - 1.0), (x1 + 1.0, y1 + 1.0), (x0 - 1.0, y1 + 1.0)])
    canvas = np.zeros((sh, sw), np.uint8)
    drew = False
    for p in paths:
        pts = np.asarray(p.points_mm, dtype=np.float64)
        if len(pts) < 2:
            continue
        curve = LineString(np.vstack((pts, pts[0])) if p.closed else pts)
        if not curve.intersects(view_box):
            continue
        clipped = curve.intersection(view_box)
        if clipped.is_empty:
            continue
        land = clipped.buffer(max(p.width_mm, 0.02) / 2.0, quad_segs=16)
        parts = (land,) if land.geom_type == "Polygon" else getattr(land, "geoms", ())
        for part in parts:
            if part.geom_type != "Polygon" or part.is_empty:
                continue
            contours = []
            for ring in (part.exterior, *part.interiors):
                arr = np.asarray(ring.coords, dtype=np.float64)
                px = np.rint(((arr[:, 0] - x0) * ppm_x - 0.5) * 256.0).astype(np.int32)
                py = np.rint(((arr[:, 1] - y0) * ppm_y - 0.5) * 256.0).astype(np.int32)
                contours.append(np.column_stack((px, py)))
            cv2.fillPoly(canvas, contours, 255, shift=8)
            drew = True
    if not drew:
        return np.zeros((height, width), np.float32)
    cov = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    return cov.astype(np.float32) * (1.0 / 255.0)


def _resize(image: np.ndarray, board: BoardGeometry) -> np.ndarray:
    size = board.width_px, board.height_px
    if image.shape[:2] == size[::-1]:
        return image
    mode = cv2.INTER_AREA if image.shape[1] >= size[0] and image.shape[0] >= size[1] else cv2.INTER_LANCZOS4
    return cv2.resize(image, size, interpolation=mode)


def _area_foil(lab: np.ndarray, guard: np.ndarray, safe: np.ndarray,
               config: ProcessConfig, board: BoardGeometry) -> tuple[np.ndarray, int]:
    strength = config.color_gold_coverage
    if strength == 0:
        return np.zeros_like(safe), 0
    light, a, b = cv2.split(lab)
    a, b = a.astype(np.float32) - 128, b.astype(np.float32) - 128
    chroma, hue = cv2.cartToPolar(a, b, angleInDegrees=True)
    pale = ((light > 142) & (a >= 0) & (b > 0) & (hue < 87)
            & (chroma < 34 + 0.18 * (light.astype(np.float32) - 142)))
    if config.surface_finish == SurfaceFinish.HASL:
        metal = (chroma < 13) & (light > 156) & (b < 7)
    elif config.surface_finish == SurfaceFinish.OSP:
        metal = (hue >= 5) & (hue <= 65) & (chroma > 22) & (light > 84)
    else:
        metal = (hue >= 42) & (hue <= 95) & (chroma > 22) & (light > 90)
    dx, dy = _pitch(board)
    # Select the illuminated side of crisp relief at two physical scales.
    base = cv2.GaussianBlur(light, (0, 0), max(0.8, 0.48 / dx), sigmaY=max(0.8, 0.48 / dy))
    glint = cv2.subtract(light, base)
    detail = cv2.morphologyEx(light, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    score = cv2.addWeighted(glint, 1.0, detail, 0.26, 0)
    foil = metal & ~pale & (glint > 4) & (score >= 12 + 73 * (1 - strength)**2) & (guard == 0)
    mask = _open_strokes(foil.astype(np.uint8) * safe, config.min_copper_width_mm, dx, dy)
    # Require slightly larger connected gilded ornament petals so isolated 2px dots don't speckle
    min_foil_area = math.ceil(max(config.min_island_mm**2, 0.08) / (dx * dy))
    return _remove_islands(mask, min_foil_area)


def _length(path: GoldPolyline) -> float:
    return cv2.arcLength(path.points_mm.astype(np.float32), path.closed)


def _accents(gold: GoldLineResult, forbidden: np.ndarray, board: BoardGeometry,
             config: ProcessConfig) -> list[GoldPolyline]:
    strength = config.color_gold_lines_strength
    if not config.enable_gold_lines or not strength:
        return []
    dx, dy = _pitch(board)
    # The source paths already follow coherent ridges. Rank by continuity,
    # saliency and tier, checking the complete arc including its closing edge.
    selected = []
    for p in gold.polylines:
        cap = config.primary_line_width_mm if p.tier == "primary" else config.secondary_line_width_mm
        width = max(config.min_copper_width_mm, min(p.width_mm, cap))
        pts = p.points_mm
        if p.closed:
            pts = np.vstack((pts, pts[0]))
        grid = pts / (dx, dy)
        deltas = np.diff(grid, axis=0)
        distances = np.r_[0., np.hypot(deltas[:, 0], deltas[:, 1]).cumsum()]
        samples = np.linspace(0, distances[-1], math.ceil(distances[-1] * 1.5) + 1)
        x, y = (np.interp(samples, distances, axis).astype(int) for axis in grid.T)
        inside = (x >= 0) & (y >= 0) & (x < board.width_px) & (y < board.height_px)
        inside[inside] &= forbidden[y[inside], x[inside]] == 0
        if inside.all():
            selected.append(replace(p, width_mm=width))
            continue
        # Preserve the original spline vertices between cut points. A protected
        # fingertip can interrupt a long cuff without deleting the entire cuff.
        cuts = np.flatnonzero(np.diff(inside, prepend=False, append=False)).reshape(-1, 2)
        pieces = []
        for begin, end in cuts:
            a, b = samples[begin], samples[end - 1]
            if b <= a:
                continue
            ends = np.column_stack([np.interp([a, b], distances, axis) for axis in pts.T])
            pieces.append(np.vstack((ends[0], pts[(distances > a) & (distances < b)], ends[1])))
        if (p.closed and len(pieces) > 1 and np.array_equal(pieces[0][0], pts[0])
                and np.array_equal(pieces[-1][-1], pts[-1])):
            pieces[0] = np.vstack((pieces.pop(), pieces[0][1:]))
        for part in pieces:
            fragment = replace(p, points_mm=part, width_mm=width, closed=False)
            if _length(fragment) >= max(1.5, config.min_line_length_mm):
                selected.append(fragment)
    selected.sort(key=lambda p: (0.45 + p.salience) * math.log1p(_length(p))
                  * (1.25 if p.tier == "primary" else 1), reverse=True)
    return selected[:math.ceil(len(selected) * strength)]


def _moat(config: ProcessConfig) -> float:
    return max(config.min_copper_spacing_mm, config.solder_mask_expansion_mm + 0.05)


def _print_halo(mask: np.ndarray, mm: float, dx: float, dy: float) -> np.ndarray:
    """Outward-quantized physical disk; even a subpixel opening gets clearance."""
    if mm <= 0:
        return mask
    nx, ny = math.ceil(mm / dx), math.ceil(mm / dy)
    x = np.arange(-nx, nx+1) / nx
    y = np.arange(-ny, ny+1) / ny
    return cv2.dilate(mask, (x*x + y[:, None]**2 <= 1).astype(np.uint8))


def apply_color_silk_top(rgb: np.ndarray, seg: SegmentationResult, gold_lines: GoldLineResult,
                         layers: ManufacturingLayers, config: ProcessConfig) -> ManufacturingLayers:
    """Replace classic front separations with UV print, selective foil and masked copper."""
    board = layers.board
    dx, dy = _pitch(board)
    _, safe, rings = _geometry_masks(board, config.edge_clearance_mm)
    guard = _resize(seg.skin_guard_map, board)
    lab = cv2.cvtColor(_resize(seg.smoothed_rgb, board), cv2.COLOR_RGB2LAB)
    # Reserve enough print around smooth skin for both manufacturing halos.
    # Closing also reconnects small dark features inside a smooth cheek/eye.
    skin = (guard > 0.35).astype(np.uint8) * 255
    if config.protect_smooth_skin:
        # Shadowed fingers and eyeliner interrupt a smooth-skin seed. Extend
        # that seed locally through flesh tones, sparing saturated gold trim.
        reach = tuple(2 * math.ceil(2.8 / pitch) + 1 for pitch in (dx, dy))
        nearby = cv2.dilate(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, reach))
        flesh = cv2.inRange(lab, (62, 133, 133), (224, 153, 158))
        skin |= nearby & flesh
    kx, ky = (2 * max(1, round(0.65 / pitch)) + 1 for pitch in (dx, dy))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky)))
    skin = _halo(_halo(skin, config.solder_mask_expansion_mm, dx, dy), config.silk_clearance_mm, dx, dy)
    ornament_safe = safe & ~_halo(rings, config.min_copper_spacing_mm, dx, dy)
    foil, foil_dust = _area_foil(lab, skin, ornament_safe, config, board)
    forbidden = ~ornament_safe
    if config.protect_smooth_skin:
        forbidden |= skin
    clearance = max(config.primary_line_width_mm, config.secondary_line_width_mm, config.min_copper_width_mm) / 2
    accents = _accents(gold_lines, _halo(forbidden, clearance + max(dx, dy), dx, dy), board, config)
    frame = generate_frame_polylines(board, config)
    gold = ((_raster(accents + frame, board) | foil) & safe) | rings
    opened = gold & layers.board_mask
    emboss = np.zeros_like(safe)
    emboss_dust = 0
    if config.color_copper_emboss:
        saliency = _resize(seg.saliency_map, board)
        raised = ((saliency > 0.60) & (lab[..., 0] > 148) & (guard < 0.35)).astype(np.uint8) * 255
        emboss = _open_strokes(raised & safe & ~_halo(gold, _moat(config), dx, dy),
                               config.min_copper_width_mm, dx, dy)
        emboss, emboss_dust = _remove_islands(emboss, math.ceil(config.min_island_mm**2 / (dx * dy)))

    original = _resize(rgb, board)
    gray = cv2.cvtColor(cv2.cvtColor(original, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    vibrant = cv2.addWeighted(original, 1.05, gray, -0.05, 0)
    polished = cv2.addWeighted(vibrant, 1.05, cv2.GaussianBlur(vibrant, (3, 3), 0.8), -0.05, 0)
    printable = layers.board_mask.copy()
    layers.top_color_silk_rgba = np.dstack((polished, printable))
    layers.top_silk = np.zeros_like(safe)
    layers.top_emboss_mask = emboss
    layers.top_copper = gold | emboss
    layers.gold_surface_mask, layers.top_mask_open = gold, opened
    layers.gold_polylines = accents + frame
    report = layers.drc_report
    report.gold_stroke_count = len(layers.gold_polylines)
    report.gold_total_length_mm = sum(_length(p) for p in layers.gold_polylines)
    report.min_trace_width_mm = min((p.width_mm for p in layers.gold_polylines), default=config.min_copper_width_mm)
    report.silk_knockout_pixels = cv2.countNonZero(layers.board_mask ^ printable)
    report.removed_islands_count = foil_dust + emboss_dust
    for item in report.checks:
        if item.name == "Minimum ENIG gold trace width":
            item.status = "pass" if report.min_trace_width_mm >= max(0.12, config.min_copper_width_mm) else "warn"
            item.detail = f"Narrowest configured front stroke: {report.min_trace_width_mm:g} mm."
        elif item.name == "Silkscreen-to-mask knockout":
            item.detail = f"Full-color ink cleared from {report.silk_knockout_pixels} board pixels."
            item.status = "warn" if config.silk_clearance_mm < 0.03 else "pass"
        elif item.name == "Minimum copper spacing and gold framing":
            item.detail = f"Masked copper cleared {_moat(config):g} mm around exposed foil."
        elif item.name == "Micro-island and sliver cleanup":
            item.detail = (f"Applied {config.min_copper_width_mm:g} mm opening to foil fills and relief; "
                           f"removed {report.removed_islands_count} remaining undersized islands.")
            item.status = "fixed" if report.removed_islands_count else "pass"
    report.passed = all(item.status != "warn" for item in report.checks[1:])
    return layers

def _medallion(board: BoardGeometry, config: ProcessConfig) -> list[GoldPolyline]:
    """A compass with alternating points, an engraved chapter ring and eight terminals."""
    w, h = board.width_mm, board.height_mm
    radius = min(0.31 * w, 0.24 * h)
    centre = np.array((w / 2, 0.43 * h))
    fine = max(0.17, config.min_copper_width_mm)
    bold = max(0.28, config.min_copper_width_mm)
    paths = []

    def polar(r: float, angle: np.ndarray | float) -> np.ndarray:
        return centre + radius * r * np.stack((np.cos(angle), np.sin(angle)), axis=-1)

    circle = np.linspace(0, math.tau, 144, endpoint=False)
    for r, width in [(0.10, bold), (0.67, fine), (0.84, fine), (0.93, bold)]:
        paths.append(_path(polar(r, circle), width, True))
    tip_angles = np.arange(8) * math.pi / 4
    rose = []
    for i, angle in enumerate(tip_angles):
        tip = polar(0.79 if i % 2 == 0 else 0.56, angle)
        valley = polar(0.23, angle + math.pi / 8)
        rose.extend([tip, valley])
        paths.append(_path([polar(0.13, angle), tip], fine))
        # A 45-degree shoulder separates each terminal pad from the chapter ring.
        normal = np.array((math.cos(angle), math.sin(angle)))
        tangent = np.array((-normal[1], normal[0]))
        for sign in (-1, 1):
            offset = sign * 0.045 * radius * tangent
            paths.append(_path([polar(0.96, angle) + offset,
                                polar(1.01, angle) + offset, polar(1.055, angle)], fine))
        pad = polar(1.11, angle)
        paths.append(_path([polar(1.055, angle), pad], fine))
        # A short round-ended aperture forms a solid pad in raster and vector outputs.
        paths.append(_path([pad - 0.015 * normal, pad + 0.015 * normal], max(0.48, bold)))
    paths.append(_path(rose, bold, True))
    for i in range(32):
        angle = i * math.tau / 32
        paths.append(_path([polar(0.85 if i % 4 == 0 else 0.885, angle), polar(0.925, angle)], fine))
    for sign in (-1, 1):
        paths.append(_path([(w * (0.5 + 0.29 * sign), h * 0.727),
                            (w * (0.5 + 0.045 * sign), h * 0.727)], fine))
    jewel = np.array((w / 2, h * 0.727))
    paths.append(_path(jewel + min(1.35, w * 0.024, h * 0.013)
                       * np.array([(0, -0.65), (1, 0), (0, 0.65), (-1, 0)]), fine, True))
    return _clip_decoration(paths, board, config)


def _background(rgb: np.ndarray) -> tuple[int, int, int]:
    # Sample at bounded cost, preserving the hue of mid-shadow pigments.
    h, w = rgb.shape[:2]
    sample = rgb[::max(1, h // 80), ::max(1, w // 80)]
    lab = cv2.cvtColor(sample, cv2.COLOR_RGB2LAB)
    low, high = np.percentile(lab[..., 0], [22, 64])
    pigment = np.median(lab[(lab[..., 0] >= low) & (lab[..., 0] <= high)], axis=0)
    ab = (pigment[1:] - 128) * 0.68
    ab *= min(1.0, 18.0 / max(1., float(np.linalg.norm(ab))))
    tone = np.uint8([[[np.clip(pigment[0] * 0.38, 32, 54), 128 + ab[0], 128 + ab[1]]]])
    return tuple(map(int, cv2.cvtColor(tone, cv2.COLOR_LAB2RGB)[0, 0]))


@lru_cache(maxsize=64)
def _font(size: int, title: bool, cjk: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = (["msyh.ttc", "NotoSansCJK-Regular.ttc"] if cjk else [])
    names += ["georgia.ttf", "DejaVuSerif.ttf"] if title else ["segoeui.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _lettering(board: BoardGeometry, config: ProcessConfig) -> np.ndarray:
    w, h = board.width_px, board.height_px
    canvas = Image.new("L", (w, h))
    draw = ImageDraw.Draw(canvas)
    spec = (f"FR4 {config.board_thickness_mm:.1f}mm · {board.width_mm:.0f}x"
            f"{board.height_mm:.0f}mm · {config.surface_finish.value.upper()}")
    subtitle = config.back_subtitle
    if subtitle == ProcessConfig.model_fields["back_subtitle"].default:
        subtitle = f"COLLECTOR PCB · {config.surface_finish.value.upper()}"
    for i, (label, y, fraction) in enumerate([
        (config.back_title, 0.779, 0.043), (subtitle, 0.832, 0.023), (spec, 0.882, 0.017),
    ]):
        if not label:
            continue
        size = max(1, round(min(h * fraction, w * fraction * 1.6)))
        cjk = any(ord(c) > 0x2ff for c in label)
        font = _font(size, i == 0, cjk)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        if right-left > 0.75 * w:
            font = _font(max(1, int(size * 0.75 * w / (right-left))), i == 0, cjk)
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        draw.text(((w-left-right)/2, h*y-(top+bottom)/2), label, font=font, fill=255)
    return np.asarray(canvas)


def _cover(image: np.ndarray, board: BoardGeometry) -> np.ndarray:
    h, w = image.shape[:2]
    ratio = board.width_px / board.height_px
    cw, ch = min(w, max(1, round(h * ratio))), min(h, max(1, round(w / ratio)))
    x, y = (w-cw)//2, (h-ch)//2
    return _resize(image[y:y+ch, x:x+cw], board)


def _custom_back(image: np.ndarray, board: BoardGeometry, layers: ManufacturingLayers,
                 config: ProcessConfig) -> ManufacturingLayers:
    rgb = _cover(image, board)
    seg = segment_image_to_layers(rgb, config, board.px_per_mm)
    dx, dy = _pitch(board)
    analysis_board = board
    if abs(dx / dy - 1) > 0.02:
        # The ridge tracer works on a square-pixel analysis grid. Retain its
        # physical coordinates when transferring back to the manufacturing grid.
        ppm = max(rgb.shape[:2]) / max(board.width_mm, board.height_mm)
        analysis_board = replace(board, px_per_mm=ppm, width_px=max(1, round(board.width_mm * ppm)),
                                 height_px=max(1, round(board.height_mm * ppm)))
    gold = extract_gold_lines(rgb, seg, config, analysis_board)
    if analysis_board is not board:
        gold.gold_line_mask = _raster(gold.polylines, board)
    back = compose_and_enforce_drc(seg, gold, config, board)
    if config.craft_mode == CraftMode.COLOR_SILK_ENIG:
        apply_color_silk_top(rgb, seg, gold, back, config)
    layers.bottom_copper, layers.bottom_mask_open = back.top_copper, back.top_mask_open
    layers.bottom_silk, layers.bottom_color_silk_rgba = back.top_silk, back.top_color_silk_rgba
    layers.bottom_gold_surface_mask, layers.bottom_gold_polylines = back.gold_surface_mask, back.gold_polylines
    layers.bottom_emboss_mask = (back.top_emboss_mask if back.top_emboss_mask is not None
                                 else back.top_copper & ~back.top_mask_open)
    return layers


def apply_back_side(front_rgb: np.ndarray, layers: ManufacturingLayers, config: ProcessConfig,
                    back_rgb: np.ndarray | None = None) -> ManufacturingLayers:
    """Compose in direct back view. Only the physical drills change handedness here."""
    original = layers.board
    board = replace(original, holes=[replace(p, x_mm=original.width_mm-p.x_mm) for p in original.holes])
    mode = config.back_mode
    if mode == BackSideMode.CUSTOM_IMAGE:
        if back_rgb is not None:
            return _custom_back(back_rgb, board, layers, config)
        mode = BackSideMode.AUTO_CARD_BACK

    dx, dy = _pitch(board)
    interior, safe, rings = _geometry_masks(board, config.edge_clearance_mm)
    color = config.craft_mode == CraftMode.COLOR_SILK_ENIG
    paths: list[GoldPolyline] = []
    window = np.zeros_like(safe)
    plane = np.zeros_like(safe)
    if mode == BackSideMode.BACKLIT_WINDOW:
        # DRC supplies the original front-registered window when requested.
        if config.back_mask_window and not layers.bottom_gold_polylines:
            if layers.bottom_gold_surface_mask is None:
                window = cv2.flip(layers.bottom_mask_open, 1)
                plane = cv2.flip(layers.bottom_copper, 1)
            else:
                window = layers.bottom_mask_open & ~_halo(rings, _moat(config), dx, dy)
                plane = layers.bottom_copper
        else:
            _, aperture, _ = _geometry_masks(board, config.edge_clearance_mm + 1.0)
            # Full-color silk replaces the classic white separation. Use bright
            # print as a guide only where front copper actually transmits light.
            guide = layers.top_silk
            if color:
                guide = cv2.inRange(cv2.cvtColor(_resize(front_rgb, original), cv2.COLOR_RGB2GRAY), 152, 255)
            window = cv2.flip((guide | layers.gold_surface_mask) & ~layers.top_copper, 1) & aperture
            plane = safe & ~(window if config.back_copper_solid else aperture)
    else:
        paths = generate_frame_polylines(board, config)
        if mode == BackSideMode.AUTO_CARD_BACK:
            paths.extend(_medallion(board, config))
        if config.back_copper_solid or mode == BackSideMode.SOLID_COPPER_GOLD_FRAME:
            plane = safe

    gold = (_raster(paths, board) & safe) | rings
    plane = plane & safe & ~_halo(gold, _moat(config), dx, dy)
    window &= ~_halo(gold, _moat(config), dx, dy)
    if color:
        opened = (gold | window) & interior
        plane &= ~opened
        printable = interior.copy()
    else:
        opened = (_print_halo(gold, config.solder_mask_expansion_mm, dx, dy) | window) & interior
        plane &= ~opened
        printable = interior & ~_print_halo(opened, config.silk_clearance_mm, dx, dy)
    ink = _lettering(board, config) if mode == BackSideMode.AUTO_CARD_BACK else np.zeros_like(safe)
    layers.bottom_silk = np.zeros_like(safe) if color else cv2.threshold(ink, 96, 255, cv2.THRESH_BINARY)[1] & printable & safe
    layers.bottom_color_silk_rgba = None
    if color:
        background = _background(front_rgb)
        texture = np.empty((*interior.shape, 4), np.uint8)
        texture[..., :3] = background
        if cv2.countNonZero(ink):
            # Blend only glyph pixels; retain antialiasing on fine counters.
            glyph = ink != 0
            pigment = np.array([234, 212, 171])
            texture[glyph, :3] = background + ink[glyph, None] / 255 * (pigment - background)
        texture[..., 3] = printable
        layers.bottom_color_silk_rgba = texture
    layers.bottom_gold_polylines, layers.bottom_gold_surface_mask = paths, gold
    layers.bottom_copper, layers.bottom_mask_open = plane | gold, opened
    layers.bottom_emboss_mask = plane
    return layers


def render_pbr_metal_map(gold_mask: np.ndarray, emboss_mask: np.ndarray | None,
                         board_mask: np.ndarray, *, antialiased: bool = False) -> np.ndarray:
    """Pack foil coverage, masked-copper relief and exact routed substrate into RGB."""
    def as_byte(mask: np.ndarray) -> np.ndarray:
        if mask.dtype == np.bool_:
            return mask.astype(np.uint8) * 255
        return mask.astype(np.uint8, copy=False)

    board = as_byte(board_mask)
    foil = as_byte(gold_mask)
    if not antialiased:
        foil = cv2.GaussianBlur(foil, (3, 3), 0.52)
    relief = np.zeros_like(board) if emboss_mask is None else as_byte(emboss_mask)
    return cv2.merge((foil & board, relief & board, board))
