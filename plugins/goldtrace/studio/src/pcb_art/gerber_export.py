"""Fabrication and artwork archives. Only CAM output changes the Y axis."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any
import json
import math
import re
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
from zlib import error as ZlibError

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree
from skimage.measure import find_contours

from .bezier import _fit_cubic_bezier_tokens, _points
from .drc import _halo
from .models import BoardGeometry, CraftMode, GoldPolyline, ManufacturingLayers, ProcessConfig


_LAYERS = (
    ("Top_Copper", "GTL", "top_copper"),
    ("Top_SolderMask", "GTS", "top_mask_open"),
    ("Top_Silkscreen", "GTO", "top_silk"),
    ("Bottom_Copper", "GBL", "bottom_copper"),
    ("Bottom_SolderMask", "GBS", "bottom_mask_open"),
)
_GERBERS = {ext for _, ext, _ in _LAYERS} | {"GBO", "GKO"}
_SCALE = 1_000_000


def _check_inputs(layers: ManufacturingLayers, project: str) -> None:
    if not project.strip() or re.search(r'[\\/:*?"<>|\x00-\x1f]', project):
        raise ValueError("Project name must be a single filename component.")
    board = layers.board
    if not all(math.isfinite(v) and 0 < round(v * _SCALE) < 10**10 for v in
               (board.width_mm, board.height_mm)):
        raise ValueError("Board dimensions must fit the metric 4.6 coordinate format.")
    if not math.isfinite(board.px_per_mm) or board.px_per_mm <= 0:
        raise ValueError("Invalid board raster scale.")
    if not math.isfinite(board.corner_radius_mm) or board.corner_radius_mm < 0:
        raise ValueError("Invalid corner radius.")
    for _, _, attr in _LAYERS:
        mask = getattr(layers, attr)
        if mask.shape != (board.height_px, board.width_px) or mask.size == 0:
            raise ValueError(f"{attr} must match the board raster dimensions.")
    if layers.bottom_silk is not None and layers.bottom_silk.shape != (board.height_px, board.width_px):
        raise ValueError("bottom_silk must match the board raster dimensions.")
    for line in (*layers.gold_polylines, *layers.bottom_gold_polylines):
        points = np.asarray(line.points_mm)
        if (points.ndim != 2 or points.shape[1] != 2 or
                len(points) < (3 if line.closed else 2) or not np.isfinite(points).all()):
            raise ValueError("Invalid gold polyline vertices.")
        if not math.isfinite(line.width_mm) or round(line.width_mm, 4) <= 0:
            raise ValueError("Invalid gold aperture diameter.")
        if np.any(np.abs(points) >= 10000) or len(np.unique(points, axis=0)) < (3 if line.closed else 2):
            raise ValueError("Gold path exceeds the coordinate format or has too few distinct vertices.")
    for hole in board.holes:
        if (not all(map(math.isfinite, (hole.x_mm, hole.y_mm, hole.diameter_mm))) or
                round(hole.diameter_mm, 6) <= 0):
            raise ValueError("Invalid drill geometry.")


def _mm(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _decimal(value: float) -> str:
    """Unambiguous Excellon decimals, with at least three fractional digits."""
    whole, fraction = f"{value:.6f}".split(".")
    return whole + "." + fraction.rstrip("0").ljust(3, "0")


def _outline_loops(board: BoardGeometry) -> list[np.ndarray]:
    if board.outline_mm is None:
        return [_rounded_rect_outline(board)]
    return [np.asarray(loop, dtype=float) for loop in (board.outline_mm, *board.cutouts_mm)]


def _rounded_rect_outline(board: BoardGeometry) -> np.ndarray:
    w, h = board.width_mm, board.height_mm
    r = min(board.corner_radius_mm, w / 2, h / 2)
    if r == 0:
        return np.array([(0, 0), (w, 0), (w, h), (0, h)])
    points = []
    for cx, cy, start in ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180)):
        for angle in np.deg2rad(np.linspace(start, start + 90, 17)):
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return np.array(points)


def _raster_strokes(layers: ManufacturingLayers) -> np.ndarray:
    """Reproduce the stroke stamp used by gold_lines, including its pixel rounding."""
    board = layers.board
    mask = np.zeros((board.height_px, board.width_px), np.uint8)
    for line in layers.gold_polylines:
        pts = np.rint(line.points_mm * board.px_per_mm - 0.5).astype(np.int32)
        thickness = max(1, round(line.width_mm * board.px_per_mm))
        cv2.polylines(mask, [pts], line.closed, 255, thickness, cv2.LINE_8)
    return mask


def _base_masks(layers: ManufacturingLayers, config: ProcessConfig) -> Iterator[np.ndarray]:
    board = layers.board
    dx, dy = board.width_mm / board.width_px, board.height_mm / board.height_px
    stamp = _raster_strokes(layers)
    for _, ext, attr in _LAYERS:
        mask = np.where(getattr(layers, attr), np.uint8(255), np.uint8(0))
        if layers.gold_polylines and ext in ("GTL", "GTS"):
            footprint = stamp
            if ext == "GTS" and config.craft_mode not in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART):
                footprint = _halo(stamp, config.solder_mask_expansion_mm, dx, dy)
            # Clear 1px rasterization mismatch ghosts around pure vector strokes while preserving real fills.
            footprint_clean = cv2.dilate(footprint, np.ones((3, 3), np.uint8))
            rest = mask & ~footprint_clean
            overlap = cv2.dilate(rest, np.ones((7, 7), np.uint8))
            mask &= overlap
        yield mask


def _fills(mask: np.ndarray, board: BoardGeometry) -> Iterator[list[list[Any]]]:
    shells: dict[int, list[Polygon]] = {}
    holes: dict[int, list[np.ndarray]] = {}
    for index, parent, dark, points in _region_boundaries(mask, board):
        coords = np.round(points * [1000 / 25.4, -1000 / 25.4], 3)
        if dark:
            shells.setdefault(index, []).append(Polygon(coords))
        else:
            holes.setdefault(parent, []).append(coords)
    for index, parts in shells.items():
        interiors: list[list[np.ndarray]] = [[] for part in parts]
        for hole in holes.get(index, []):
            owner = 0
            if len(parts) > 1:
                sample = Polygon(hole).representative_point()
                owner = next(position for position, part in enumerate(parts) if part.covers(sample))
            interiors[owner].append(hole)
        for part, inner in zip(parts, interiors):
            poly = Polygon(part.exterior, inner)
            if not poly.is_valid:
                poly = poly.buffer(0)
            pieces = (poly,) if poly.geom_type == "Polygon" else getattr(poly, "geoms", ())
            for piece in pieces:
                if piece.is_empty or piece.area <= 1e-4:
                    continue
                oriented = orient(piece, sign=1.0)
                rings = []
                for ring in (oriented.exterior, *oriented.interiors):
                    coords = np.asarray(ring.coords)
                    if len(coords) >= 4 and abs(Polygon(coords).area) > 1e-5:
                        rings.append(_fit_cubic_bezier_tokens(coords))
                if rings:
                    yield rings


def _regions(mask: np.ndarray, board: BoardGeometry) -> Iterator[tuple[bool, np.ndarray]]:
    for rings in _fills(mask, board):
        for index, path in enumerate(rings):
            points = np.asarray(_points(path, True)) * [0.0254, -0.0254]
            yield index == 0, np.clip(points[:-1], 0, [board.width_mm, board.height_mm])


def _smooth_vector_ring(pts: np.ndarray, corner_deg: float = 52.0) -> np.ndarray:
    """Corner-preserving 2-pass Chaikin B-spline subdivision (Potrace-grade smooth curves)."""
    if len(pts) < 5:
        return pts
    arr = pts.astype(np.float64)
    for _ in range(2):
        m = len(arr)
        if m < 4:
            break
        prev_p = np.roll(arr, 1, axis=0)
        next_p = np.roll(arr, -1, axis=0)
        v1 = arr - prev_p
        v2 = next_p - arr
        l1 = np.hypot(v1[:, 0], v1[:, 1]) + 1e-12
        l2 = np.hypot(v2[:, 0], v2[:, 1]) + 1e-12
        cos_a = np.clip((v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (l1 * l2), -1.0, 1.0)
        is_corner = np.degrees(np.arccos(cos_a)) >= corner_deg
        out: list[np.ndarray] = []
        for i in range(m):
            a = arr[i]
            b = arr[(i + 1) % m]
            ci, cj = bool(is_corner[i]), bool(is_corner[(i + 1) % m])
            if ci and cj:
                out.append(a)
            elif ci:
                out.append(a)
                out.append(0.25 * a + 0.75 * b)
            elif cj:
                out.append(0.75 * a + 0.25 * b)
            else:
                out.append(0.75 * a + 0.25 * b)
                out.append(0.25 * a + 0.75 * b)
        arr = np.asarray(out, dtype=np.float64)
    return arr


def _region_boundaries(
    mask: np.ndarray, board: BoardGeometry,
) -> Iterator[tuple[int, int, bool, np.ndarray]]:
    """Extract Potrace-grade smooth sub-pixel vector boundaries (zero staircases, zero wobble)."""
    if not cv2.countNonZero(mask):
        return
    h, w = mask.shape
    dx, dy = board.width_mm / w, board.height_mm / h
    # Pad by 2px so shapes touching the board edge close cleanly, then 2x-upsample +
    # subtle Gaussian smooth to eliminate Manhattan staircases while preserving exact line width.
    pad = cv2.copyMakeBorder((mask > 0).astype(np.float32), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0.0)
    up = cv2.resize(pad, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(up, (0, 0), 1.05)

    # Coarse simplify removes low-frequency 1-6px raster quantization wobble (~0.55 px),
    # then 2-pass corner-preserving Chaikin turns smooth runs into C2 B-spline curves.
    coarse_tol = min(0.030, max(0.015, 0.54 * min(dx, dy)))
    fine_tol = 0.004
    min_poly_area = max(1e-5, 0.15 * dx * dy)

    polys: list[Polygon] = []
    for contour in find_contours(smooth, 0.5):
        if len(contour) < 4:
            continue
        xs = np.clip((contour[:, 1] - 3.5) * 0.5 * dx, 0.0, board.width_mm)
        ys = np.clip((contour[:, 0] - 3.5) * 0.5 * dy, 0.0, board.height_mm)
        poly = Polygon(np.column_stack((xs, ys)))
        if not poly.is_valid:
            poly = poly.buffer(0)
        parts = (poly,) if poly.geom_type == "Polygon" else getattr(poly, "geoms", ())
        for part in parts:
            if part.is_empty or part.area < min_poly_area:
                continue
            coarse = part.simplify(coarse_tol, preserve_topology=True)
            if not coarse.is_empty and coarse.geom_type == "Polygon" and len(coarse.exterior.coords) >= 6:
                pts = _smooth_vector_ring(np.asarray(coarse.exterior.coords[:-1]), corner_deg=52.0)
                pts[:, 0] = np.clip(pts[:, 0], 0.0, board.width_mm)
                pts[:, 1] = np.clip(pts[:, 1], 0.0, board.height_mm)
                cand = Polygon(pts)
                if not cand.is_valid:
                    cand = cand.buffer(0)
                sp = cand.simplify(fine_tol, preserve_topology=True)
            else:
                sp = part.simplify(min(0.010, coarse_tol * 0.5), preserve_topology=True)
            if sp.is_empty or not sp.is_valid:
                sp = part
            if sp.geom_type == "Polygon" and sp.area >= min_poly_area:
                polys.append(sp)
            elif hasattr(sp, "geoms"):
                for sub in sp.geoms:
                    if sub.geom_type == "Polygon" and sub.area >= min_poly_area:
                        polys.append(sub)

    if not polys:
        return

    # Sort descending by area so every enclosing contour precedes every nested contour.
    polys.sort(key=lambda p: p.area, reverse=True)
    tree = STRtree(polys)
    parents = [-1] * len(polys)
    depths = [0] * len(polys)
    for i, poly in enumerate(polys):
        pt = poly.representative_point()
        candidates = tree.query(pt)
        best_parent = -1
        for cand in candidates:
            c_idx = int(cand)
            if c_idx < i and polys[c_idx].contains(pt):
                # Since polys are sorted largest->smallest, larger index = smaller enclosing parent
                if c_idx > best_parent:
                    best_parent = c_idx
        parents[i] = best_parent
        depths[i] = 0 if best_parent < 0 else depths[best_parent] + 1

    for i, poly in enumerate(polys):
        dark = (depths[i] % 2 == 0)
        pts = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        if len(pts) >= 3:
            yield i, parents[i], dark, pts


def _cam_path(points: np.ndarray, height: float, closed: bool) -> Iterator[str]:
    xy = np.array(points, dtype=float, copy=True)
    xy[:, 1] = height - xy[:, 1]
    coords = np.rint(xy * _SCALE).astype(np.int64)
    if np.any(np.abs(coords) >= 10**10):
        raise ValueError("Coordinate exceeds the Gerber 4.6 format.")
    x, y = coords[0]
    yield f"X{x}Y{y}D02*"
    previous = (x, y)
    for x, y in coords[1:]:
        if (x, y) != previous:
            yield f"X{x}Y{y}D01*"
            previous = (x, y)
    x, y = coords[0]
    if closed and previous != (x, y):
        yield f"X{x}Y{y}D01*"


def _gerber(board: BoardGeometry, mask: np.ndarray | None,
            lines: list[GoldPolyline], expansion: float = 0.0) -> str:
    widths = sorted({round(line.width_mm + 2 * expansion, 4) for line in lines}, reverse=True)
    pens = {w: i for i, w in enumerate(widths or [0.1], 10)}
    out = ["G04 GoldTrace Studio*", "%FSLAX46Y46*%", "%MOMM*%"]
    out.extend(f"%ADD{pen}C,{w:.4f}*%" for w, pen in pens.items())
    out.extend(("%LPD*%", "G01*", "D10*"))
    if mask is None:
        for loop in _outline_loops(board):
            out.extend(_cam_path(loop, board.height_mm, True))
    else:
        dark = True
        for polarity, points in _regions(mask, board):
            if polarity != dark:
                out.append("%LPD*%" if polarity else "%LPC*%")
                dark = polarity
            out.append("G36*")
            out.extend(_cam_path(points, board.height_mm, True))
            out.append("G37*")
        if not dark:
            out.append("%LPD*%")
        pen = 10
        for line in lines:
            next_pen = pens[round(line.width_mm + 2 * expansion, 4)]
            if pen != next_pen:
                out.append(f"D{next_pen}*")
                pen = next_pen
            out.extend(_cam_path(line.points_mm, board.height_mm, line.closed))
    return "\n".join([*out, "M02*", ""])


def _drills(board: BoardGeometry) -> str:
    sizes = sorted({_decimal(h.diameter_mm) for h in board.holes}, key=float)
    out = ["M48", ";DRILL file {GoldTrace Studio}", "FMAT,2", "METRIC,TZ"]
    out.extend(f"T{i:02}C{size}" for i, size in enumerate(sizes, 1))
    out.extend(("%", "G90", "G05"))
    for i, size in enumerate(sizes, 1):
        out.append(f"T{i:02}")
        for hole in board.holes:
            if _decimal(hole.diameter_mm) == size:
                out.append(f"X{_decimal(hole.x_mm)}Y{_decimal(board.height_mm - hole.y_mm)}")
    return "\n".join([*out, "T00", "M30", ""])


def _mirror_x_mask(mask: np.ndarray) -> np.ndarray:
    """Mirror a back-viewing mask horizontally into top-through Gerber space."""
    return np.ascontiguousarray(mask[:, ::-1])


def _mirror_x_polylines(lines: list[GoldPolyline], width_mm: float) -> list[GoldPolyline]:
    mirrored: list[GoldPolyline] = []
    for line in lines:
        pts = np.asarray(line.points_mm, dtype=np.float64).copy()
        pts[:, 0] = width_mm - pts[:, 0]
        mirrored.append(GoldPolyline(pts, line.width_mm, line.tier, line.closed, line.salience))
    return mirrored


def _raster_strokes_list(lines: list[GoldPolyline], board: BoardGeometry) -> np.ndarray:
    mask = np.zeros((board.height_px, board.width_px), np.uint8)
    for line in lines:
        pts = np.rint(line.points_mm * board.px_per_mm - 0.5).astype(np.int32)
        thickness = max(1, round(line.width_mm * board.px_per_mm))
        cv2.polylines(mask, [pts], line.closed, 255, thickness, cv2.LINE_8)
    return mask


def _subtract_strokes(mask: np.ndarray, lines: list[GoldPolyline], board: BoardGeometry,
                      expansion_mm: float) -> np.ndarray:
    if not lines:
        return mask
    dx, dy = board.width_mm / board.width_px, board.height_mm / board.height_px
    footprint = _raster_strokes_list(lines, board)
    if expansion_mm > 0:
        footprint = _halo(footprint, expansion_mm, dx, dy)
    footprint_clean = cv2.dilate(footprint, np.ones((3, 3), np.uint8))
    rest = mask & ~footprint_clean
    overlap = cv2.dilate(rest, np.ones((7, 7), np.uint8))
    return mask & overlap


def _color_png_600dpi(rgba: np.ndarray, board: BoardGeometry) -> bytes:
    w = max(board.width_px, math.ceil(board.width_mm * 600 / 25.4))
    h = max(board.height_px, math.ceil(board.height_mm * 600 / 25.4))
    dpi = (w / board.width_mm * 25.4, h / board.height_mm * 25.4)
    if rgba.shape[1] != w or rgba.shape[0] != h:
        resized = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_LANCZOS4)
        # The alpha channel is a stencil. Interpolation would reintroduce ink
        # over the metal even where the source opening was fully transparent.
        resized[..., 3] = cv2.resize(rgba[..., 3], (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    else:
        resized = rgba
    return _png(Image.fromarray(resized), dpi)


def _write_color_silk(archive: ZipFile, layers: ManufacturingLayers, project_name: str) -> str:
    """Attach each actual color layer in direct view and describe the EDA handoff."""
    board = layers.board
    files = []
    payloads = []
    for side, label, payload, rgba in (
        ("Top", "顶层丝印", ".FCTS", layers.top_color_silk_rgba),
        ("Bottom", "底层丝印", ".FCBS", layers.bottom_color_silk_rgba),
    ):
        if rgba is None:
            continue
        filename = f"ColorSilk_{project_name}_{side}_600DPI.png"
        archive.writestr(filename, _color_png_600dpi(rgba, board))
        files.append(f"{label}  {filename}\n")
        payloads.append(payload)
    if not files:
        return ""
    size = f"{_mm(board.width_mm)} × {_mm(board.height_mm)} mm"
    return (
        "\n彩色丝印需要在嘉立创 EDA 专业版中原生导出后再下单。\n"
        "本包仅附彩印 PNG 原图，不含彩印专有生产数据。\n"
        + "".join(files)
        + f"在对应工程中开启彩色丝印工艺。手动放置时选「放置原图」，尺寸为 {size}。\n"
        "彩印 PNG 按各面正视方向保存。在双面 3D 预览中检查方向、孔位和露铜避让。\n"
        "核对整板阻焊颜色、表面处理及工厂支持的组合，运行 DRC，再勾选「导出彩色丝印」。\n"
        f"核对原生制造包中的 {'、'.join(payloads)} 和 .FCBO 彩印板框。\n"
    )


def _prepared_layers(
    layers: ManufacturingLayers, config: ProcessConfig,
) -> Iterator[tuple[str, str, np.ndarray, list[GoldPolyline], float]]:
    board = layers.board
    bottom_lines = _mirror_x_polylines(layers.bottom_gold_polylines, board.width_mm)
    has_back_design = (
        bool(bottom_lines) or layers.bottom_silk is not None
        or layers.bottom_color_silk_rgba is not None or layers.bottom_gold_surface_mask is not None
    )
    for (label, ext, _), mask in zip(_LAYERS, _base_masks(layers, config)):
        eff_back_craft = (config.craft_mode if config.back_craft_mode == "same"
                          else CraftMode(config.back_craft_mode))
        if ext == "GTS":
            expansion = 0.0 if config.craft_mode in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART) else config.solder_mask_expansion_mm
        elif ext == "GBS":
            expansion = 0.0 if eff_back_craft in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART) else config.solder_mask_expansion_mm
        else:
            expansion = 0.0
        lines: list[GoldPolyline] = []
        if ext in ("GTL", "GTS"):
            lines = layers.gold_polylines
        elif ext in ("GBL", "GBS"):
            lines = bottom_lines
            if has_back_design:
                mask = _mirror_x_mask(mask)
            if lines:
                mask = _subtract_strokes(mask, lines, board, expansion)
        yield label, ext, mask, lines, expansion
    if layers.bottom_silk is not None:
        bottom = _mirror_x_mask(np.where(layers.bottom_silk, np.uint8(255), np.uint8(0)))
    else:
        bottom = np.zeros((board.height_px, board.width_px), np.uint8)
    yield "Bottom_Silkscreen", "GBO", bottom, [], 0.0


def export_gerber_zip(layers: ManufacturingLayers, config: ProcessConfig,
                      project_name: str = "GoldTrace_Art") -> bytes:
    """Export registered double-sided Gerber layers, drills, and optional Color Silkscreen files."""
    _check_inputs(layers, project_name)
    board = layers.board
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        for label, ext, mask, lines, expansion in _prepared_layers(layers, config):
            archive.writestr(f"{project_name}_{label}.{ext}", _gerber(board, mask, lines, expansion))
        archive.writestr(f"{project_name}_Board_Outline.GKO", _gerber(board, None, []))
        archive.writestr(f"{project_name}_Drill.DRL", _drills(board))
        archive.writestr("DRC_Report.json", layers.drc_report.model_dump_json(indent=2))

        color_note = _write_color_silk(archive, layers, project_name)
        size = f"{_mm(board.width_mm)} × {_mm(board.height_mm)} mm"
        thick = f"{config.board_thickness_mm:g} mm"
        finish = config.surface_finish.value.upper()
        back_color = config.mask_color if config.back_craft_mode == "same" else config.back_mask_color
        archive.writestr("README_JLCPCB.txt", (
            f"双层 FR4，板厚 {thick}，板框 {size}，表面处理 {finish}。\n"
            f"设计阻焊颜色为正面 {config.mask_color.value}、背面 {back_color.value}。\n"
            "背面 Gerber (GBL/GBS/GBO) 采用从顶面透视的 CAM 坐标。\n"
            "本地检查仅供参考，下单前请复核板框、钻孔、图层方向和生产规则。\n"
            f"{color_note}"))
    return data.getvalue()


def _native_path_to_svg_d(path: list[Any], cx: float, cy: float, sign: float) -> str:
    """Convert an EasyEDA local IMAGE path (mil) into an SVG path string (mm)."""
    if len(path) < 4:
        return ""
    mm_per_mil = 0.0254

    def _pt(lx: float, ly: float) -> str:
        x_mm = (cx + sign * lx) * mm_per_mil
        y_mm = -(cy + ly) * mm_per_mil
        return f"{_mm(x_mm)} {_mm(y_mm)}"

    parts = [f"M{_pt(float(path[0]), float(path[1]))}"]
    idx = 2
    cmd = ""
    while idx < len(path):
        token = path[idx]
        if isinstance(token, str):
            cmd = token
            idx += 1
            continue
        if cmd == "L" and idx + 1 < len(path):
            parts.append(f"L{_pt(float(path[idx]), float(path[idx + 1]))}")
            idx += 2
        elif cmd == "C" and idx + 5 < len(path):
            p1 = _pt(float(path[idx]), float(path[idx + 1]))
            p2 = _pt(float(path[idx + 2]), float(path[idx + 3]))
            p3 = _pt(float(path[idx + 4]), float(path[idx + 5]))
            parts.append(f"C{p1} {p2} {p3}")
            idx += 6
        else:
            break
    parts.append("Z")
    return " ".join(parts)


def _svg(board: BoardGeometry, lines: list[GoldPolyline],
         native_specs: list[Any] | None = None, *, bottom: bool = False) -> bytes:
    w, h = _mm(board.width_mm), _mm(board.height_mm)
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=f"{w}mm",
                      height=f"{h}mm", viewBox=f"0 0 {w} {h}", fill="none")
    outline = ET.SubElement(root, "g", id="board-outline", stroke="#595959")
    if board.outline_mm is None:
        radius = _mm(min(board.corner_radius_mm, board.width_mm / 2, board.height_mm / 2))
        ET.SubElement(outline, "rect", width=w, height=h, rx=radius, ry=radius, attrib={"stroke-width": "0.1"})
    else:
        for loop in _outline_loops(board):
            path = "M" + " L".join(f"{_mm(horizontal)} {_mm(vertical)}" for horizontal, vertical in loop)
            ET.SubElement(outline, "path", d=path + " Z", attrib={"stroke-width": "0.1"})
    holes = ET.SubElement(root, "g", id="drill-holes", stroke="#595959")
    for hole in board.holes:
        ET.SubElement(holes, "circle", cx=_mm(hole.x_mm), cy=_mm(hole.y_mm),
                      r=_mm(hole.diameter_mm / 2), attrib={"stroke-width": "0.1"})
    # The viewBox maps one user unit to one physical mm, including stroke-width.
    for tier in ("primary", "secondary"):
        group = ET.SubElement(root, "g", id=tier, stroke="#c79a38",
                              attrib={"stroke-linecap": "round", "stroke-linejoin": "round"})
        for line in lines:
            if line.tier == tier:
                path = "M" + " L".join(f"{_mm(x)} {_mm(y)}" for x, y in line.points_mm)
                ET.SubElement(group, "path", d=path + (" Z" if line.closed else ""),
                              attrib={"stroke-width": _mm(line.width_mm)})
    if native_specs:
        native_group = ET.SubElement(root, "g", id="native-vectors", fill="#c79a38",
                                     stroke="none", attrib={"fill-rule": "evenodd"})
        sign = -1.0 if bottom else 1.0
        for spec in native_specs:
            cx = float(spec.start_x) + sign * (float(spec.width) / 2.0)
            cy = float(spec.start_y) - float(spec.height) / 2.0
            d_chunks = [
                d for d in (_native_path_to_svg_d(p, cx, cy, sign) for p in spec.paths) if d
            ]
            if d_chunks:
                ET.SubElement(native_group, "path", d=" ".join(d_chunks))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _png(image: Image.Image, dpi: tuple[float, float]) -> bytes:
    stream = BytesIO()
    image.save(stream, "PNG", dpi=dpi)
    return stream.getvalue()


def export_svg_and_png_zip(layers: ManufacturingLayers, config: ProcessConfig,
                           preview_png_bytes: bytes | None = None,
                           project_name: str = "GoldTrace_Art") -> bytes:
    """Export mm-scaled SVG and 1-bit layer images with common import anchors."""
    _check_inputs(layers, project_name)
    board = layers.board
    w = max(board.width_px, math.ceil(board.width_mm * 600 / 25.4))
    h = max(board.height_px, math.ceil(board.height_mm * 600 / 25.4))
    sx, sy = w / board.width_mm, h / board.height_mm
    dpi = (sx * 25.4, sy * 25.4)
    # Fiducials are outside the board and determine the same import bounding
    # box even when an EDA importer crops the image to foreground pixels.
    mx, my = math.ceil(sx), math.ceil(sy)
    ax, ay = max(1, mx // 2), max(1, my // 2)
    def _native_list(layer_ids: tuple[int, ...]) -> list[Any]:
        for lid in layer_ids:
            val = layers.native_images.get(lid)
            if val:
                return val if isinstance(val, list) else [val]
        return []

    top_native = _native_list((5, 1, 3)) if not layers.gold_polylines else []
    bot_native = _native_list((6, 2, 4))
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            f"{project_name}_Gold_Vectors.svg",
            _svg(board, layers.gold_polylines, native_specs=top_native, bottom=False),
        )
        for label, ext, base, lines, expansion in _prepared_layers(layers, config):
            if ext == "GBL" and (lines or bot_native):
                archive.writestr(
                    f"{project_name}_Bottom_Gold_Vectors.svg",
                    _svg(board, lines, native_specs=[] if lines else bot_native, bottom=True),
                )
            raster = cv2.resize(base, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
            # Buffer in mm before applying the independent X and Y pixel scales.
            for line in lines:
                diameter = line.width_mm + 2 * expansion
                coords = line.points_mm
                if line.closed:
                    coords = np.vstack((coords, coords[0]))
                land = LineString(coords).buffer(diameter / 2)
                rings = [land.exterior, *land.interiors]
                pixels = [np.rint((np.asarray(ring.coords) * (sx, sy) - 0.5) * 256)
                          .astype(np.int32) for ring in rings]
                cv2.fillPoly(raster, pixels, 255, shift=8)
            raw = Image.fromarray(raster).convert("1", dither=Image.Dither.NONE)
            archive.writestr(f"{label}.png", _png(raw, dpi))
            framed = Image.new("1", (w + 2 * mx, h + 2 * my))
            framed.paste(raw, (mx, my))
            for x in (0, framed.width - ax):
                for y in (0, framed.height - ay):
                    framed.paste(255, (x, y, x + ax, y + ay))
            archive.writestr(f"easyeda_png/{label}_positive.png", _png(framed, dpi))
            archive.writestr(f"easyeda_png/{label}_inverted.png", _png(ImageOps.invert(framed), dpi))
        color_note = _write_color_silk(archive, layers, project_name)
        archive.writestr("easyeda_png/README.txt", (
            "白色为图形选 positive，黑色为图形选 inverted。每层用相同左上锚点和全图尺寸。\n"
            "定位方块在板外，导入对齐后删除。根目录 PNG 没有定位块。\n"
            "普通底层黑白图与底面 SVG 和 Gerber 均按从顶面透视的坐标保存。导入后请检查翻板方向。\n"
            "SVG 仅含板框、孔和可用的矢量笔画。如需完整铜、阻焊开窗和普通丝印，请使用分层 PNG。\n"
            "Use positive for white features, inverted for black features. GTS/GBS are openings.\n"
            f"Set anchored width × height to {_mm((w + 2 * mx) / sx)} × {_mm((h + 2 * my) / sy)} mm.\n"
            f"The board starts {_mm(mx / sx)} mm right and {_mm(my / sy)} mm down from the top left.\n"
            "Align all layers, then delete the four off-board squares. Root PNGs are board-sized.\n"
            f"{color_note}"))
        if preview_png_bytes is not None:
            archive.writestr("Preview.png", preview_png_bytes)
    return data.getvalue()


@dataclass
class _Inspection:
    bounds: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    operations: int = 0

    def include(self, x: float, y: float, radius: float = 0.0) -> None:
        b = self.bounds
        if b:
            b[0], b[1] = min(b[0], x - radius), min(b[1], y - radius)
            b[2], b[3] = max(b[2], x + radius), max(b[3], y + radius)
        else:
            b.extend((x - radius, y - radius, x + radius, y + radius))


# The self-checker recognizes the absolute, linear, circular-aperture dialect
# written above. Reject unknown commands rather than guessing their geometry.
_TOKEN = re.compile(r"\s*(%[^%*]*\*%|[^%*\s][^%*]*\*)")
_DEC = r"(?:\d+(?:\.\d*)?|\.\d+)"
_APERTURE = re.compile(rf"%ADD([1-9]\d+)C,({_DEC})\*%")
_COORD = re.compile(r"(?:X([+-]?\d{1,10}))?(?:Y([+-]?\d{1,10}))?D0([123])\*")


def _diameter(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Invalid aperture or drill diameter")
    return result


def _closed(points: list[tuple[float, float]], label: str) -> None:
    if len(points) < 4 or points[-1] != points[0] or len(set(points)) < 3:
        raise ValueError(f"Open or degenerate {label}")
    if not Polygon(points).is_valid:
        raise ValueError(f"Self-intersecting or degenerate {label}")


def _inspect_gerber(source: str, outline: bool, result: _Inspection) -> None:
    pens: dict[int, float] = {}
    pen = 0
    headers: set[str] = set()
    dark: bool | None = None
    ended = False
    previous: tuple[float, float] | None = None
    contour: list[tuple[float, float]] | None = None
    profile: list[tuple[float, float]] = []
    offset = 0
    source = source.rstrip()
    while offset < len(source):
        token = _TOKEN.match(source, offset)
        if not token or ended:
            raise ValueError(f"Unexpected data at character {offset}")
        cmd = token[1]
        offset = token.end()
        if cmd.startswith("G04"):
            continue
        if cmd in ("%FSLAX46Y46*%", "%MOMM*%"):
            if cmd in headers or pens:
                raise ValueError("Duplicate or misplaced format/units header")
            headers.add(cmd)
            continue
        if "%FSLAX46Y46*%" not in headers or "%MOMM*%" not in headers:
            raise ValueError("Missing %FSLAX46Y46*% or %MOMM*% header")
        if match := _APERTURE.fullmatch(cmd):
            code = int(match[1])
            if code in pens or contour is not None:
                raise ValueError("Duplicate or misplaced aperture definition")
            pens[code] = _diameter(match[2])
        elif cmd in ("%LPD*%", "%LPC*%"):
            if contour is not None or (dark is None and cmd == "%LPC*%"):
                raise ValueError("Polarity change inside region")
            dark = cmd == "%LPD*%"
        elif cmd == "G01*":
            continue
        elif match := re.fullmatch(r"D([1-9]\d+)\*", cmd):
            pen = int(match[1])
            if pen not in pens or contour is not None:
                raise ValueError("Undefined aperture or aperture change inside region")
        elif cmd == "G36*":
            if contour is not None or outline:
                raise ValueError("Unexpected region start")
            contour = []
        elif cmd == "G37*":
            if contour is None:
                raise ValueError("Unmatched G37")
            _closed(contour, "region")
            contour = None
        elif cmd == "M02*":
            if not pens or not dark or contour is not None:
                raise ValueError("Missing aperture, dark polarity, or unclosed region at EOF")
            ended = True
        elif match := _COORD.fullmatch(cmd):
            xs, ys, op = match.groups()
            if ((xs is None and ys is None) or not pen or dark is None or
                    (previous is None and (xs is None or ys is None))):
                raise ValueError("Incomplete coordinate, missing polarity, or missing aperture")
            x = int(xs) / _SCALE if xs is not None else previous[0]
            y = int(ys) / _SCALE if ys is not None else previous[1]
            point = (x, y)
            if contour is not None:
                if op != ("1" if contour else "2"):
                    raise ValueError("Region must start with a move and continue with draws")
                contour.append(point)
            if outline:
                if op == "2" and profile:
                    _closed(profile, "board outline")
                    profile.clear()
                if not dark or op != ("1" if profile else "2"):
                    raise ValueError("Expected continuous dark outline contours")
                profile.append(point)
            if op in ("1", "3"):
                radius = 0.0 if outline or contour is not None else pens[pen] / 2
                if op == "1":
                    if previous is None:
                        raise ValueError("Draw without an initial position")
                    result.include(*previous, radius)
                result.include(x, y, radius)
                result.operations += 1
            previous = point
        else:
            raise ValueError(f"Malformed or unsupported Gerber command {cmd[:64]!r}")
    if not ended:
        raise ValueError("Missing M02* EOF")
    if outline:
        _closed(profile, "board outline")


def _inspect_drills(source: str, result: _Inspection) -> None:
    commands = [line.split(";", 1)[0].strip() for line in source.splitlines()]
    commands = [cmd for cmd in commands if cmd]
    if not commands or commands[0] != "M48" or commands[-1] != "M30" or "%" not in commands:
        raise ValueError("Missing M48 header, header terminator, or M30 EOF")
    split = commands.index("%")
    if commands[1:split].count("METRIC,TZ") != 1:
        raise ValueError("Missing or duplicate METRIC,TZ")
    tools: dict[int, float] = {}
    for cmd in commands[1:split]:
        if cmd in ("METRIC,TZ", "FMAT,2"):
            continue
        match = re.fullmatch(rf"T(\d+)C({_DEC})", cmd)
        if not match or int(match[1]) == 0 or int(match[1]) in tools:
            raise ValueError(f"Invalid drill tool definition {cmd[:64]!r}")
        tools[int(match[1])] = _diameter(match[2])
    tool = 0
    for cmd in commands[split + 1:-1]:
        if cmd in ("G90", "G05"):
            continue
        if match := re.fullmatch(r"T(\d+)", cmd):
            tool = int(match[1])
            if tool and tool not in tools:
                raise ValueError("Undefined drill tool")
        elif match := re.fullmatch(r"X([+-]?\d+\.\d+)Y([+-]?\d+\.\d+)", cmd):
            if not tool:
                raise ValueError("Drill hit without a tool")
            x, y = float(match[1]), float(match[2])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Invalid drill coordinate")
            result.include(x, y, tools[tool] / 2)
            result.operations += 1
        else:
            raise ValueError(f"Malformed or unsupported drill command {cmd[:64]!r}")


def validate_gerber_zip(zip_bytes: bytes) -> dict[str, object]:
    """Check the studio's CAM dialect and compare plotted extents with the profile.

    bbox_mm is [xmin, ymin, xmax, ymax], or None for a blank layer. Stroke
    and drill diameters count towards extents; the route is measured on center.
    """
    errors: list[str] = []
    checks: dict[str, _Inspection] = {}
    by_ext: dict[str, str] = {}
    size: tuple[float, float] | None = None
    try:
        with ZipFile(BytesIO(zip_bytes)) as archive:
            for info in archive.infolist():
                name = info.filename
                ext = name.rsplit(".", 1)[-1].upper()
                if ext not in _GERBERS and ext != "DRL":
                    continue
                check = _Inspection()
                checks[name] = check
                if ext in by_ext:
                    errors.append(f"Duplicate .{ext} layer: {name}")
                by_ext[ext] = name
                try:
                    source = archive.read(info).decode("ascii")
                    if re.search(r"(?:nan|[+-]?infinity|[+-]?inf)(?![a-z])", source, re.I):
                        raise ValueError("Non-finite numeric value")
                    if ext == "DRL":
                        _inspect_drills(source, check)
                    else:
                        _inspect_gerber(source, ext == "GKO", check)
                except (ValueError, BadZipFile, RuntimeError, ZlibError, EOFError) as exc:
                    check.errors.append(str(exc))
            if "DRC_Report.json" in archive.namelist():
                report = json.loads(archive.read("DRC_Report.json"))
                size = (float(report["board_width_mm"]), float(report["board_height_mm"]))
                if not all(math.isfinite(v) and v > 0 for v in size):
                    raise ValueError("Invalid dimensions in DRC_Report.json")
    except (BadZipFile, OSError, RuntimeError, ValueError, KeyError, TypeError,
            OverflowError, ZlibError, EOFError) as exc:
        errors.append(f"Invalid archive or DRC report: {exc}")

    for ext in sorted(_GERBERS.difference(by_ext)):
        errors.append(f"Missing .{ext} layer")
    if "GKO" in by_ext:
        profile = checks[by_ext["GKO"]]
        if not profile.errors and profile.bounds:
            left, bottom, right, top = profile.bounds
            tol = 0.000002  # one coordinate rounding on either side
            if (left < -tol or bottom < -tol or right <= left or top <= bottom or
                    (size and (right > size[0] + tol or top > size[1] + tol))):
                profile.errors.append("Outline dimensions or origin disagree with board geometry")
            if size:
                left, bottom, right, top = 0, 0, *size
            for name, check in checks.items():
                if check is profile or not check.bounds:
                    continue
                x0, y0, x1, y1 = check.bounds
                if x0 < left - tol or y0 < bottom - tol or x1 > right + tol or y1 > top + tol:
                    check.errors.append("Plotted geometry exceeds the board bounding box")
    files = {}
    for name, check in checks.items():
        files[name] = {"valid": not check.errors, "bbox_mm": check.bounds or None,
                       "operations": check.operations, "errors": check.errors}
        errors.extend(f"{name}: {message}" for message in check.errors)
    return {"valid": not errors, "files": files, "errors": errors}
