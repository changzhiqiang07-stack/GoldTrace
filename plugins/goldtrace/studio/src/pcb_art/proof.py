"""Outside-view detail proofs from native EPRO curves and board geometry."""

from __future__ import annotations

import json
import math
from io import BytesIO
from typing import Any
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
from PIL import Image

from .gerber_export import _outline_loops
from .models import BoardGeometry, ManufacturingLayers
from .vector_image import MM_TO_MIL, EasyEDAImageSpec, _cubic_weights


_BACKGROUND = (12, 36, 92)
_FOREGROUND = (232, 198, 96)
_SSAA = 4
_WEIGHTS = np.asarray(_cubic_weights(16), dtype=np.float64).T[:, None, :, None]


def _read_images(data: bytes, side: str) -> tuple[float, list[EasyEDAImageSpec]]:
    """Read Board1's native linework. Prefer openings over any underlying solid copper."""
    with ZipFile(BytesIO(data)) as archive:
        if archive.getinfo("project.json").file_size > 1_000_000:
            raise ValueError("工程索引过大。")
        project = json.loads(archive.read("project.json"))
        board_id = project["boards"]["Board1"]["pcb"]
        board_file = f"PCB/{board_id}.epcb"
        if archive.getinfo(board_file).file_size > 128 * 1024 * 1024:
            raise ValueError("工程图层过大。")
        with archive.open(board_file) as source:
            rows = [json.loads(line) for line in source if line.strip()]

    board_width = next((float(r[7]) for r in rows if r[0] == "OBJ" and r[3] in (3, 4)), None)
    if board_width is None:
        outlines = [r[6] for r in rows if r[0] == "POLY" and r[4] == 11]
        board_width = max(max([v for v in path if not isinstance(v, str)][::2]) for path in outlines)
    for layer in ((5, 3, 1) if side == "top" else (6, 4, 2)):
        records = [r for r in rows if r[0] == "IMAGE" and r[3] == layer]
        if records:
            if any(r[8] or r[9] for r in records):
                raise ValueError("此校样仅支持工作室导出的未旋转 IMAGE。")
            return board_width / MM_TO_MIL, [EasyEDAImageSpec(*r[4:8], r[10]) for r in records]
    raise ValueError("该面没有可供放大校样的原生 IMAGE 曲线。")


def sample_ring(path: list[Any], cx: float, cy: float) -> np.ndarray:
    """Evaluate each original cubic at the reference proof's 16 subdivisions."""
    if (len(path) - 2) % 7 == 0 and all(cmd == "C" for cmd in path[2::7]):
        # VTracer normally emits only C segments. Evaluate a whole contour in
        # NumPy to avoid constructing a Python tuple for every subpixel sample.
        raw = np.asarray([v for v in path if v != "C"], dtype=np.float64).reshape(-1, 2)
        raw += (cx, cy)
        a, b, c, d = _WEIGHTS
        controls = raw[1:].reshape(-1, 3, 2)
        samples = (a * raw[:-1:3, None] + b * controls[:, 0, None]
                   + c * controls[:, 1, None] + d * controls[:, 2, None])
        return np.vstack((raw[0], samples.reshape(-1, 2)))
    points = [(path[0] + cx, path[1] + cy)]
    weights = _cubic_weights(16)
    index = 2
    command = ""
    while index < len(path):
        if isinstance(path[index], str):
            command = path[index]
            index += 1
        if command == "L":
            points.append((path[index] + cx, path[index + 1] + cy))
            index += 2
        elif command == "C":
            x0, y0 = points[-1]
            x1, y1 = path[index] + cx, path[index + 1] + cy
            x2, y2 = path[index + 2] + cx, path[index + 3] + cy
            x3, y3 = path[index + 4] + cx, path[index + 5] + cy
            for a, b, c, d in weights:
                points.append((a*x0 + b*x1 + c*x2 + d*x3, a*y0 + b*y1 + c*y2 + d*y3))
            index += 6
        else:
            raise ValueError("IMAGE 中存在不支持的路径指令。")
    return np.asarray(points, dtype=np.float64)


def _combined_coverage(
    specs: list[EasyEDAImageSpec], extent: tuple[float, float], size: tuple[int, int],
    bottom: bool, viewport: tuple[float, float, float],
) -> np.ndarray:
    """Use the print knockout's subpixel area integrator at the requested zoom."""
    from .print_ink import image_coverage

    coverage = np.zeros(size[::-1], np.float32)
    for spec in specs:
        layer = image_coverage(spec, extent, size, bottom, viewport=viewport)
        np.maximum(coverage, layer, out=coverage)
        del layer
    return coverage


def paint_coverage(
    result: np.ndarray, color: tuple[int, int, int], coverage: np.ndarray,
) -> None:
    pigment = np.asarray(color, np.float32)
    for start in range(0, len(result), 128):
        band = slice(start, start + 128)
        weight = coverage[band, :, None]
        rgb = result[band, :, :3]
        rgb[:] = np.rint(rgb * (1 - weight) + pigment * weight)


def render_proof(
    data: bytes, side: str, rect_mm: tuple[float, float, float, float], width: int = 1320,
) -> bytes:
    """Render native curves from a finished .epro as an RGB PNG, without any file I/O.

    rect_mm is (left, top, right, bottom) in physical mm as seen from outside
    the selected face. This is a linework proof, not a full material simulation.
    """
    try:
        board_width_mm, specs = _read_images(data, side)
        return render_specs(specs, board_width_mm, side, rect_mm, width)
    except (BadZipFile, KeyError, IndexError, TypeError, OSError, json.JSONDecodeError) as exc:
        raise ValueError("无法读取工作室 EPRO 工程中的原生 IMAGE。") from exc


def _projection(
    board_width_mm: float, side: str, rect_mm: tuple[float, float, float, float], width: int,
) -> tuple[int, float, float, float, float]:
    """Use one EPRO projection for the linework, color and material proofs."""
    if side not in ("top", "bottom"):
        raise ValueError("side 必须是 top 或 bottom。")
    if not math.isfinite(board_width_mm) or board_width_mm <= 0:
        raise ValueError("板宽必须为正数。")
    left, top, right, bottom = rect_mm
    if not all(map(math.isfinite, rect_mm)) or right <= left or bottom <= top:
        raise ValueError("校样区域必须为有效的毫米矩形。")
    if type(width) is not int or not 1 <= width <= 4096:
        raise ValueError("校样宽度必须在 1 到 4096 像素之间。")
    height = max(1, round(width * (bottom - top) / (right - left)))
    if width * height > 10_000_000 or height > 8192:
        raise ValueError("校样区域过大，请缩小输出尺寸。")
    left_mil = left * MM_TO_MIL
    top_mil = -top * MM_TO_MIL
    scale = width / (right * MM_TO_MIL - left_mil)
    # Bottom IMAGE coordinates are anchored against the exported board width.
    # Use the same 0.001 mil precision as the EPRO outline and color OBJ.
    board_width = round(board_width_mm * MM_TO_MIL, 3)
    return height, board_width, left_mil, top_mil, scale


def _png(result: np.ndarray) -> bytes:
    png = BytesIO()
    Image.fromarray(result).save(png, format="PNG", compress_level=2)
    return png.getvalue()


def render_specs(
    specs: list[EasyEDAImageSpec], board_width_mm: float, side: str,
    rect_mm: tuple[float, float, float, float], width: int = 1320,
    *, underlay: np.ndarray | None = None, silk_color: tuple[int, int, int] | None = None,
    metal: tuple[int, int, int] | None = None,
) -> bytes:
    """Render the same proof from a live session without serializing or re-reading a ZIP."""
    height, board_width, left_mil, top_mil, scale = _projection(board_width_mm, side, rect_mm, width)
    # Integrate the Bézier edges over the actual pixel area. This keeps a
    # subpixel strand equally wide on a diagonal and on a horizontal run.
    if underlay is not None:
        if underlay.shape != (height, width, 4):
            raise ValueError("彩印与金线的校样视野不一致。")
        result = underlay.copy()
        ink = metal or _FOREGROUND
    else:
        ink = silk_color or metal or _FOREGROUND
        dark = np.dot(ink, (.299, .587, .114)) < 128
        result = np.empty((height, width, 3), dtype=np.uint8)
        result[:] = (245, 247, 250) if dark else _BACKGROUND
    viewport = (left_mil, top_mil, scale)
    extent = (board_width, height / scale)
    coverage = _combined_coverage(specs, extent, (width, height), side == "bottom", viewport)
    paint_coverage(result, ink, coverage)
    return _png(result)


def board_coverage(
    board: BoardGeometry, bottom: bool, rect_mm: tuple[float, float, float, float],
    width: int, height: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Rasterize the routed outline, slots and drills at the current proof scale."""
    x0, y0, x1, y1 = rect_mm
    if x1 <= 0 or y1 <= 0 or x0 >= board.width_mm or y0 >= board.height_mm:
        return np.zeros((height, width), np.uint8), None
    pixels_per_mm = width * _SSAA / (x1 - x0)
    if max(board.width_mm, board.height_mm) * pixels_per_mm > 10_000_000:
        raise ValueError("校样放大倍数过高，请扩大取景区域。")

    # Board geometry is in physical top coordinates. Reflect it once for the
    # back. The native IMAGE paths use their own outside-view anchors.
    origin = np.array([board.width_mm - x1 if bottom else x0, y0])
    surface = np.zeros((height * _SSAA, width * _SSAA), np.uint8)
    for index, loop in enumerate(_outline_loops(board)):
        contour = np.rint((loop - origin) * pixels_per_mm).astype(np.int32)
        cv2.fillPoly(surface, [contour], 1 if index == 0 else 0)
    for hole in board.holes:
        center = tuple(np.rint(((hole.x_mm, hole.y_mm) - origin) * pixels_per_mm).astype(int))
        if hole.plated_gold_ring:
            cv2.circle(surface, center, round(hole.ring_outer_diameter_mm * pixels_per_mm / 2), 4, -1)
        cv2.circle(surface, center, round(hole.diameter_mm * pixels_per_mm / 2), 0, -1)
    if bottom:
        cv2.flip(surface, 1, dst=surface)
    size = (width, height)
    alpha = cv2.resize(cv2.compare(surface, 0, cv2.CMP_NE), size, interpolation=cv2.INTER_AREA)
    lands = None
    if any(hole.plated_gold_ring for hole in board.holes):
        ring = cv2.resize(cv2.compare(surface, 4, cv2.CMP_EQ), size, interpolation=cv2.INTER_AREA)
        lands = ring.astype(np.float32) / np.maximum(alpha, 1)
    return alpha, lands


def render_materials(
    layers: ManufacturingLayers, side: str, rect_mm: tuple[float, float, float, float], width: int,
    *, mask: tuple[int, int, int], copper: tuple[int, int, int],
    silk: tuple[int, int, int], metal: tuple[int, int, int],
) -> bytes:
    """Integrate the actual IMAGE edge coverage inside the requested material tile."""
    board = layers.board
    height, board_width, left, top, scale = _projection(board.width_mm, side, rect_mm, width)
    bottom = side == "bottom"

    def images(layer_id: int) -> list[EasyEDAImageSpec]:
        specs = layers.native_images.get(layer_id, [])
        return specs if isinstance(specs, list) else [specs]

    openings = images(6 if bottom else 5)
    # Paired copper and mask IMAGEs share one instance in the export pipeline.
    # Keep only additional covered copper in the base layer.
    covered = [
        spec for spec in images(2 if bottom else 1)
        if not any(spec is opening for opening in openings)
    ]
    # Only the routed board and plated drill lands use the supersampled grid.
    # All printed and metallic artwork is integrated directly at the output size.
    size = (width, height)
    result = np.empty((height, width, 4), np.uint8)
    result[..., :3] = mask
    result[..., 3], lands = board_coverage(board, bottom, rect_mm, width, height)

    extent = (board_width, round(board.height_mm * MM_TO_MIL, 3))
    viewport = (left, top, scale)
    overlays = getattr(layers, "shading_overlays", None) or {}
    prefix = "bottom" if bottom else "top"
    x0, y0, x1, y1 = rect_mm
    for color, specs, ov_key in (
        (copper, covered, f"{prefix}_copper"),
        (silk, images(4 if bottom else 3), f"{prefix}_silk"),
        (metal, openings, f"{prefix}_gold"),
    ):
        if specs:
            coverage = _combined_coverage(specs, extent, size, bottom, viewport)
            paint_coverage(result, color, coverage)
            del coverage
        overlay = overlays.get(ov_key)
        if overlay is not None and overlay.size:
            oh, ow = overlay.shape[:2]
            xs_mm = x0 + (np.arange(width, dtype=np.float32) + 0.5) * ((x1 - x0) / max(1, width))
            ys_mm = y0 + (np.arange(height, dtype=np.float32) + 0.5) * ((y1 - y0) / max(1, height))
            map_x = np.broadcast_to(xs_mm * (ow / max(1e-6, board.width_mm)) - 0.5, (height, width))
            map_y = np.broadcast_to((ys_mm * (oh / max(1e-6, board.height_mm)) - 0.5)[:, None], (height, width))
            sampled = cv2.remap(
                overlay.astype(np.float32, copy=False),
                np.ascontiguousarray(map_x, dtype=np.float32),
                np.ascontiguousarray(map_y, dtype=np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            paint_coverage(result, color, np.clip(sampled, 0.0, 1.0))
    if lands is not None:
        # Alpha already includes the drilled holes. Blend only the exposed portion.
        paint_coverage(result, metal, lands)
    result[result[..., 3] == 0, :3] = 0
    return _png(result)
