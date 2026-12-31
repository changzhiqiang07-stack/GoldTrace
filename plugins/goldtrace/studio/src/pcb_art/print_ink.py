"""Subpixel color-print knockouts in the native IMAGE coordinate system."""

from __future__ import annotations

import math
from dataclasses import replace
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .color_craft import _raster, raster_polylines_viewport
from .drc import _geometry_masks
from .models import ManufacturingLayers, ProcessConfig
from .proof import board_coverage, paint_coverage, sample_ring
from .vector_image import MM_TO_MIL, EasyEDAImageSpec


def _crossings(start: np.ndarray, end: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Return segment index + fractional distance at every interior grid crossing."""
    low = np.minimum(start, end)
    high = np.maximum(start, end)
    first = np.floor(low).astype(np.int64) + 1
    last = np.ceil(high).astype(np.int64)
    if limit is not None:
        # Keep the two window boundaries, but never enumerate the potentially
        # millions of pixel crossings outside a magnified detail view.
        first = np.maximum(first, 0)
        last = np.minimum(last, limit + 1)
    counts = np.maximum(0, last - first)
    indices = np.repeat(np.arange(start.size), counts)
    offsets = np.arange(indices.size) - (np.cumsum(counts) - counts)[indices]
    grid = first[indices] + offsets
    return indices + (grid - start[indices]) / (end[indices] - start[indices])


def _integrate_edges(
    delta: np.ndarray, start: np.ndarray, end: np.ndarray, *, window: bool = False,
) -> None:
    """Integrate oriented edge segments, splitting at pixel boundaries.

    A segment inside one cell contributes a trapezoid in that cell and
    its full signed height in all columns to the right. A row prefix sum
    recovers the covered area, with oppositely wound holes subtracted.
    """
    width, height = delta.shape[1] - 1, delta.shape[0]
    if window:
        # Edges to the left of the tile still contribute winding to column 0.
        active = ((np.minimum(start[:, 0], end[:, 0]) < width)
                  & (np.maximum(start[:, 1], end[:, 1]) > 0)
                  & (np.minimum(start[:, 1], end[:, 1]) < height)
                  & (start[:, 1] != end[:, 1]))
        if not active.any():
            return
        start, end = start[active], end[active]
        # Bound peak scratch memory even when many segments cross the entire tile.
        span = np.abs(np.clip(start, 0, (width, height)) - np.clip(end, 0, (width, height)))
        if span.sum() > 250_000:
            mid = len(start) // 2
            _integrate_edges(delta, start[:mid], end[:mid], window=True)
            _integrate_edges(delta, start[mid:], end[mid:], window=True)
            return
    cuts = np.sort(np.concatenate((
        np.arange(len(start) + 1),
        _crossings(start[:, 0], end[:, 0], width if window else None),
        _crossings(start[:, 1], end[:, 1], height if window else None),
    )))
    distance = np.diff(cuts)
    keep = (cuts[:-1] < len(start)) & (distance > 0)
    cuts_l = cuts[:-1][keep]
    distance = distance[keep]
    segment = cuts_l.astype(np.int64)
    center = cuts_l - segment + distance * .5
    change = (end - start)[segment]
    midpoint = start[segment] + center[:, None] * change
    height = change[:, 1] * distance
    x, y = midpoint.T
    valid = (y >= 0) & (y < delta.shape[0]) & (x < delta.shape[1] - 1)
    x = np.maximum(0, x[valid])
    col = np.floor(x).astype(np.int64)
    row = np.floor(y[valid]).astype(np.int64)
    remainder = height[valid] * (x - col)
    np.add.at(delta, (row, col), height[valid] - remainder)
    np.add.at(delta, (row, col + 1), remainder)


def image_coverage(
    spec: EasyEDAImageSpec, extent_mil: tuple[float, float], size: tuple[int, int], bottom: bool,
    *, viewport: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Integrate native paths. A viewport gives left, top (Y-up mil) and pixels per mil."""
    width, height = size
    board_w, board_h = extent_mil
    left = board_w - spec.start_x if bottom else spec.start_x
    cx, cy = left + spec.width / 2, spec.start_y - spec.height / 2
    scale = np.array([width / board_w, -height / board_h])
    legacy = False
    if viewport is not None:
        x0, y0, pixels_per_mil = viewport
        # Older bottom-side examples stored mirrored geometry with a left anchor.
        legacy = bottom and spec.start_x - spec.width < -.5 and spec.start_x + spec.width <= board_w + .5
        if legacy:
            cx = board_w - spec.start_x - spec.width / 2
        cx -= x0
        cy -= y0
        scale = np.array([pixels_per_mil, -pixels_per_mil])
    delta = np.zeros((height, width + 1), dtype=np.float64)
    starts, ends = [], []
    pending = 0
    for path in spec.paths:
        points = sample_ring(path, cx, cy)
        if len(points) < 3:
            continue
        if legacy:
            points[:, 0] = 2 * cx - points[:, 0]
            points = points[::-1]
        points = points * scale
        if viewport is not None and (
            points[:, 0].max() <= 0 or points[:, 0].min() >= width
            or points[:, 1].max() <= 0 or points[:, 1].min() >= height
        ):
            continue
        starts.append(points[:-1])
        ends.append(points[1:])
        pending += len(points) - 1
        if pending >= 32768:
            _integrate_edges(delta, np.concatenate(starts), np.concatenate(ends), window=viewport is not None)
            starts.clear()
            ends.clear()
            pending = 0
    if pending:
        _integrate_edges(delta, np.concatenate(starts), np.concatenate(ends), window=viewport is not None)
    np.cumsum(delta, axis=1, out=delta)
    return np.clip(delta[:, :-1], 0, 1).astype(np.float32)


def fitted_coverage(layers: ManufacturingLayers, bottom: bool, size: tuple[int, int]) -> np.ndarray:
    """Use the actual opening rather than the copper, which may include masked relief."""
    specs = layers.native_images[6 if bottom else 5]
    board = layers.board
    extent = round(board.width_mm * MM_TO_MIL, 3), round(board.height_mm * MM_TO_MIL, 3)
    coverage = np.zeros(size[::-1], dtype=np.float32)
    for spec in specs if isinstance(specs, list) else [specs]:
        np.maximum(coverage, image_coverage(spec, extent, size, bottom), out=coverage)
    # Frame POLYs and plated PAD rings are separate from the artwork IMAGE.
    paths = layers.bottom_gold_polylines if bottom else layers.gold_polylines
    target = replace(board, width_px=size[0], height_px=size[1], px_per_mm=size[0] / board.width_mm)
    if paths:
        coverage[_raster(paths, target) != 0] = 1
    if any(hole.plated_gold_ring for hole in board.holes):
        rings = _geometry_masks(target, 0)[2]
        coverage[(rings[:, ::-1] if bottom else rings) != 0] = 1
    return coverage


_QUANT_LUTS = {
    step: [min(255, round(x / step) * step) for x in range(256)] * 3 + list(range(256))
    for step in (2, 4, 6)
}


def _quantize_rgb(image: Image.Image, step: int) -> Image.Image:
    if step == 1:
        return image
    return image.point(_QUANT_LUTS[step])


def _encode_png(image: Image.Image, dpi: int, compress_level: int = 6) -> bytes:
    stream = BytesIO()
    image.save(stream, "PNG", dpi=(dpi, dpi), compress_level=compress_level)
    return stream.getvalue()


def color_png(layers: ManufacturingLayers, config: ProcessConfig, bottom: bool) -> bytes:
    """Build the same straight-alpha PNG for EPRO, 2D and 3D, once per pipeline result."""
    layer_id = 4 if bottom else 3
    if layer_id in layers.color_pngs:
        return layers.color_pngs[layer_id]
    rgba = layers.bottom_color_silk_rgba if bottom else layers.top_color_silk_rgba
    source = Image.fromarray(rgba)
    rgb = source.convert("RGB")
    substrate = layers.board_mask[:, ::-1] if bottom else layers.board_mask
    board = layers.board
    dpi, limit = 400, 2_000_000
    while True:
        size = (max(1, round(board.width_mm * dpi / 25.4)), max(1, round(board.height_mm * dpi / 25.4)))
        image = rgb.resize(size, Image.Resampling.LANCZOS)
        if config.color_ink_mode == "fitted" and layers.native_images.get(6 if bottom else 5):
            coverage = fitted_coverage(layers, bottom, size)
            inside = cv2.resize(substrate, size, interpolation=cv2.INTER_NEAREST_EXACT)
            alpha = Image.fromarray(np.rint(inside * (1 - coverage)).astype(np.uint8))
        else:
            alpha = source.getchannel("A").resize(size, Image.Resampling.NEAREST)
        # PNG stores straight RGB. Masked paste would multiply RGB by alpha twice.
        image.putalpha(alpha)

        def _try(step: int, level: int = 6) -> bytes:
            return _encode_png(_quantize_rgb(image, step), dpi, compress_level=level)

        data_1 = _try(1)
        if len(data_1) <= limit:
            layers.color_pngs[layer_id] = data_1
            return data_1
        ratio = len(data_1) / limit
        smallest = data_1

        # If lossless is barely over the cap, retry once with max zlib compression.
        if ratio <= 1.06:
            data_1_hi = _try(1, level=9)
            if len(data_1_hi) <= limit:
                layers.color_pngs[layer_id] = data_1_hi
                return data_1_hi
            if len(data_1_hi) < len(smallest):
                smallest = data_1_hi

        # Adaptive step search avoids linear (1 -> 2 -> 4 -> 6) wasted re-encodes
        # while still picking the finest quantization step that fits under `limit`.
        if ratio > 1.80:
            data_6 = _try(6)
            if len(data_6) < len(smallest):
                smallest = data_6
            if len(data_6) <= limit:
                chosen = data_6
                data_4 = _try(4)
                if len(data_4) <= limit:
                    chosen = data_4
                    data_2 = _try(2)
                    if len(data_2) <= limit:
                        chosen = data_2
                layers.color_pngs[layer_id] = chosen
                return chosen
        elif ratio <= 1.25:
            data_2 = _try(2)
            if len(data_2) <= limit:
                layers.color_pngs[layer_id] = data_2
                return data_2
            if len(data_2) < len(smallest):
                smallest = data_2
            data_4 = _try(4)
            if len(data_4) <= limit:
                layers.color_pngs[layer_id] = data_4
                return data_4
            if len(data_4) < len(smallest):
                smallest = data_4
            data_6 = _try(6)
            if len(data_6) <= limit:
                layers.color_pngs[layer_id] = data_6
                return data_6
            if len(data_6) < len(smallest):
                smallest = data_6
        else:
            data_4 = _try(4)
            if len(data_4) < len(smallest):
                smallest = data_4
            if len(data_4) <= limit:
                chosen = data_4
                data_2 = _try(2)
                if len(data_2) <= limit:
                    chosen = data_2
                layers.color_pngs[layer_id] = chosen
                return chosen
            data_6 = _try(6)
            if len(data_6) <= limit:
                layers.color_pngs[layer_id] = data_6
                return data_6
            if len(data_6) < len(smallest):
                smallest = data_6

        if dpi <= 1:
            layers.color_pngs[layer_id] = smallest
            return smallest
        # Only reduce DPI if mild RGB quantization did not fit. Reintegrate the curves.
        dpi = max(1, min(dpi - 1, int(dpi * .96 * math.sqrt(limit / len(smallest)))))


def ink_on_white(layers: ManufacturingLayers, config: ProcessConfig, bottom: bool) -> Image.Image:
    """Composite the exported ink onto the white solder mask before any interpolation."""
    with Image.open(BytesIO(color_png(layers, config, bottom))) as ink:
        base = Image.new("RGB", ink.size, "white")
        base.paste(ink, mask=ink.getchannel("A"))
    return base


def preview_underlay(layers: ManufacturingLayers, config: ProcessConfig, bottom: bool) -> Image.Image:
    """Sample the embedded ink before applying the metal coverage once."""
    if config.color_ink_mode == "fitted" and layers.native_images.get(6 if bottom else 5):
        # Straight RGB continues underneath the opening. The same contours
        # supply metal coverage in 2D, WebGL and the high-resolution proof.
        # Blending their PNG transparency with white first adds a second edge.
        with Image.open(BytesIO(color_png(layers, config, bottom))) as ink:
            return ink.convert("RGB")
    # Clearance and raster artwork can reveal real white mask around a trace.
    return ink_on_white(layers, config, bottom)


def proof_underlay(layers: ManufacturingLayers, config: ProcessConfig, bottom: bool,
                   rect: tuple[float, float, float, float], width: int,
                   *, metal: tuple[int, int, int] | None = None) -> np.ndarray:
    """Sample the embedded color image in the same outside view as the proof curves."""
    board = layers.board
    # Coordinates computed from image indices may be NumPy float64 scalars.
    # OpenCV requires the remap grids below to remain float32.
    left, top, right, lower = map(float, rect)
    pitch = (right - left) / width
    height = max(1, round(width * (lower - top) / (right - left)))
    board_w = round(board.width_mm * MM_TO_MIL, 3) / MM_TO_MIL
    board_h = round(board.height_mm * MM_TO_MIL, 3) / MM_TO_MIL
    x = left + (np.arange(width, dtype=np.float32) + .5) * pitch
    y = top + (np.arange(height, dtype=np.float32) + .5) * pitch

    def sample(image: np.ndarray, interpolation: int) -> np.ndarray:
        maps = np.meshgrid(x * (image.shape[1] / board_w) - .5, y * (image.shape[0] / board_h) - .5)
        return cv2.remap(image, *maps, interpolation)

    color = sample(np.asarray(preview_underlay(layers, config, bottom)), cv2.INTER_LINEAR)
    alpha, lands = board_coverage(board, bottom, rect, width, height)
    paths = layers.bottom_gold_polylines if bottom else layers.gold_polylines
    if paths:
        frame_cov = raster_polylines_viewport(paths, board, rect, width, height, bottom=bottom)
        paint_coverage(color, metal or (232, 198, 96), frame_cov)
    if lands is not None:
        paint_coverage(color, metal or (232, 198, 96), lands)
    return np.dstack((color, alpha))
