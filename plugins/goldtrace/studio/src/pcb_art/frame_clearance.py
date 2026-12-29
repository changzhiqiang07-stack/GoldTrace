"""Same-layer spacing for native copper images and decorative PCB strokes.

All distances use physical, top-view millimetres.  Mask openings and print
knockouts follow the chosen copper geometry; do not move them independently.
"""
from __future__ import annotations

from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from shapely import get_parts, line_merge
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box

from .bezier import _points
from .models import GoldPolyline, ProcessConfig

if TYPE_CHECKING:
    from .vector_image import EasyEDAImageSpec


MM_PER_MIL = .0254
MIN_GAP = 6 * MM_PER_MIL
# Board-to-IMAGE is a separate 1 oz rule. The EDA measures the rectangular
# IMAGE envelope against the routed outline path (including rounded corners).
MIN_BOARD_GAP = .30
# Leave room for the 0.001 mil writer grid, interpolation and EDA import.
APPROX_ERROR = .04 * MM_PER_MIL
RESERVE = .06


def required_gap(config: ProcessConfig) -> float:
    return max(MIN_GAP, config.min_copper_spacing_mm)


def image_board_gap(
    profile: Polygon, artwork: list[EasyEDAImageSpec], bottom: bool,
) -> float | None:
    """Check declared extents, not just ink. The design may have blank corners."""
    minimum = None
    for spec in artwork:
        envelope = CopperArtwork(spec, bottom).bounds
        if not profile.covers(envelope):
            return 0.
        distance = profile.exterior.distance(envelope)
        minimum = distance if minimum is None else min(minimum, distance)
    return minimum


def _line(stroke: GoldPolyline) -> LineString:
    pts = stroke.points_mm
    return LineString(np.vstack((pts, pts[0])) if stroke.closed else pts)


def _flatten(path: list) -> np.ndarray:
    """Approximate a closed L/C ring, bounding each chord's error in mm."""
    # The overwhelmingly common case is one explicit C for every segment.
    if (len(path)-2) % 7 == 0 and all(key == "C" for key in path[2::7]):
        pts = np.asarray([v for v in path if v != "C"], np.float64).reshape(-1, 2)
        curves = np.concatenate((pts[:-1:3, None], pts[1:].reshape(-1, 3, 2)), axis=1)
    else:
        return np.asarray(_points(path, True))
    # For a cubic the maximum second derivative is bounded by 6 times
    # the larger control-point second difference. Linear interpolation
    # on a uniform interval 1/n has error <= max|f''| / (8 n^2).
    bend = np.linalg.norm(np.diff(curves, 2, axis=1), axis=2).max(axis=1)
    count = np.maximum(1, np.ceil(np.sqrt(.75 * MM_PER_MIL * bend / APPROX_ERROR))).astype(int)
    if count.sum() > 3_000_000:
        raise ValueError("图形过于复杂，无法确认图片与金框的间距。")
    group = np.repeat(np.arange(len(curves)), count)
    t = (np.arange(len(group)) - (count.cumsum()-count)[group]) / count[group]
    u = 1 - t
    weights = np.column_stack((u**3, 3*u*u*t, 3*u*t*t, t**3))
    points = np.einsum("ij,ijk->ik", weights, curves[group])
    return np.vstack((points, curves[-1, -1]))


class CopperArtwork:
    """A physical IMAGE. Bottom IMAGEs have a right anchor and reversed X."""
    def __init__(self, spec: EasyEDAImageSpec, bottom: bool):
        self.spec = spec
        self.sign = -1 if bottom else 1
        self.error = APPROX_ERROR if any("C" in ring for ring in spec.paths) else 0.
        self.center = (spec.start_x + self.sign * spec.width / 2, spec.start_y - spec.height / 2)
        self.bounds = box(spec.start_x * MM_PER_MIL, -spec.start_y * MM_PER_MIL,
                          (spec.start_x + self.sign * spec.width) * MM_PER_MIL,
                          (spec.height - spec.start_y) * MM_PER_MIL)

    @cached_property
    def boundary(self) -> MultiLineString:
        factor = np.array([self.sign * MM_PER_MIL, -MM_PER_MIL])
        # The anchor is already physical. Only the local X offsets change
        # direction on the bottom layer.
        center_mm = np.asarray(self.center) * [MM_PER_MIL, -MM_PER_MIL]
        return MultiLineString([_flatten(path) * factor + center_mm for path in self.spec.paths])

    def contains(self, point: Point) -> bool:
        """Nonzero winding also handles a trace fully embedded in filled copper."""
        x, y = point.coords[0]
        winding = 0
        for line in self.boundary.geoms:
            l, t, r, b = line.bounds
            if not (l <= x <= r and t <= y <= b):
                continue
            pts = np.asarray(line.coords)
            a, c = pts[:-1], pts[1:]
            crossed = (a[:, 1] > y) != (c[:, 1] > y)
            a, c = a[crossed], c[crossed]
            right = a[:, 0] + (y-a[:, 1]) * (c[:, 0]-a[:, 0]) / (c[:, 1]-a[:, 1]) > x
            winding += int(np.sign(c[right, 1] - a[right, 1]).sum())
        return winding != 0

    def gap(self, line: LineString, width: float) -> float:
        distance = line.distance(self.boundary)
        if distance < width/2 + self.error or self.contains(Point(line.coords[0])):
            return 0.
        return max(0., distance - width/2 - self.error)

    def clear(self, stroke: GoldPolyline, gap: float) -> list[GoldPolyline]:
        """Make a local break in decoration only if a full image cannot fit."""
        line = _line(stroke)
        radius = stroke.width_mm/2 + gap + RESERVE
        if line.distance(self.bounds) > radius or self.gap(line, stroke.width_mm) >= gap + .01:
            return [stroke]
        # Buffer only the boundary in the vicinity of the frame. A full
        # illustration may contain hundreds of thousands of segments.
        local = self.boundary.intersection(line.buffer(radius + .04, quad_segs=16))
        if local.is_empty:
            return []  # A line wholly inside a solid region has no safe portion.
        cut = line.difference(local.buffer(radius + .005, quad_segs=16))
        if cut.geom_type == "MultiLineString":
            cut = line_merge(cut)
        result = []
        for part in get_parts(cut):
            if not isinstance(part, LineString) or part.length < max(2.0, 8.0 * stroke.width_mm):
                continue
            if self.gap(part, stroke.width_mm) < gap + .001:
                continue
            points = np.asarray(part.coords)
            result.append(replace(stroke, points_mm=points[:-1] if part.is_closed else points,
                                  closed=part.is_closed))
        return result


def clear_decoration(
    paths: list[GoldPolyline], artwork: list[EasyEDAImageSpec], bottom: bool, config: ProcessConfig,
) -> tuple[list[GoldPolyline], bool]:
    """Operate before mask generation. All inputs except IMAGEs are in physical board coordinates."""
    changed = False
    for spec in artwork:
        copper = CopperArtwork(spec, bottom)
        revised = []
        for stroke in paths:
            pieces = copper.clear(stroke, required_gap(config))
            if len(pieces) != 1 or pieces[0] is not stroke:
                changed = True
            revised.extend(pieces)
        paths = revised
    return paths, changed


def minimum_clearance(
    paths: list[GoldPolyline], artwork: list[EasyEDAImageSpec], bottom: bool,
) -> float | None:
    """Conservative lower bound on the edge-to-edge gap in millimetres."""
    if not paths or not artwork:
        return None
    lines = [(_line(p), p.width_mm) for p in paths]
    images = (CopperArtwork(spec, bottom) for spec in artwork)
    return min(image.gap(line, width) for image in images for line, width in lines)
