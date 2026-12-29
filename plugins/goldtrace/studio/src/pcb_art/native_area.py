"""Analytic area of GoldTrace's EasyEDA IMAGE contours, independent of display DPI.

VTracer supplies closed, disjoint solids and nested holes. The serializer makes
outside rings counterclockwise and holes clockwise in the local Y-up mil frame.
The winding sum is exact for that topology. It is not a geometric union of
overlapping artwork, or a copper/mask intersection for unrelated geometries.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .vector_image import EasyEDAImageSpec


_MM_PER_MIL = 0.0254


def signed_path_area_mil2(path: Sequence[float | str]) -> float:
    """Integrate ½∮(x dy − y dx) for one closed IMAGE ring, in square mils.

    Each L contributes the shoelace cross product divided by two. Integrating
    the cubic Bernstein basis gives weights (6, 3, 1, 3, 3, 6) / 20 on pairs
    (01, 02, 03, 12, 13, 23) of its four points. Translate to the first point
    to keep small holes accurate when their source coordinates are large.
    """
    if len(path) < 5 or path[2] not in ("L", "C"):
        raise ValueError("Expected a native IMAGE ring starting with x, y and L or C.")

    def point(index: int) -> tuple[float, float]:
        if index + 1 >= len(path):
            raise ValueError("Incomplete IMAGE coordinates.")
        x, y = path[index], path[index + 1]
        if isinstance(x, str) or isinstance(y, str) or not isfinite(x) or not isfinite(y):
            raise ValueError("Invalid IMAGE coordinates.")
        return float(x) - origin_x, float(y) - origin_y

    origin_x = origin_y = 0.0
    origin_x, origin_y = point(0)
    x0 = y0 = 0.0
    command = ""
    index = 2
    terms = []
    while index < len(path):
        if isinstance(path[index], str):
            command = path[index]
            index += 1
        if command == "L":
            x3, y3 = point(index)
            terms.append(10 * (x0 * y3 - y0 * x3))
            index += 2
        elif command == "C":
            x1, y1 = point(index)
            x2, y2 = point(index + 2)
            x3, y3 = point(index + 4)
            terms.append(
                6 * (x0 * y1 - y0 * x1) + 3 * (x0 * y2 - y0 * x2)
                + (x0 * y3 - y0 * x3) + 3 * (x1 * y2 - y1 * x2)
                + 3 * (x1 * y3 - y1 * x3) + 6 * (x2 * y3 - y2 * x3)
            )
            index += 6
        else:
            raise ValueError("Unsupported IMAGE path command.")
        x0, y0 = x3, y3
    if x0 != 0 or y0 != 0:
        raise ValueError("An IMAGE contour must close at its starting point.")
    return fsum(terms) / 20


def image_area_mm2(spec: EasyEDAImageSpec | None) -> float:
    """Area in mm² of one native IMAGE, including islands and excluding holes.

    The original coordinates already have the exported dimensions in mils.
    Translation, rotation and the bottom-side mirror preserve unsigned area.
    Take the absolute value only after adding the signed contours.
    """
    if spec is None:
        return 0.0
    signed_mil2 = fsum(signed_path_area_mil2(path) for path in spec.paths)
    return abs(signed_mil2) * _MM_PER_MIL**2
