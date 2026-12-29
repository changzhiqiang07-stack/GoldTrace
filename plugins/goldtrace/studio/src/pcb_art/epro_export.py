"""EasyEDA Pro 2.2 projects in top-left, Y-up mil coordinates."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import uuid
from collections.abc import Iterator
from io import BytesIO
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .bezier import _points
from .gerber_export import (
    _check_inputs, _outline_loops, _prepared_layers, _fills,
)
from .print_ink import color_png
from .models import BoardGeometry, CraftMode, GoldPolyline, ManufacturingLayers, ProcessConfig, SilkColor
from .frame_clearance import (
    CopperArtwork, MIN_BOARD_GAP, MIN_GAP, MM_PER_MIL, image_board_gap, minimum_clearance,
)
from .vector_image import EasyEDAImageSpec, board_safe_region

MM_TO_MIL = 1000.0 / 25.4
_SILK_HEX = {
    SilkColor.WHITE: "#FFFFFF",
    SilkColor.BLACK: "#1A1A1A",
    SilkColor.RED: "#D93025",
    SilkColor.BLUE: "#1D63DC",
    SilkColor.YELLOW: "#F4C430",
}
_VERSION = "2.2.48.10"
_PNG_PREFIX = "data:image/png;base64,"
_LAYER_IDS = {"GTL": 1, "GBL": 2, "GTO": 3, "GBO": 4, "GTS": 5, "GBS": 6}
_LAYERS = (
    [1, 'TOP', 'Top Layer', 3, '#ff0000', 1, '#7f0000', 0.5],
    [2, 'BOTTOM', 'Bottom Layer', 3, '#0000ff', 1, '#00007f', 0.5],
    [3, 'TOP_SILK', 'Top Silkscreen Layer', 3, '#ffcc00', 1, '#7f6600', 0.5],
    [4, 'BOT_SILK', 'Bottom Silkscreen Layer', 3, '#66cc33', 1, '#336619', 0.5],
    [5, 'TOP_SOLDER_MASK', 'Top Solder Mask Layer', 3, '#800080', 0.7, '#400040', 0.5],
    [6, 'BOT_SOLDER_MASK', 'Bottom Solder Mask Layer', 3, '#aa00ff', 0.7, '#55007f', 0.5],
    [7, 'TOP_PASTE_MASK', 'Top Paste Mask Layer', 3, '#808080', 1, '#404040', 0.5],
    [8, 'BOT_PASTE_MASK', 'Bottom Paste Mask Layer', 3, '#800000', 1, '#400000', 0.5],
    [9, 'TOP_ASSEMBLY', 'Top Assembly Layer', 3, '#33cc99', 1, '#19664c', 0.5],
    [10, 'BOT_ASSEMBLY', 'Bottom Assembly Layer', 3, '#5555ff', 1, '#2a2a7f', 0.5],
    [11, 'OUTLINE', 'Board Outline Layer', 3, '#ff00ff', 1, '#7f007f', 0.5],
    [12, 'MULTI', 'Multi-Layer', 3, '#c0c0c0', 1, '#606060', 0.5],
    [13, 'DOCUMENT', 'Document Layer', 3, '#ffffff', 1, '#7f7f7f', 0.5],
    [14, 'MECHANICAL', 'Mechanical Layer', 3, '#f022f0', 1, '#781178', 0.5],
    [15, 'SIGNAL', 'Inner1', 0, '#999966', 1, '#4c4c33', 0.5],
    [16, 'SIGNAL', 'Inner2', 0, '#008000', 1, '#004000', 0.5],
    [17, 'SIGNAL', 'Inner3', 0, '#00ff00', 1, '#007f00', 0.5],
    [18, 'SIGNAL', 'Inner4', 0, '#bc8e00', 1, '#5e4700', 0.5],
    [19, 'SIGNAL', 'Inner5', 0, '#70dbfa', 1, '#386d7d', 0.5],
    [20, 'SIGNAL', 'Inner6', 0, '#00cc66', 1, '#006633', 0.5],
    [21, 'SIGNAL', 'Inner7', 0, '#9966ff', 1, '#4c337f', 0.5],
    [22, 'SIGNAL', 'Inner8', 0, '#800080', 1, '#400040', 0.5],
    [23, 'SIGNAL', 'Inner9', 0, '#008080', 1, '#004040', 0.5],
    [24, 'SIGNAL', 'Inner10', 0, '#15935f', 1, '#a.492f', 0.5],
    [25, 'SIGNAL', 'Inner11', 0, '#000080', 1, '#000040', 0.5],
    [26, 'SIGNAL', 'Inner12', 0, '#00b400', 1, '#005a00', 0.5],
    [27, 'SIGNAL', 'Inner13', 0, '#2e4756', 1, '#17232b', 0.5],
    [28, 'SIGNAL', 'Inner14', 0, '#99842f', 1, '#4c4217', 0.5],
    [29, 'SIGNAL', 'Inner15', 0, '#ffffaa', 1, '#7f7f55', 0.5],
    [30, 'SIGNAL', 'Inner16', 0, '#99842f', 1, '#4c4217', 0.5],
    [31, 'SIGNAL', 'Inner17', 0, '#2e4756', 1, '#17232b', 0.5],
    [32, 'SIGNAL', 'Inner18', 0, '#3535ff', 1, '#1a1a7f', 0.5],
    [33, 'SIGNAL', 'Inner19', 0, '#8000bc', 1, '#40005e', 0.5],
    [34, 'SIGNAL', 'Inner20', 0, '#43ae5f', 1, '#21572f', 0.5],
    [35, 'SIGNAL', 'Inner21', 0, '#c3ecce', 1, '#617667', 0.5],
    [36, 'SIGNAL', 'Inner22', 0, '#728978', 1, '#39443c', 0.5],
    [37, 'SIGNAL', 'Inner23', 0, '#39503f', 1, '#1c281f', 0.5],
    [38, 'SIGNAL', 'Inner24', 0, '#0c715d', 1, '#06382e', 0.5],
    [39, 'SIGNAL', 'Inner25', 0, '#5a8a80', 1, '#2d4540', 0.5],
    [40, 'SIGNAL', 'Inner26', 0, '#2b937e', 1, '#15493f', 0.5],
    [41, 'SIGNAL', 'Inner27', 0, '#23999d', 1, '#114c4e', 0.5],
    [42, 'SIGNAL', 'Inner28', 0, '#45b4e3', 1, '#225a71', 0.5],
    [43, 'SIGNAL', 'Inner29', 0, '#215da1', 1, '#102e50', 0.5],
    [44, 'SIGNAL', 'Inner30', 0, '#4564d7', 1, '#22326b', 0.5],
    [45, 'SIGNAL', 'Inner31', 0, '#6969e9', 1, '#343474', 0.5],
    [46, 'SIGNAL', 'Inner32', 0, '#9069e9', 1, '#483474', 0.5],
    [47, 'HOLE', 'Hole Layer', 3, '#222222', 1, '#111111', 0.5],
    [48, 'COMPONENT_SHAPE', 'Component Shape Layer', 1, '#00cccc', 1, '#006666', 0.5],
    [49, 'COMPONENT_MARKING', 'Component Marking Layer', 1, '#66ffcc', 1, '#337f66', 0.5],
    [50, 'PIN_SOLDERING', 'Pin Soldering Layer', 1, '#cc9999', 1, '#664c4c', 0.5],
    [51, 'PIN_FLOATING', 'Pin Floating Layer', 1, '#ff99ff', 1, '#7f4c7f', 0.5],
    [52, 'COMPONENT_MODEL', 'Component Model Layer', 0, '#ffffff', 1, '#7f7f7f', 0.5],
    [53, '3D_SHELL_OUTLINE', '3D Shell Outline Layer', 3, '#66ff99', 1, '#337f4c', 0.5],
    [54, '3D_SHELL_TOP', '3D Shell Top Layer', 3, '#ffccff', 1, '#7f667f', 0.5],
    [55, '3D_SHELL_BOTTOM', '3D Shell Bottom Layer', 3, '#0066cc', 1, '#003366', 0.5],
    [56, 'DRILL_DRAWING', 'Drill Drawing Layer', 3, '#008080', 1, '#004040', 0.5],
    [57, 'OTHER', 'Ratline Layer', 7, '#6464ff', 1, '#32327f', 0.5],
    [58, 'TOP_STIFFENER', 'Top Stiffener Layer', 0, '#eee666', 1, '#777333', 0.5],
    [59, 'BOTTOM_STIFFENER', 'Bottom Stiffener Layer', 0, '#ccff00', 1, '#667f00', 0.5],
    [71, 'CUSTOM', 'Custom1', 0, '#9069e9', 1, '#483474', 0.5],
    [72, 'CUSTOM', 'Custom2', 0, '#6969e9', 1, '#343474', 0.5],
    [73, 'CUSTOM', 'Custom3', 0, '#4564d7', 1, '#22326b', 0.5],
    [74, 'CUSTOM', 'Custom4', 0, '#215da1', 1, '#102e50', 0.5],
    [75, 'CUSTOM', 'Custom5', 0, '#45b4e3', 1, '#225a71', 0.5],
    [76, 'CUSTOM', 'Custom6', 0, '#23999d', 1, '#114c4e', 0.5],
    [77, 'CUSTOM', 'Custom7', 0, '#2b937e', 1, '#15493f', 0.5],
    [78, 'CUSTOM', 'Custom8', 0, '#5a8a80', 1, '#2d4540', 0.5],
    [79, 'CUSTOM', 'Custom9', 0, '#0c715d', 1, '#06382e', 0.5],
    [80, 'CUSTOM', 'Custom10', 0, '#39503f', 1, '#1c281f', 0.5],
    [81, 'CUSTOM', 'Custom11', 0, '#728978', 1, '#39443c', 0.5],
    [82, 'CUSTOM', 'Custom12', 0, '#c3ecce', 1, '#617667', 0.5],
    [83, 'CUSTOM', 'Custom13', 0, '#43ae5f', 1, '#21572f', 0.5],
    [84, 'CUSTOM', 'Custom14', 0, '#8000bc', 1, '#40005e', 0.5],
    [85, 'CUSTOM', 'Custom15', 0, '#3535ff', 1, '#1a1a7f', 0.5],
    [86, 'CUSTOM', 'Custom16', 0, '#2e4756', 1, '#17232b', 0.5],
    [87, 'CUSTOM', 'Custom17', 0, '#99842f', 1, '#4c4217', 0.5],
    [88, 'CUSTOM', 'Custom18', 0, '#ffffaa', 1, '#7f7f55', 0.5],
    [89, 'CUSTOM', 'Custom19', 0, '#99842f', 1, '#4c4217', 0.5],
    [90, 'CUSTOM', 'Custom20', 0, '#2e4756', 1, '#17232b', 0.5],
    [91, 'CUSTOM', 'Custom21', 0, '#00b400', 1, '#005a00', 0.5],
    [92, 'CUSTOM', 'Custom22', 0, '#000080', 1, '#000040', 0.5],
    [93, 'CUSTOM', 'Custom23', 0, '#15935f', 1, '#a.492f', 0.5],
    [94, 'CUSTOM', 'Custom24', 0, '#008080', 1, '#004040', 0.5],
    [95, 'CUSTOM', 'Custom25', 0, '#800080', 1, '#400040', 0.5],
    [96, 'CUSTOM', 'Custom26', 0, '#9966ff', 1, '#4c337f', 0.5],
    [97, 'CUSTOM', 'Custom27', 0, '#00cc66', 1, '#006633', 0.5],
    [98, 'CUSTOM', 'Custom28', 0, '#70dbfa', 1, '#386d7d', 0.5],
    [99, 'CUSTOM', 'Custom29', 0, '#bc8e00', 1, '#5e4700', 0.5],
    [100, 'CUSTOM', 'Custom30', 0, '#00ff00', 1, '#007f00', 0.5],
    [361, 'SUBSTRATE', 'Dielectric1', 0, '#000000', 1, '#000000', 0.5],
)
_STANDARD_RULES = (
    ['NET', 'VCC', None, None, 1, None, 0, None],
    ['NET', 'GND', None, None, 1, None, 0, None],
    ['RULE_TEMPLATE', 'JLCPCB Capability(Two Layers Board)'],
    ['RULE', '1', 'copperThickness1oz', 1, ['mm', [[4.0157], [5.9843, 5.9843], [5.9843, 5.9843, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843], [11.811, 5.9843, 5.9843, 5.9843, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843, 11.811, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843], [11.811, 11.811, 11.811, 11.811, 11.811, 11.811, 11.811, 11.811], [6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9]]]],
    ['RULE', '1', 'copperThickness2oz', 0, ['mm', [[7.9921], [5.9843, 5.9843], [5.9843, 5.9843, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843], [11.811, 5.9843, 5.9843, 5.9843, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843, 11.811, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843], [5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843, 5.9843], [11.811, 11.811, 11.811, 11.811, 11.811, 11.811, 11.811, 11.811], [6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9, 6.9]]]],
    ['RULE', '2', 'otherClearance', 1, ['mm', 0, 0, 11.811]],
    ['RULE', '3', 'copperThickness1oz', 1, ['mm', 5, 10, 100]],
    ['RULE', '3', 'copperThickness2oz', 0, ['mm', 7.9921, 10, 100]],
    ['RULE', '11', 'netLength', 1, ['mm', 0, 0]],
    ['RULE', '10', 'differentialPair', 1, ['mm', 5, 10, 100, 6, 6, 0, 10]],
    ['RULE', '4', 'blindVia', 1, []],
    ['RULE', '5', 'viaSize', 1, ['mm', 9.8425, 12.0079, 196.8504, 5.9055, 6.0039, 124.0157]],
    ['RULE', '6', 'innerPlane', 1, ['mm', 10, 10, 0, 10, 10, 90, 0, 10, 10, 90]],
    ['RULE', '7', 'copperRegion', 1, ['mm', 10, 10, 0, 10, 10, 90, 0, 0, 10, 10, 90]],
    ['RULE', '8', 'pasteMaskExpansion', 1, ['mm', 0, 0, -1000, -1000]],
    ['RULE', '9', 'solderMaskExpansion', 1, ['mm', 0, 0, -1000, -1000, 0, 0]],
    ['RULE', '12', 'Common', 1, [0, 1, 0, 1, 0, [1, 2], []]],
    ['RULE_SELECTOR', ['NET', 'VCC'], 4, {}],
    ['RULE_SELECTOR', ['NET', 'GND'], 4, {}],
    ['PRIMITIVE', 'ALL', 1, 0],
    ['PRIMITIVE', 'COMPONENT', 1, 1],
    ['PRIMITIVE', 'PROPERTY', 1, 1],
    ['PRIMITIVE', 'COMPONENTSILK', 1, 1],
    ['PRIMITIVE', 'TRACK', 1, 1],
    ['PRIMITIVE', 'VIA', 1, 1],
    ['PRIMITIVE', 'TESTPOINT', 1, 1],
    ['PRIMITIVE', 'PAD', 1, 1],
    ['PRIMITIVE', 'PADSPAIR', 1, 0],
    ['PRIMITIVE', 'NETWORK', 1, 0],
    ['PRIMITIVE', 'SUTUREHOLE', 1, 1],
    ['PRIMITIVE', 'TEARDROP', 1, 1],
    ['PRIMITIVE', 'RATLINE', 0, 0],
    ['PRIMITIVE', 'GROUP', 1, 0],
    ['PRIMITIVE', 'TEXT', 1, 1],
    ['PRIMITIVE', 'IMAGE', 1, 1],
    ['PRIMITIVE', 'PICTURE', 1, 1],
    ['PRIMITIVE', 'DIMENSION', 1, 1],
    ['PRIMITIVE', 'BOARDOUTLINE', 1, 1],
    ['PRIMITIVE', 'SLOTREGION', 1, 1],
    ['PRIMITIVE', 'FILLREGIEN', 1, 1],
    ['PRIMITIVE', 'COPPEROUTLINE', 1, 1],
    ['PRIMITIVE', 'COPPERFILLED', 1, 1],
    ['PRIMITIVE', 'PROHIBITEDREGION', 1, 1],
    ['PRIMITIVE', 'CONSTRAINT', 1, 1],
    ['PRIMITIVE', 'PARTITION', 0, 0],
    ['PRIMITIVE', 'LINE', 1, 1],
    ['PRIMITIVE', 'LOCKED', 1, 1],
    ['PRIMITIVE', 'UNLOCKED', 1, 1],
    ['PRIMITIVE', 'SHELL', 1, 1],
    ['PRIMITIVE', 'BOSS', 1, 1],
    ['PRIMITIVE', 'CREASE', 1, 1],
    ['PRIMITIVE', 'TOPSHELLCUT', 1, 1],
    ['PRIMITIVE', 'SIDESHELLCUT', 1, 1],
    ['PRIMITIVE', 'TOPBOTTOMENTITY', 1, 1],
    ['PRIMITIVE', 'SIDEENTITY', 1, 1],
    ['PRIMITIVE', 'FPC_STIFFENER', 1, 1],
)
_PANEL = (
    ['PANELIZE', 0, 1, 1, 0, 0, 1],
    ['PANELIZE_STAMP', 1, 0, 1, 21.6535, 8, 33.4646],
    ['PANELIZE_SIDE', 1, 1, 236.2205, 78.7402, 39.3701, 19.685],
    ['PANELIZE_STAMP', 0, 0, 1, 21.6535, 8, 33.4646],
    ['PANELIZE_SIDE', 0, 0, 236.2205, 78.7402, 39.3701, 19.685],
)
_SHEET = (
    ["DOCTYPE", "SCH", "1.1"],
    ["HEAD", {"originX": 0, "originY": 0, "version": "2", "maxId": 1}],
)


def _mil(value: float) -> float:
    return round(float(value) * MM_TO_MIL, 3)


def _header(config: ProcessConfig, *, editable: bool = False) -> Iterator[list[Any]]:
    yield ["DOCTYPE", "PCB", "1.8"]
    yield ["HEAD", {"editorVersion": _VERSION, "importFlag": 0}]
    yield ["CANVAS", 0, 0, "mil", 5, 5, 5, 5, 1, 1, 2, 0, 5]
    for layer in _LAYERS:
        yield ["LAYER", *layer]
    core = max(4.0, _mil(config.board_thickness_mm - 0.09))
    for layer_id in (3, 7, 5, 1, 361, 2, 6, 8, 4):
        if layer_id == 361:
            yield ["LAYER_PHYS", 361, "FR4", core, 4.5, 0, 1]
        elif layer_id in (5, 6):
            yield ["LAYER_PHYS", layer_id, "", 0.394, 3.3, 0.02, 1]
        else:
            thickness = 1.378 if layer_id in (1, 2) else 0
            yield ["LAYER_PHYS", layer_id, None, thickness, None, None, 1]
    yield ["ACTIVE_LAYER", 1]
    for row in _STANDARD_RULES:
        if editable and row[:2] == ["PRIMITIVE", "GROUP"]:
            yield ["PRIMITIVE", "GROUP", 1, 1]
        else:
            yield row
    top_silk_hex = _SILK_HEX[config.silk_color]
    bot_silk_enum = config.back_silk_color if config.back_craft_mode != "same" else config.silk_color
    bot_silk_hex = _SILK_HEX[bot_silk_enum]
    yield ["SILK_OPTS", 3, "#000000", top_silk_hex]
    yield ["SILK_OPTS", 4, "#000000", bot_silk_hex]
    yield ["PREFERENCE", 0, 10, 0, 12.0078, 24.0158, 1, 2, "L45", 1, 0, 0, 1, None, 0,
           3, "OPTIMIZA_OPEN", 0, "OPTIMIZA_WEAK", True, True]
    yield from _PANEL


def _coordinates(points_mm: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(points_mm, dtype=float) * [MM_TO_MIL, -MM_TO_MIL], 3)


def _path(points: np.ndarray, closed: bool) -> list[Any]:
    values = points.ravel().tolist()
    if closed and values[:2] != values[-2:]:
        values.extend(values[:2])
    values.insert(2, "L")
    return values


def _slot_path(loop_mm: np.ndarray) -> list[Any]:
    """A slot is its own solid polygon, so orient it as an exterior in Y-up mil."""
    points = _coordinates(loop_mm)
    # Points distinct in the source can coincide on the 0.001 mil export grid.
    points = points[np.any(points != np.roll(points, -1, axis=0), axis=1)]
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Invalid slot coordinates at EPRO precision")
    slot = Polygon(points)
    if not slot.is_valid or slot.area <= 0:
        raise ValueError("Invalid slot geometry at EPRO precision")
    if not slot.exterior.is_ccw:
        points = np.roll(points[::-1], 1, axis=0)
    return _path(points, True)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _blob_path(digest: str) -> str:
    encoded = base64.b64encode(digest.encode("ascii")).decode("ascii")
    return f"BLOB/{encoded}.eblob"


def _component_batches(spec: EasyEDAImageSpec) -> Iterator[list[list[Any]]]:
    """Keep each VTracer outer contour and its holes together, including tiny islands."""
    sizes = getattr(spec, "component_sizes", ())
    if len(sizes) < 2 or min(sizes) <= 0 or sum(sizes) != len(spec.paths):
        # Older specs lack topology. A winding guess can turn cutouts into ink.
        yield spec.paths
        return
    components = []
    start = 0
    for count in sizes:
        components.append(spec.paths[start:start + count])
        start += count
    boxes = [_path_bounds(component) for component in components]
    if any(width <= 0 or height <= 0 for _, _, width, height in boxes):
        # A path clamped to the board edge cannot get a valid independent box.
        yield spec.paths
        return
    if len(components) <= 512:
        yield from components
        return

    # Limit the number of selectable objects per source IMAGE. Keep the 256
    # largest components separate and collect nearby detail in a 16 x 16 grid.
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][2] * boxes[i][3], reverse=True)
    for index in order[:256]:
        yield components[index]
    cells: dict[tuple[int, int], list[list[Any]]] = {}
    for index in order[256:]:
        x, y, w, h = boxes[index]
        col = min(15, max(0, math.floor(16 * ((x + w / 2) / spec.width + 0.5))))
        row = min(15, max(0, math.floor(16 * ((y + h / 2) / spec.height + 0.5))))
        cells.setdefault((col, row), []).extend(components[index])
    yield from cells.values()


def _path_bounds(paths: list[list[Any]]) -> tuple[float, float, float, float]:
    """Return left, lower, width and height including all cubic controls in mil."""
    values = [v for path in paths for v in path if not isinstance(v, str)]
    xs, ys = values[::2], values[1::2]
    left, lower = min(xs), min(ys)
    return left, lower, max(xs) - left, max(ys) - lower


def _editable_images(spec: EasyEDAImageSpec, bottom: bool) -> Iterator[EasyEDAImageSpec]:
    """Re-anchor centered L/C coordinates, never flatten or resample the curves."""
    for paths in _component_batches(spec):
        if paths is spec.paths:
            yield spec
            continue
        left, lower, width, height = _path_bounds(paths)
        offsets = (left + width / 2, lower + height / 2)
        centered = []
        for path in paths:
            shifted: list[Any] = []
            axis = 0
            for token in path:
                if isinstance(token, str):
                    shifted.append(token)
                else:
                    # The source grid is 0.001 mil. A change of center can
                    # introduce another half-grid step even on integer inputs.
                    shifted.append(round(token - offsets[axis], 6))
                    axis = 1 - axis
            centered.append(shifted)
        x_shift = spec.width / 2 + left
        yield EasyEDAImageSpec(
            start_x=round(spec.start_x - x_shift if bottom else spec.start_x + x_shift, 6),
            start_y=round(spec.start_y - spec.height / 2 + lower + height, 6),
            width=round(width, 6),
            height=round(height, 6),
            paths=centered,
        )



_HOLE_PAD_CLEARANCE_MM = 0.45
_HOLE_DRILL_CLEARANCE_MM = 0.55
_IMAGE_ZONE_GAP_MM = 0.25


def _iter_polygons(geom: Any) -> Iterator[Polygon]:
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        if geom.area > 1e-6:
            yield geom
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            yield from _iter_polygons(part)


def _ring_to_local_lpath(
    coords_mm: np.ndarray, cx_mil: float, cy_mil: float, sign: int, is_exterior: bool,
) -> list[Any] | None:
    arr = np.asarray(coords_mm, dtype=np.float64)
    if len(arr) < 4:
        return None
    px_mil = arr[:, 0] * MM_TO_MIL
    py_mil = -arr[:, 1] * MM_TO_MIL
    lx = np.round(sign * (px_mil - cx_mil), 3)
    ly = np.round(py_mil - cy_mil, 3)
    pts = np.column_stack((lx, ly))
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[keep]
    if len(pts) < 3:
        return None
    if not np.all(pts[0] == pts[-1]):
        pts = np.vstack((pts, pts[0]))
    if len(pts) < 4:
        return None
    area = 0.5 * float(np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1]))
    if abs(area) < 1e-4:
        return None
    if (area > 0) != is_exterior:
        pts = pts[::-1]
    values = [float(v) for v in pts.ravel().tolist()]
    values.insert(2, "L")
    return values


def _polygons_to_spec(polys: list[Polygon], bottom: bool) -> EasyEDAImageSpec | None:
    valid = [p for p in polys if not p.is_empty and p.area > 1e-6]
    if not valid:
        return None
    minx = min(p.bounds[0] for p in valid) * MM_TO_MIL
    miny_mm = min(p.bounds[1] for p in valid)
    maxx = max(p.bounds[2] for p in valid) * MM_TO_MIL
    maxy_mm = max(p.bounds[3] for p in valid)
    miny = -maxy_mm * MM_TO_MIL
    maxy = -miny_mm * MM_TO_MIL
    width = maxx - minx
    height = maxy - miny
    if width <= 1e-3 or height <= 1e-3:
        return None
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    sign = -1 if bottom else 1
    paths: list[list[Any]] = []
    for poly in valid:
        ext = _ring_to_local_lpath(np.asarray(poly.exterior.coords), cx, cy, sign, True)
        if ext is None:
            continue
        paths.append(ext)
        for interior in poly.interiors:
            hole_ring = _ring_to_local_lpath(np.asarray(interior.coords), cx, cy, sign, False)
            if hole_ring is not None:
                paths.append(hole_ring)
    if not paths:
        return None
    return EasyEDAImageSpec(
        start_x=round(maxx if bottom else minx, 6),
        start_y=round(maxy, 6),
        width=round(width, 6),
        height=round(height, 6),
        paths=paths,
    )


def _stroke_lines_to_polygons(
    lines: list[GoldPolyline], expansion_mm: float, board: BoardGeometry, config: ProcessConfig,
) -> list[Polygon]:
    if not lines:
        return []
    buffered = []
    for line in lines:
        pts = np.asarray(line.points_mm, dtype=np.float64)
        ls = LineString(np.vstack((pts, pts[0])) if line.closed else pts)
        half_w = max(0.02, (line.width_mm + 2.0 * expansion_mm) / 2.0)
        buffered.append(ls.buffer(half_w, cap_style=1, join_style=1, quad_segs=8))
    merged = unary_union(buffered)
    margin = max(0.40, config.edge_clearance_mm)
    safe = board_safe_region(board, margin)
    if board.outline_mm is None and board.corner_radius_mm > 0:
        r = min(board.corner_radius_mm, 0.45 * min(board.width_mm, board.height_mm))
        inset = max(margin + 0.05, r - max(0.0, r - (margin + 0.05)) / math.sqrt(2.0))
        safe = safe.intersection(box(inset, inset, board.width_mm - inset, board.height_mm - inset))
    clipped = merged.intersection(safe)
    return list(_iter_polygons(clipped))


def _shift_spec_paths(paths: list[list[Any]], dx: float, dy: float) -> list[list[Any]]:
    shifted_all: list[list[Any]] = []
    for path in paths:
        out: list[Any] = []
        axis = 0
        for token in path:
            if isinstance(token, str):
                out.append(token)
            else:
                out.append(round(float(token) + float(dx if axis == 0 else dy), 6))
                axis = 1 - axis
        shifted_all.append(out)
    return shifted_all


def _merge_specs_and_lines(
    specs: list[EasyEDAImageSpec],
    lines: list[GoldPolyline],
    expansion_mm: float,
    board: BoardGeometry,
    config: ProcessConfig,
    bottom: bool,
) -> EasyEDAImageSpec | None:
    line_polys = _stroke_lines_to_polygons(lines, expansion_mm, board, config)
    if len(specs) == 1 and not line_polys:
        return specs[0]
    if not specs and not line_polys:
        return None
    sign = -1 if bottom else 1
    minx = float("inf")
    maxx = float("-inf")
    miny = float("inf")
    maxy = float("-inf")
    spec_centers: list[tuple[EasyEDAImageSpec, float, float]] = []
    for spec in specs:
        cx = spec.start_x + sign * (spec.width / 2.0)
        cy = spec.start_y - spec.height / 2.0
        spec_centers.append((spec, cx, cy))
        x0 = spec.start_x - spec.width if bottom else spec.start_x
        x1 = spec.start_x if bottom else spec.start_x + spec.width
        y0 = spec.start_y - spec.height
        y1 = spec.start_y
        minx = min(minx, x0)
        maxx = max(maxx, x1)
        miny = min(miny, y0)
        maxy = max(maxy, y1)
    for poly in line_polys:
        bx0, by0, bx1, by1 = poly.bounds
        minx = min(minx, bx0 * MM_TO_MIL)
        maxx = max(maxx, bx1 * MM_TO_MIL)
        miny = min(miny, -by1 * MM_TO_MIL)
        maxy = max(maxy, -by0 * MM_TO_MIL)
    width = maxx - minx
    height = maxy - miny
    if width <= 1e-3 or height <= 1e-3:
        return None
    new_cx = (minx + maxx) / 2.0
    new_cy = (miny + maxy) / 2.0
    combined: list[list[Any]] = []
    sizes_valid = all(
        bool(getattr(s, "component_sizes", ())) and sum(s.component_sizes) == len(s.paths)
        for s in specs
    )
    merged_sizes: list[int] = []
    for spec, old_cx, old_cy in spec_centers:
        dx = sign * (old_cx - new_cx)
        dy = old_cy - new_cy
        combined.extend(_shift_spec_paths(spec.paths, dx, dy))
        if sizes_valid:
            merged_sizes.extend(spec.component_sizes)
    for poly in line_polys:
        ext = _ring_to_local_lpath(np.asarray(poly.exterior.coords), new_cx, new_cy, sign, True)
        if ext is None:
            continue
        combined.append(ext)
        ring_count = 1
        for interior in poly.interiors:
            hole_ring = _ring_to_local_lpath(np.asarray(interior.coords), new_cx, new_cy, sign, False)
            if hole_ring is not None:
                combined.append(hole_ring)
                ring_count += 1
        if sizes_valid:
            merged_sizes.append(ring_count)
    if not combined:
        return None
    return EasyEDAImageSpec(
        start_x=round(maxx if bottom else minx, 6),
        start_y=round(maxy, 6),
        width=round(width, 6),
        height=round(height, 6),
        paths=combined,
        component_sizes=tuple(merged_sizes) if sizes_valid else (),
    )


def _spec_to_shapely_geometry(spec: EasyEDAImageSpec, bottom: bool) -> Any:
    sign = -1 if bottom else 1
    cx = spec.start_x + sign * (spec.width / 2.0)
    cy = spec.start_y - spec.height / 2.0
    solids: list[Polygon] = []
    holes: list[Polygon] = []
    for path in spec.paths:
        local_pts = np.asarray(_points(path, True), dtype=np.float64)
        if len(local_pts) < 4:
            continue
        area = 0.5 * float(np.sum(
            local_pts[:-1, 0] * local_pts[1:, 1] - local_pts[1:, 0] * local_pts[:-1, 1]
        ))
        if abs(area) < 1e-5:
            continue
        px_mm = (cx + sign * local_pts[:, 0]) * MM_PER_MIL
        py_mm = -(cy + local_pts[:, 1]) * MM_PER_MIL
        poly = Polygon(np.column_stack((px_mm, py_mm)))
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        if area > 0:
            solids.append(poly)
        else:
            holes.append(poly)
    if not solids:
        return Polygon()
    geom = unary_union(solids)
    if holes:
        geom = geom.difference(unary_union(holes))
    return geom


def _recenter_spec_paths(
    spec: EasyEDAImageSpec,
    paths: list[list[Any]],
    bottom: bool,
    component_sizes: tuple[int, ...] = (),
) -> EasyEDAImageSpec | None:
    """Re-anchor a subset of paths from `spec` preserving original L/C curves."""
    if not paths:
        return None
    left, lower, width, height = _path_bounds(paths)
    if width <= 1e-3 or height <= 1e-3:
        return None
    offsets = (left + width / 2.0, lower + height / 2.0)
    centered: list[list[Any]] = []
    for path in paths:
        shifted: list[Any] = []
        axis = 0
        for token in path:
            if isinstance(token, str):
                shifted.append(token)
            else:
                shifted.append(round(float(token) - offsets[axis], 6))
                axis = 1 - axis
        centered.append(shifted)
    x_shift = spec.width / 2.0 + left
    return EasyEDAImageSpec(
        start_x=round(spec.start_x - x_shift if bottom else spec.start_x + x_shift, 6),
        start_y=round(spec.start_y - spec.height / 2.0 + lower + height, 6),
        width=round(width, 6),
        height=round(height, 6),
        paths=centered,
        component_sizes=component_sizes,
    )


def _polygon_to_epro_fill_rings(
    poly_mm: Polygon, width_mil: float, height_mil: float,
) -> list[list[list[Any]]]:
    """Convert a top-view mm Polygon into valid EasyEDA Pro Y-up mil FILL ring lists."""
    if poly_mm.is_empty or poly_mm.area <= 1e-6:
        return []
    work = poly_mm.simplify(0.002, preserve_topology=True)
    if not work.is_valid:
        work = work.buffer(0)
    result: list[list[list[Any]]] = []

    def _to_mil_ring(coords: Any) -> np.ndarray | None:
        arr = np.asarray(coords, dtype=np.float64)
        if len(arr) < 4:
            return None
        mx = np.clip(np.round(arr[:, 0] * MM_TO_MIL, 3), 0.0, width_mil)
        my = np.clip(np.round(-arr[:, 1] * MM_TO_MIL, 3), -height_mil, 0.0)
        pts = np.column_stack((mx, my))
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
        pts = pts[keep]
        if len(pts) >= 2 and np.all(pts[0] == pts[-1]):
            pts = pts[:-1]
        return pts if len(pts) >= 3 else None

    for part in _iter_polygons(work):
        ext_pts = _to_mil_ring(part.exterior.coords)
        if ext_pts is None:
            continue
        hole_pts_list = []
        for interior in part.interiors:
            hp = _to_mil_ring(interior.coords)
            if hp is not None:
                hole_pts_list.append(hp)
        mil_poly = Polygon(ext_pts, hole_pts_list)
        if not mil_poly.is_valid:
            mil_poly = mil_poly.buffer(0)
        for piece in _iter_polygons(mil_poly):
            if piece.area <= 1e-4:
                continue
            oriented = orient(piece, sign=1.0)
            rings_out: list[list[Any]] = []
            valid_piece = True
            for r_idx, ring in enumerate((oriented.exterior, *oriented.interiors)):
                r_arr = np.asarray(ring.coords, dtype=np.float64)
                r_arr = np.column_stack((
                    np.clip(np.round(r_arr[:, 0], 3), 0.0, width_mil),
                    np.clip(np.round(r_arr[:, 1], 3), -height_mil, 0.0),
                ))
                keep = np.ones(len(r_arr), dtype=bool)
                keep[1:] = np.any(r_arr[1:] != r_arr[:-1], axis=1)
                r_arr = r_arr[keep]
                if len(r_arr) >= 2 and np.all(r_arr[0] == r_arr[-1]):
                    r_arr = r_arr[:-1]
                if len(r_arr) < 3:
                    if r_idx == 0:
                        valid_piece = False
                        break
                    continue
                closed_pts = np.vstack((r_arr, r_arr[0]))
                area = 0.5 * float(np.sum(
                    closed_pts[:-1, 0] * closed_pts[1:, 1] - closed_pts[1:, 0] * closed_pts[:-1, 1]
                ))
                if area == 0.0 or (area > 0.0) != (r_idx == 0):
                    if r_idx == 0:
                        valid_piece = False
                        break
                    continue
                rings_out.append(_path(r_arr, True))
            if valid_piece and rings_out:
                result.append(rings_out)
    return result


def _partition_spec_for_epro(
    spec: EasyEDAImageSpec, board: BoardGeometry, config: ProcessConfig, bottom: bool,
) -> tuple[list[EasyEDAImageSpec], list[Polygon]]:
    """Emit a single cubic-Bezier IMAGE when its bbox clears outline/drills, otherwise emit pure seamless FILL polygons so EasyEDA Pro never reports IMAGE bbox collisions."""
    profile = Polygon(_outline_loops(board)[0])
    board_req = max(MIN_BOARD_GAP, config.edge_clearance_mm)
    keepouts = [
        (
            h.x_mm,
            h.y_mm,
            max(
                h.diameter_mm / 2.0 + _HOLE_DRILL_CLEARANCE_MM,
                (h.ring_outer_diameter_mm / 2.0 + _HOLE_PAD_CLEARANCE_MM) if h.plated_gold_ring else 0.0,
            ),
        )
        for h in board.holes
    ]

    def _spec_ok(cand: EasyEDAImageSpec) -> bool:
        ca = CopperArtwork(cand, bottom)
        if not all(ca.bounds.distance(Point(hx, hy)) >= kr - 1e-6 for hx, hy, kr in keepouts):
            return False
        edge_gap = image_board_gap(profile, [cand], bottom)
        return edge_gap is None or edge_gap >= board_req + 0.01

    if _spec_ok(spec):
        return [spec], []

    sizes = getattr(spec, "component_sizes", ())
    has_valid_sizes = bool(sizes) and min(sizes) > 0 and sum(sizes) == len(spec.paths)

    def _finalize_fill(geoms: list[Any]) -> list[Polygon]:
        if not geoms:
            return []
        fill_union = unary_union(geoms)
        for hx, hy, kr in keepouts:
            fill_union = fill_union.difference(Point(hx, hy).buffer(kr, 16))
        if fill_union.is_empty:
            return []
        if not profile.covers(fill_union) or profile.exterior.distance(fill_union) < board_req:
            fill_union = fill_union.intersection(board_safe_region(board, board_req + 0.01))
        return list(_iter_polygons(fill_union))

    if not has_valid_sizes:
        whole = _spec_to_shapely_geometry(spec, bottom)
        return [], _finalize_fill([whole] if not whole.is_empty else [])

    comp_geoms: list[Any] = []
    cursor = 0
    for cnt in sizes:
        c_paths = spec.paths[cursor:cursor + cnt]
        cursor += cnt
        # Evaluate each component independently so nested solid islands inside
        # outer holes are preserved rather than erased by global hole subtraction.
        geom = _spec_to_shapely_geometry(
            EasyEDAImageSpec(spec.start_x, spec.start_y, spec.width, spec.height, c_paths),
            bottom,
        )
        if not geom.is_empty:
            comp_geoms.append(geom)

    return [], _finalize_fill(comp_geoms)


def _split_spec_around_holes(
    spec: EasyEDAImageSpec, board: BoardGeometry, config: ProcessConfig, bottom: bool,
) -> list[EasyEDAImageSpec]:
    """Compatibility wrapper returning only the safe native IMAGE specs."""
    return _partition_spec_for_epro(spec, board, config, bottom)[0]


def export_epro_bytes(layers: ManufacturingLayers, config: ProcessConfig,
                      project_name: str = "GoldTrace_Art", *, editable: bool = False) -> bytes:
    """Optionally split native images into selectable components, pairing matching openings."""
    _check_inputs(layers, project_name)
    board = layers.board
    pcb_id = uuid.uuid4().hex
    sch_id = uuid.uuid4().hex
    sheet_uuid = uuid.uuid4().hex
    project = {
        "schematics": {sch_id: {"name": "Schematic1", "sheets": [
            {"name": "P1", "id": 1, "uuid": sheet_uuid},
        ]}},
        "pcbs": {pcb_id: project_name}, "panels": {}, "symbols": {},
        "footprints": {}, "devices": {}, "boards": {"Board1": {"schematic": sch_id, "pcb": pcb_id}},
        "config": {"title": project_name, "cbbProject": False, "defaultSheet": sheet_uuid, "editorVersion": _VERSION},
    }
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        for directory in ("SHEET", "INSTANCE", "SYMBOL", "FOOTPRINT", "POUR", "PANEL", "FONT", "PCB", "BLOB"):
            archive.writestr(directory + "/", b"")
        archive.writestr("project.json", _json(project))
        archive.writestr(f"SHEET/{sch_id}/1.esch", "\n".join(map(_json, _SHEET)) + "\n")
        records = [_json(row) for row in _header(config, editable=editable)]
        header_size = len(records)

        def emit(kind: str, *fields: Any, group: int = 0) -> None:
            entity = f"e{len(records) - header_size + 1}"
            records.append(_json([kind, entity, group, *fields]))

        outer = _outline_loops(board)[0]
        emit("POLY", "", 11, 4, _path(_coordinates(outer), True), 0)
        # EasyEDA Pro TPcbFill: a SOLID fill on MULTI is a through-board slot.
        # Use the V2 slot record's 1 mil width and one closed path per opening.
        for loop in board.cutouts_mm:
            emit("FILL", "", 12, 1, 0, [_slot_path(loop)], 0)
        for index, hole in enumerate(board.holes, 1):
            drill = _mil(hole.diameter_mm)
            ring = _mil(hole.ring_outer_diameter_mm) if hole.plated_gold_ring else drill
            emit("PAD", "", 12, f"H{index}", _mil(hole.x_mm), _mil(-hole.y_mm), 0,
                 ["ROUND", drill, drill], ["ELLIPSE", ring, ring], [], 0, 0, 0,
                 int(hole.plated_gold_ring), 0, None, None, None, None, 0, None, None, None, None, [])
        merged_layer_lines: dict[int, tuple[list[GoldPolyline], float]] = {}
        for _, ext, mask, lines, expansion in _prepared_layers(layers, config):
            layer_id = _LAYER_IDS[ext]
            has_native = layer_id in layers.native_images
            if not has_native:
                for rings in _fills(mask, board):
                    # EasyEDA Pro V4.1.x silently drops FILL primitives containing "C" Bezier tokens;
                    # flatten each Bezier-fitted ring to high-precision (0.04 mil) "L" vertices.
                    flat_rings = [
                        _path(np.round(np.asarray(_points(ring, True), dtype=float), 3), True)
                        for ring in rings
                    ]
                    emit("FILL", "", layer_id, 0, 0, flat_rings, 0)
            if has_native and layer_id in (1, 2, 5, 6) and lines:
                # Merge decorative copper/mask POLY strokes into the same IMAGE so EasyEDA Pro
                # never reports copperThickness1oz IMAGE-to-LINE bbox collisions.
                merged_layer_lines[layer_id] = (lines, expansion)
            else:
                for line in lines:
                    width = _mil(round(line.width_mm + 2 * expansion, 4))
                    emit("POLY", "", layer_id, width, _path(_coordinates(line.points_mm), line.closed), 0)
        raw_images = {
            layer_id: value if isinstance(value, list) else [value]
            for layer_id, value in layers.native_images.items()
        }
        def _same_spec(a: EasyEDAImageSpec, b: EasyEDAImageSpec) -> bool:
            return (
                a is b
                or (
                    a.start_x == b.start_x
                    and a.start_y == b.start_y
                    and a.width == b.width
                    and a.height == b.height
                    and a.paths == b.paths
                )
            )

        images: dict[int, list[EasyEDAImageSpec]] = {}
        extra_fills: dict[int, list[list[list[Any]]]] = {}
        partition_cache: list[tuple[bool, EasyEDAImageSpec, list[EasyEDAImageSpec], list[list[list[Any]]]]] = []
        width_mil = _mil(board.width_mm)
        height_mil = _mil(board.height_mm)
        for layer_id, specs in raw_images.items():
            bottom = layer_id in (2, 4, 6)
            if layer_id in (1, 2, 5, 6):
                extra_lines, extra_exp = merged_layer_lines.get(layer_id, ([], 0.0))
                unified = _merge_specs_and_lines(specs, extra_lines, extra_exp, board, config, bottom)
                if unified is not None:
                    cached_part = next(
                        ((imgs, fills) for b_flag, u_spec, imgs, fills in partition_cache
                         if b_flag == bottom and _same_spec(u_spec, unified)),
                        None,
                    )
                    if cached_part is None:
                        part_imgs, part_polys = _partition_spec_for_epro(unified, board, config, bottom)
                        part_fills: list[list[list[Any]]] = []
                        for poly in part_polys:
                            part_fills.extend(_polygon_to_epro_fill_rings(poly, width_mil, height_mil))
                        partition_cache.append((bottom, unified, part_imgs, part_fills))
                    else:
                        part_imgs, part_fills = cached_part
                    images[layer_id] = part_imgs
                    if part_fills:
                        extra_fills[layer_id] = part_fills
            else:
                images[layer_id] = specs

        group_count = 0
        for layer_id, specs in images.items():
            for spec in specs:
                targets = [layer_id]
                if editable and layer_id in (1, 2, 5, 6):
                    # Match identical metal/opening geometry even if merging or hole splitting
                    # created distinct EasyEDAImageSpec instances. Relief-only copper stays separate.
                    partner = layer_id + 4 if layer_id < 5 else layer_id - 4
                    if any(_same_spec(other, spec) for other in images.get(partner, [])):
                        if layer_id >= 5:
                            continue
                        targets.append(partner)
                bottom = layer_id in (2, 4, 6)
                pieces = _editable_images(spec, bottom) if editable else (spec,)
                for piece in pieces:
                    group = 0
                    if len(targets) == 2:
                        group_count += 1
                        group = group_count
                        face = "Back" if bottom else "Front"
                        records.append(_json(["GROUP", group, f"{face} metal {group}"]))
                    for target in targets:
                        emit("IMAGE", target, piece.start_x, piece.start_y, piece.width, piece.height,
                             0, 0, piece.paths, 0, group=group)
        for layer_id, fill_rings_list in extra_fills.items():
            partner = (layer_id + 4 if layer_id < 5 else layer_id - 4) if layer_id in (1, 2, 5, 6) else None
            pair_partner = (
                editable and partner is not None
                and extra_fills.get(partner) == fill_rings_list
            )
            if pair_partner and layer_id >= 5:
                continue
            bottom = layer_id in (2, 4, 6)
            for flat_rings in fill_rings_list:
                group = 0
                targets = [layer_id]
                if pair_partner and partner is not None:
                    group_count += 1
                    group = group_count
                    face = "Back" if bottom else "Front"
                    records.append(_json(["GROUP", group, f"{face} metal {group}"]))
                    targets.append(partner)
                for target in targets:
                    emit("FILL", "", target, 0, 0, flat_rings, 0, group=group)
        for layer_id, side, rgba in ((3, "Top", layers.top_color_silk_rgba),
                                     (4, "Bottom", layers.bottom_color_silk_rgba)):
            if rgba is None:
                continue
            name = f"ColorSilk_{project_name}_{side}.png"
            url = _PNG_PREFIX + base64.b64encode(color_png(layers, config, bottom=layer_id == 4)).decode("ascii")
            digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
            path = _blob_path(digest)
            if path not in archive.NameToInfo:
                blob = _json(["DOCTYPE", "BLOB", "1.0"]) + "\n" + _json(["BLOB", digest, name, url])
                archive.writestr(path, blob + "\n")
            x_mil = _mil(board.width_mm) if layer_id == 4 else 0
            emit("OBJ", layer_id, name, x_mil, 0, _mil(board.width_mm), _mil(board.height_mm),
                 0, 0, f"blob:{digest}", 0)
        archive.writestr(f"PCB/{pcb_id}.epcb", "\n".join(records) + "\n")
    return data.getvalue()


def _read_rows(archive: ZipFile, path: str) -> list[list[Any]]:
    rows = []
    for number, line in enumerate(archive.read(path).decode('utf-8').splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, list) or not row or not isinstance(row[0], str):
            raise ValueError(f"Invalid record in {path}:{number}")
        rows.append(row)
    return rows


def _verify_blob(archive: ZipFile, reference: str) -> None:
    if not re.fullmatch(r"blob:[0-9a-f]{64}", reference):
        raise ValueError("Invalid OBJ blob reference")
    digest = reference[5:]
    header, blob = _read_rows(archive, _blob_path(digest))
    if header != ["DOCTYPE", "BLOB", "1.0"] or blob[:2] != ["BLOB", digest] or len(blob) != 4:
        raise ValueError("Invalid BLOB record")
    url = blob[3]
    if not isinstance(url, str) or not url.startswith(_PNG_PREFIX):
        raise ValueError("Expected embedded PNG")
    if hashlib.sha256(url.encode()).hexdigest() != digest:
        raise ValueError("BLOB SHA-256 mismatch")
    with Image.open(BytesIO(base64.b64decode(url[len(_PNG_PREFIX):], validate=True)), formats=["PNG"]) as image:
        image.verify()


def _validate_board(
    archive: ZipFile, rows: list[list[Any]], stats: dict[str, Any], image_line_gap: float, board_gap: float,
) -> None:
    if not rows or rows[0] != ["DOCTYPE", "PCB", "1.8"]:
        raise ValueError("Missing PCB DOCTYPE")
    layers = {row[1]: row[2] for row in rows if row[0] == "LAYER"}
    if any(layer[0] not in layers for layer in _LAYERS):
        raise ValueError("Missing PCB layers")
    if layers[11] != "OUTLINE" or layers[12] != "MULTI":
        raise ValueError("Invalid board outline or multi-layer definition")
    for layer_id in (3, 4):
        silk_rec = next((r for r in rows if r[0] == "SILK_OPTS" and r[1] == layer_id), None)
        if (silk_rec is None or len(silk_rec) != 4 or silk_rec[2] != "#000000"
                or not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(silk_rec[3]))):
            raise ValueError(f"Missing SILK_OPTS on layer {layer_id}")
    for record in (*_STANDARD_RULES, *_PANEL):
        if record[:2] == ["PRIMITIVE", "GROUP"] and ["PRIMITIVE", "GROUP", 1, 1] in rows:
            continue
        if record not in rows:
            raise ValueError(f"Missing standard {record[0]} record")
    groups = {row[1] for row in rows if row[0] == "GROUP"}
    if groups:
        stats["GROUP"] = len(groups)
    outlines = [row[6] for row in rows if row[0] == "POLY" and row[4] == 11]
    if len(outlines) != 1:
        raise ValueError("Expected one board outline with cutouts encoded as multi-layer slots")
    outer = Polygon(_points(outlines[0], True))
    if not outer.is_valid or outer.area <= 0:
        raise ValueError("Invalid board outline")
    cutouts: list[Polygon] = []
    _, bottom, width, _ = outer.bounds
    image = next((row for row in rows if row[0] == "OBJ"), None)
    if image is not None:
        width, bottom = image[7], -image[8]
    if not (0 < width < math.inf and -math.inf < bottom < 0):
        raise ValueError("Invalid board dimensions")
    stats.update(width_mil=width, height_mil=-bottom, layers=len(layers))

    def check_point(horizontal: float, vertical: float) -> None:
        if not (0 <= horizontal <= width and bottom <= vertical <= 0):
            raise ValueError("Coordinate outside board envelope")

    verified: set[str] = set()
    for row in rows:
        kind = row[0]
        if kind not in ("POLY", "FILL", "PAD", "OBJ", "IMAGE"):
            continue
        stats[kind] = stats.get(kind, 0) + 1
        if row[2] != 0 and row[2] not in groups:
            raise ValueError("Primitive references a missing group")
        if kind == "IMAGE":
            if ["PRIMITIVE", "IMAGE", 1, 1] not in rows:
                raise ValueError("Missing PRIMITIVE IMAGE declaration")
            if (len(row) != 12 or row[3] not in layers or row[6] <= 0 or row[7] <= 0
                    or not isinstance(row[10], list) or not row[10]):
                raise ValueError("Invalid IMAGE record")
            is_bottom_layer = row[3] in (2, 4, 6)
            sx, sy, box_w, box_h = float(row[4]), float(row[5]), float(row[6]), float(row[7])
            if is_bottom_layer and (sx - box_w < -0.5 or sx > width + 0.5):
                raise ValueError("Bottom IMAGE bounding box outside board X envelope")
            cx_box = (sx - box_w / 2.0) if is_bottom_layer else (sx + box_w / 2.0)
            cy_box = sy - box_h / 2.0
            for subpath in row[10]:
                x0, y0 = float(subpath[0]), float(subpath[1])
                vals = [v for v in subpath if not isinstance(v, str)]
                if len(vals) < 6 or len(vals) % 2 != 0:
                    raise ValueError("Invalid IMAGE subpath vertices")
                if abs(vals[-2] - x0) > 0.05 or abs(vals[-1] - y0) > 0.05:
                    raise ValueError("Unclosed IMAGE subpath")
                for bx, by in zip(vals[0::2], vals[1::2]):
                    ax = (cx_box - bx) if is_bottom_layer else (cx_box + bx)
                    ay = cy_box + by
                    if not (-0.5 <= ax <= width + 0.5 and bottom - 0.5 <= ay <= 0.5):
                        raise ValueError("IMAGE coordinate outside board envelope")
                k = 2
                while k < len(subpath):
                    tok = subpath[k]
                    k += 1
                    cnt = 0
                    while k < len(subpath) and not isinstance(subpath[k], str):
                        cnt += 1
                        k += 1
                    if tok == "C" and cnt != 6:
                        raise ValueError("Invalid IMAGE cubic Bezier argument count")
        elif kind == "OBJ":
            expected_x = width if row[3] == 4 else 0
            if row[3] not in (3, 4) or row[5:9] != [expected_x, 0, width, -bottom] or row[10] != 0:
                raise ValueError("Misregistered color silkscreen")
            if row[11] not in verified:
                _verify_blob(archive, row[11])
                verified.add(row[11])
        elif kind == "PAD":
            check_point(row[6], row[7])
            if row[4] != 12 or not all(0 < size < math.inf for size in (*row[9][1:3], *row[10][1:3])):
                raise ValueError("Invalid drill pad")
        elif kind == "POLY":
            if row[4] not in layers or not 0 < row[5] < math.inf:
                raise ValueError("Invalid POLY layer or width")
            for point in _points(row[6], row[4] == 11):
                check_point(*point)
        else:
            if row[4] not in layers or row[4] == 11 or not row[7]:
                raise ValueError("Invalid FILL layer or rings")
            slot = row[4] == 12
            if slot and (len(row) != 9 or row[3] != "" or not 0 <= row[5] < math.inf
                         or row[6] != 0 or len(row[7]) != 1):
                raise ValueError("Expected one solid multi-layer slot without a net")
            for index, ring in enumerate(row[7]):
                points = _points(ring, True)
                if slot:
                    cutout = Polygon(points)
                    if "C" in ring or not cutout.is_valid or cutout.area <= 0:
                        raise ValueError("Invalid EPRO slot polygon")
                    if not outer.contains(cutout) or outer.boundary.intersects(cutout):
                        raise ValueError("Cutout must be strictly inside board outline")
                    if any(cutout.intersects(other) for other in cutouts):
                        raise ValueError("Overlapping board cutouts")
                    cutouts.append(cutout)
                values = [value for value in ring if not isinstance(value, str)]
                for horizontal, vertical in zip(values[::2], values[1::2]):
                    check_point(horizontal, vertical)
                area = sum(first[0] * second[1] - second[0] * first[1]
                           for first, second in zip(points, points[1:]))
                if area == 0 or (area > 0) != (index == 0):
                    raise ValueError("Invalid FILL winding")
    # Re-read actual writer coordinates. An IMAGE may have been split,
    # re-anchored on the bottom face or rounded since the in-memory preview.
    errors = []
    profile = Polygon(np.asarray(outer.exterior.coords) * [MM_PER_MIL, -MM_PER_MIL])
    pad_rows = [r for r in rows if r[0] == "PAD"]
    pad_gap_req = MIN_BOARD_GAP
    for layer, key, face in ((1, "top", "正面"), (2, "bottom", "背面")):
        lines = [GoldPolyline(np.asarray(_points(r[6], False)) * [MM_PER_MIL, -MM_PER_MIL],
                              r[5]*MM_PER_MIL)
                 for r in rows if r[0] == "POLY" and r[4] == layer]
        images = [EasyEDAImageSpec(*r[4:8], r[10]) for r in rows if r[0] == "IMAGE" and r[3] == layer]
        edge = image_board_gap(profile, images, layer == 2)
        if edge is not None:
            stats[key + "_image_board_gap_mm"] = round(edge, 6)
            if edge + 1e-9 < board_gap:
                errors.append(f"{face}板框到铜图外框 {edge/MM_PER_MIL:.2f} mil，要求至少 "
                              f"{board_gap/MM_PER_MIL:.2f} mil，请优先使用完整容纳或增大图稿留边")
        distance = minimum_clearance(lines, images, layer == 2)
        if distance is not None:
            stats[key + "_image_line_gap_mm"] = round(distance, 6)
            if distance + 1e-9 < image_line_gap:
                errors.append(f"{face}铜层图片到线条净距不足 {image_line_gap/MM_PER_MIL:g} mil"
                              f"（保守测值 {distance/MM_PER_MIL:.3f} mil）")
        if images:
            artworks = [CopperArtwork(spec, layer == 2) for spec in images]
            if lines:
                min_bbox_line = min(
                    ca.bounds.distance(LineString(
                        np.vstack((ln.points_mm, ln.points_mm[0])) if ln.closed else ln.points_mm
                    )) - ln.width_mm / 2.0
                    for ca in artworks for ln in lines
                )
                stats[key + "_image_line_bbox_gap_mm"] = round(min_bbox_line, 6)
                if min_bbox_line + 1e-9 < image_line_gap:
                    errors.append(f"{face}铜层图片外框到线条净距不足 {image_line_gap/MM_PER_MIL:g} mil"
                                  f"（{min_bbox_line/MM_PER_MIL:.2f} mil）")
            if pad_rows:
                min_pad_gap = float("inf")
                min_drill_gap = float("inf")
                for pad in pad_rows:
                    pt = Point(pad[6] * MM_PER_MIL, -pad[7] * MM_PER_MIL)
                    drill_r = float(pad[9][1]) * MM_PER_MIL / 2.0
                    ring_r = float(pad[10][1]) * MM_PER_MIL / 2.0
                    for ca in artworks:
                        d_center = ca.bounds.distance(pt)
                        min_pad_gap = min(min_pad_gap, d_center - ring_r)
                        min_drill_gap = min(min_drill_gap, d_center - drill_r)
                stats[key + "_image_pad_gap_mm"] = round(min_pad_gap, 6)
                stats[key + "_image_drill_gap_mm"] = round(min_drill_gap, 6)
                if min_pad_gap + 1e-9 < pad_gap_req:
                    errors.append(f"{face}铜层图片到插件焊盘净距不足 {pad_gap_req/MM_PER_MIL:.2f} mil"
                                  f"（{min_pad_gap/MM_PER_MIL:.2f} mil）")
                if min_drill_gap + 1e-9 < pad_gap_req:
                    errors.append(f"{face}铜层图片到钻孔净距不足 {pad_gap_req/MM_PER_MIL:.2f} mil"
                                  f"（{min_drill_gap/MM_PER_MIL:.2f} mil）")
            if len(artworks) > 1:
                min_img_gap = float("inf")
                geoms: list[Any] | None = None
                for i in range(len(artworks)):
                    for j in range(i + 1, len(artworks)):
                        d_gap = artworks[i].bounds.distance(artworks[j].bounds)
                        if d_gap + 1e-9 < image_line_gap:
                            if geoms is None:
                                geoms = [_spec_to_shapely_geometry(s, layer == 2) for s in images]
                            gi, gj = geoms[i], geoms[j]
                            if not gi.is_empty and not gj.is_empty:
                                d_gap = max(d_gap, float(gi.distance(gj)))
                        min_img_gap = min(min_img_gap, d_gap)
                stats[key + "_image_image_gap_mm"] = round(min_img_gap, 6)
                if min_img_gap + 1e-9 < image_line_gap:
                    errors.append(f"{face}同层铜图间距不足 {image_line_gap/MM_PER_MIL:g} mil"
                                  f"（{min_img_gap/MM_PER_MIL:.2f} mil）")
    if errors:
        raise ValueError("；".join(errors))
    # Keep the historical total number of routed contours for callers.
    stats.update(blobs=len(verified), outlines=1 + len(cutouts), slots=len(cutouts))


def validate_epro_bytes(
    epro_bytes: bytes, *, min_spacing_mm: float = MIN_GAP, edge_clearance_mm: float = MIN_BOARD_GAP,
) -> dict[str, Any]:
    """Check a GoldTrace project without invoking the EasyEDA editor."""
    stats: dict[str, Any] = {}
    errors: list[str] = []
    try:
        with ZipFile(BytesIO(epro_bytes)) as archive:
            if len(set(archive.namelist())) != len(archive.infolist()):
                raise ValueError("工程中有重名文件，请重新导出。")
            project = json.loads(archive.read("project.json").decode("utf-8"))
            pcb_id = project["boards"]["Board1"]["pcb"]
            if not re.fullmatch("[0-9a-f]{32}", pcb_id) or pcb_id not in project["pcbs"]:
                raise ValueError("Invalid Board1 PCB reference")
            sch_id = project["boards"]["Board1"]["schematic"]
            sheet, = project["schematics"][sch_id]["sheets"]
            if (not re.fullmatch("[0-9a-f]{32}", sch_id) or sheet["id"] != 1
                    or not re.fullmatch("[0-9a-f]{32}", sheet["uuid"])
                    or sheet["uuid"] != project["config"]["defaultSheet"]
                    or _read_rows(archive, f"SHEET/{sch_id}/1.esch") != list(_SHEET)):
                raise ValueError("Invalid Board1 schematic")
            rows = _read_rows(archive, f"PCB/{pcb_id}.epcb")
            _validate_board(archive, rows, stats, max(MIN_GAP, min_spacing_mm),
                            max(MIN_BOARD_GAP, edge_clearance_mm))
    except (BadZipFile, ZlibError, OSError, ValueError, KeyError, IndexError, TypeError,
            RuntimeError, OverflowError, SyntaxError, Image.DecompressionBombError) as error:
        errors.append(str(error) or type(error).__name__)
    return {"valid": not errors, "errors": errors, "stats": stats}
