"""Place the original closed ink contours over the print without redrawing them.

The colour image supplies only a smooth displacement field. It is never traced.
Work in the upright board frame on either face. Keep the same path ordering,
holes, winding and component membership as the other fabrication processes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .models import BoardGeometry, ProcessConfig
from .ink_spacing import InkPlan

if TYPE_CHECKING:
    from .vector_image import EasyEDAImageSpec


Pins = tuple[tuple[float, float, float, float], ...]


def board_pins(pins: Pins, frame: tuple[float, ...], board: BoardGeometry) -> Pins:
    """Project the user's original-image landmarks into upright millimetres."""
    x, y, w, h = frame[:4]
    width, height = w * board.width_mm, h * board.height_mm
    result = []
    for u, v, s, t in pins:
        if len(frame) == 5:
            u, v, s, t = 1 - v, u, 1 - t, s
        start_x, start_y = x * board.width_mm + u * width, y * board.height_mm + v * height
        dx, dy = (s - u) * width, (t - v) * height
        if np.hypot(dx, dy) > .05001 * max(width, height):
            raise ValueError("单次微调不能超过原图长边的 5%，请分次拖动。")
        result.append((start_x, start_y, start_x + dx, start_y + dy))
    return tuple(result)


@dataclass(frozen=True)
class Registration:
    width_mm: float
    strength: float
    pins: Pins = ()


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _tensor(image: np.ndarray) -> np.ndarray:
    """Energy and axial direction (cos 2θ, sin 2θ), independent of contrast sign."""
    gx = cv2.Scharr(image, cv2.CV_32F, 1, 0, scale=1 / 32)
    gy = cv2.Scharr(image, cv2.CV_32F, 0, 1, scale=1 / 32)
    parts = (gx * gx + gy * gy, gx * gx - gy * gy, 2 * gx * gy)
    if gx.ndim == 3:
        parts = tuple(part.sum(axis=2) for part in parts)
    return np.dstack(parts)


def _features(source: np.ndarray, ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # A value change and a colour boundary are equally useful. Cap specular
    # highlights so they cannot dominate every weaker stroke in a neighbourhood.
    art = _tensor(_blur(cv2.cvtColor(source, cv2.COLOR_RGB2LAB).astype(np.float32), .96))
    contrast = np.sqrt(art[:, :, :1])
    normal = max(4., float(np.percentile(contrast[::3, ::3], 94)))
    weight = np.clip((contrast - 1.5) / normal, 0., 1.)
    target = weight * art / np.maximum(art[:, :, :1], 1e-4)
    strokes = _blur(_tensor(_blur(ink, .95)), 1.6)
    drawing = ink[:, :, None] * strokes / np.maximum(strokes[:, :, :1], 1e-7)
    return drawing, target


def _bounded_grid(flow: np.ndarray, stride: int, slope: float) -> np.ndarray:
    """Constrain the change between adjacent nodes, including across blank areas.

    Interpolating nodes whose horizontal and vertical differences are both
    below 1/sqrt(2) of their pitch keeps the map from folding over itself.
    """
    height, width = flow.shape[:2]
    nodes = flow[::stride, ::stride].copy() / stride
    peak = 0.
    for _ in range(48):
        correction = np.zeros_like(nodes)
        peak = 0.
        for axis in (0, 1):
            grid = nodes.swapaxes(0, axis)
            if len(grid) < 2:
                continue
            diff = grid[1:] - grid[:-1]
            norm = np.hypot(diff[..., 0], diff[..., 1])
            peak = max(peak, float(norm.max()))
            excess = diff * np.maximum(0., 1 - slope / np.maximum(norm, 1e-6))[..., None]
            change = correction.swapaxes(0, axis)
            change[1:] -= excess
            change[:-1] += excess
        if peak < slope + .002:
            break
        nodes += .24 * correction
    if peak > slope + .002:
        nodes *= slope / peak
    grid = np.indices((height, width), dtype=np.float32) / stride
    field = cv2.remap(nodes * stride, grid[1], grid[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _blur(field, stride * .42)


def _fit_level(drawing: np.ndarray, target: np.ndarray, previous: np.ndarray | None,
               scale: float, radius: int, iterations: int, sigma: float) -> np.ndarray:
    """Move neighbouring ink together along matching normals at one resolution."""
    height, width = drawing.shape[:2]
    size = max(1, round(width / scale)), max(1, round(height / scale))
    ratios = np.asarray((width, height), np.float32) / np.asarray(size, np.float32)
    guide = cv2.resize(drawing, size, interpolation=cv2.INTER_AREA)
    art = _blur(cv2.resize(target, size, interpolation=cv2.INTER_AREA), sigma)
    gx = cv2.Scharr(art, cv2.CV_32F, 1, 0, scale=sigma**2 / 32)
    gy = cv2.Scharr(art, cv2.CV_32F, 0, 1, scale=sigma**2 / 32)
    yy, xx = np.indices(guide.shape[:2], dtype=np.float32)
    grid = np.dstack((xx, yy))
    flow = np.zeros_like(grid) if previous is None else cv2.resize(previous, size) / ratios
    energy, cosine, sine = cv2.split(guide)
    normal_x = .5 * (energy + cosine)
    normal_y = .5 * (energy - cosine)
    normal_xy = .5 * sine

    def average(values: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(values, -1, (radius * 2 + 1,) * 2)

    def overlap(values: np.ndarray, at: np.ndarray) -> np.ndarray:
        samples = cv2.remap(values, at, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return (samples * guide).sum(axis=2)

    for _ in range(iterations):
        pos = grid + flow
        confidence = np.maximum(0., overlap(art, pos)) / np.maximum(energy, .001)
        # Damped 2x2 normal equations. Without supporting edges they shrink
        # a tentative shift towards zero, never remove the underlying stroke.
        a = average(confidence * normal_x) + .012
        b = average(confidence * normal_xy)
        c = average(confidence * normal_y) + .012
        u = average(overlap(gx, pos)) - .00012 * flow[..., 0]
        v = average(overlap(gy, pos)) - .00012 * flow[..., 1]
        det = np.maximum(a * c - b * b, 1e-7)
        delta = np.dstack(((c * u - b * v) / det, (a * v - b * u) / det))
        speed = np.hypot(delta[..., 0], delta[..., 1])
        delta /= np.maximum(1., speed / (.76 * sigma))[..., None]
        flow = _blur(flow + _blur(delta, radius * .68), radius * .32)
    # Only the ink has correspondences. Averaging in the zeros on either
    # side of a fine stroke makes its centre lag and compresses its edges.
    support = _blur(energy, radius * .22)
    weight = _blur(support, radius * 1.72)
    flow = _blur(flow * support[..., None], radius * 1.72) / np.maximum(weight[..., None], .003)
    return _bounded_grid(flow, radius, .235) * ratios


def _local_shifts(art: np.ndarray, guide: np.ndarray, strength: float) -> np.ndarray:
    """A bounded multiscale registration, with no generated or deleted strokes."""
    height, width = guide.shape
    drawing, target = _features(art, guide)
    if not target.any() or not drawing.any() or min(height, width) < 12:
        return np.zeros((height, width, 2), np.float32)
    coarse = _fit_level(drawing, target, None, 3., 4, 9, 1.75)
    fine = _fit_level(drawing, target, coarse, 1.35, 5, 8, 1.1)
    # Avoid waviness along straight decorative elements and hair sweeps.
    # Stronger settings allow more local variation, but never extrapolate.
    flow = _blur(cv2.resize(fine, (width, height)), 8.5 - 6.5 * strength)
    # At 50% use the measured shift. Lower settings ease back to the master.
    # At higher settings relax the range, never extrapolate past the target.
    limit = max(2., min(10. + strength * 8., max(height, width) * (.01 + .018 * strength)))
    length = np.hypot(flow[..., 0], flow[..., 1])
    flow *= np.minimum(min(1., 2 * strength), limit / np.maximum(length, .001))[..., None]
    return flow


def _grid_image(image: np.ndarray, transform: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Sample a mask or a print on the common board grid using pixel centres."""
    matrix = transform.copy()
    ratio = np.sqrt(abs(np.linalg.det(matrix[:, :2])))
    if ratio < .95:
        h, w = image.shape[:2]
        new_size = max(1, round(w * ratio)), max(1, round(h * ratio))
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        matrix[:, :2] *= np.asarray([w, h]) / new_size
    matrix[:, 2] += .5 * (matrix[:, 0] + matrix[:, 1]) - .5
    return cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _apply_pins(flow: np.ndarray, pitch: np.ndarray, pins: Pins) -> None:
    """Apply each drag in its own outside view, protecting against repeated pinches."""
    if not pins:
        return
    h, w = flow.shape[:2]
    for x, y, end_x, end_y in pins:
        delta = np.array([end_x - x, end_y - y])
        length = np.linalg.norm(delta)
        if length < 1e-6:
            continue
        # The peak slope of a Gaussian is exp(-.5) / radius. Work only on
        # the small affected area, but include previous movements in its bounds.
        radius = max(1.15, length * 1.25)
        position = np.array([x, y]) / pitch
        margin = 4.8 * radius / pitch + np.max(np.abs(flow), axis=(0, 1)) + 2
        left, top = np.maximum(np.floor(position - margin).astype(int), 0)
        right, bottom = np.minimum(np.ceil(position + margin).astype(int), (w, h))
        if right <= left or bottom <= top:
            continue
        region = flow[top:bottom, left:right]
        yy, xx = np.indices(region.shape[:2], dtype=np.float32)
        dx = (xx + int(left) + .5 + region[..., 0]) * np.float32(pitch[0]) - float(x)
        dy = (yy + int(top) + .5 + region[..., 1]) * np.float32(pitch[1]) - float(y)
        influence = np.exp((dx * dx + dy * dy) / (-2 * float(radius)**2))
        change = influence[..., None] * (delta / pitch).astype(np.float32)
        # Only overlapping, opposing drags can accumulate high distortion.
        # Ease the last drag if it would squash existing ink to a hairline.
        # For J = I + grad(flow), these sums and differences give twice
        # its maximum and signed minimum stretch along perpendicular axes.
        for _ in range(7):
            candidate = (region + change).astype(np.float32, copy=False)
            gx = cv2.Sobel(candidate, cv2.CV_32F, 1, 0, scale=1/8)
            gy = cv2.Sobel(candidate, cv2.CV_32F, 0, 1, scale=1/8)
            trace = np.hypot(2 + gx[..., 0] + gy[..., 1], gx[..., 1] - gy[..., 0])
            shear = np.hypot(gx[..., 0] - gy[..., 1], gx[..., 1] + gy[..., 0])
            if (trace - shear).min() >= .76 and (trace + shear).max() <= 4.8:
                region[:] = candidate
                break
            change *= .5


def _sample(field: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    coords = (pixels[..., 1], pixels[..., 0])
    return np.stack([map_coordinates(layer, coords, order=1, mode="nearest", prefilter=False)
                     for layer in cv2.split(field)], axis=-1)


@dataclass
class InkWarp:
    """A forward map in board millimetres. Only the master ink is transformed."""

    flow_mm: np.ndarray
    pitch: np.ndarray
    nib_mm: np.ndarray | None
    nib_pitch: np.ndarray

    def adjust(self, points: np.ndarray) -> np.ndarray:
        shift = _sample(self.flow_mm, points / self.pitch - .5)
        if self.nib_mm is not None:
            shift += _sample(self.nib_mm, points / self.nib_pitch - .5)
        return points + shift

    def apply_edits(self, ink: np.ndarray, edits: np.ndarray, transform: np.ndarray,
                    board: BoardGeometry) -> None:
        """Look up paint at the final stroke location, not its old location."""
        if edits.ndim != 2 or not edits.size or edits.dtype != np.uint8:
            raise ValueError("编辑蒙版必须是单通道 8 位灰度图。")
        scale = np.array([edits.shape[1] / board.width_mm, edits.shape[0] / board.height_mm])
        height, width = ink.shape
        # Bound memory for large externally supplied ink masters.
        for first in range(0, height, 192):
            part = ink[first:first + 192]
            yy, xx = np.indices(part.shape, dtype=np.float32)
            xy = np.dstack((xx + .5, yy + first + .5))
            positions = xy @ transform[:, :2].T + transform[:, 2]
            positions += _sample(self.flow_mm, positions / self.pitch - .5)
            source = (positions * scale - .5).astype(np.float32)
            values = cv2.remap(edits, source, None, cv2.INTER_NEAREST, borderValue=128)
            part[values < 64] = True
            part[values >= 192] = False

    def transform_paths(self, paths: list[dict], mil_per_mm: float) -> list[dict]:
        """Map whole Béziers. Preserve the joins, winding and holes of every path."""
        if not paths or (not self.flow_mm.any() and self.nib_mm is None):
            return paths
        segments = []
        ends = []
        for path in paths:
            start = path["start"]
            for segment in path["segs"]:
                end = segment[-1]
                if segment[0] == "C":
                    segments.append((start, *segment[1:]))
                else:
                    # Elevate a straight segment to a cubic before bending it.
                    segments.append(np.linspace(start, end, 4))
                start = end
            ends.append(len(segments))
        conversion = np.array((mil_per_mm, -mil_per_mm))
        controls = np.asarray(segments, np.float64) / conversion
        lengths = np.linalg.norm(np.diff(controls, axis=1), axis=-1).sum(axis=1)
        # Curve samples, rather than their off-curve handles, follow the
        # displacement. Only long spans need to be subdivided.
        counts = np.maximum(1, np.ceil(lengths / .68).astype(np.int32))
        offsets = counts.cumsum()
        indices = np.repeat(np.arange(len(counts)), counts)
        starts = np.arange(len(indices)) - np.repeat(offsets - counts, counts)
        fractions = np.arange(4) / 3
        t = (starts[:, None] + fractions) / counts[indices, None]
        basis = np.stack(((1 - t)**3, 3 * t * (1 - t)**2, 3 * t**2 * (1 - t), t**3), axis=-1)
        samples = basis @ controls[indices]
        mapped = self.adjust(samples)
        # Inverse Bernstein matrix at 0, 1/3, 2/3, 1. Endpoints are exact.
        inverse = np.array([[1, 0, 0, 0], [-5/6, 3, -3/2, 1/3],
                            [1/3, -3/2, 3, -5/6], [0, 0, 0, 1]])
        curves = ((inverse @ mapped) * conversion).tolist()
        result = []
        first = 0
        for end in ends:
            last = offsets[end - 1]
            pieces = curves[first:last]
            result.append({"start": pieces[0][0], "segs": [("C", b, c, d) for _, b, c, d in pieces]})
            first = last
        return result


def _nib(ink: np.ndarray, transform: np.ndarray, board: BoardGeometry,
         width: float, safe: np.ndarray, edits: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray]:
    """Gently adjust stroke weight while retaining the artist's thin and thick strokes.

    A smoothed ink normal fades at tips and between close, opposing edges.
    There is no erosion, skeleton redraw or polygon union to cut a stroke or
    seal the holes in an eye. The control is a reference, not a DRC guarantee.
    """
    dims = np.array([board.width_mm, board.height_mm])
    # 0.14 was the default in saved projects. Its neutral position leaves
    # every nib alone. Estimating a global pen from filled eyes and junctions
    # would thin the most fragile hairlines even without touching the slider.
    shift = np.clip((width - .14) * .5, -.005, .08)
    if abs(shift) < .001:
        return None, dims
    ppm = min(36., 2720 / max(dims))
    size = tuple(np.maximum(1, np.rint(dims * ppm)).astype(int))
    pitch = dims / size
    matrix = transform / pitch[:, None]
    mask = _grid_image(ink.astype(np.float32), matrix, size)
    sigma = max(.055, abs(shift) * 1.25, .85 / ppm)
    blurred = _blur(mask, sigma * ppm)
    gain = -shift * sigma * ppm * np.sqrt(2 * np.pi) / 32
    normal = np.dstack([cv2.Scharr(blurred, cv2.CV_32F, i, 1 - i, scale=gain) for i in (1, 0)])
    normal /= np.maximum(1., np.hypot(normal[..., 0], normal[..., 1]) / abs(shift))[..., None]
    # Never change a brush stroke or push an edge through a keepout.
    allowed = cv2.resize(safe, size, interpolation=cv2.INTER_NEAREST)
    if edits is not None:
        marks = ((edits < 64) | (edits >= 192)).astype(np.uint8)
        allowed[cv2.resize(marks, size, interpolation=cv2.INTER_NEAREST) != 0] = 0
    clearance = cv2.distanceTransform(allowed, cv2.DIST_L2, 3) / ppm
    normal *= np.clip((clearance - .08) / .25, 0., 1.)[..., None]
    return normal, pitch


def make_warp(ink: np.ndarray, source: np.ndarray, source_to_mm: np.ndarray,
              art_to_mm: np.ndarray, safe_mask: np.ndarray, board: BoardGeometry,
              settings: Registration, edits: np.ndarray | None) -> InkWarp:
    """Make a screen-resolution-independent map shared by the proof and export."""
    dims = np.array([board.width_mm, board.height_mm])
    ppm = min(16., 1360 / max(dims))
    size = tuple(np.maximum(1, np.rint(dims * ppm)).astype(int))
    pitch = dims / size
    guide = _grid_image(ink.astype(np.float32), source_to_mm / pitch[:, None], size)
    art = _grid_image(source, art_to_mm[:2] / pitch[:, None], size)
    flow = _local_shifts(art, guide, settings.strength)
    _apply_pins(flow, pitch, settings.pins)
    safe = _grid_image(safe_mask, source_to_mm / pitch[:, None], size)
    safe = np.where(safe == 255, 1, 0).astype(np.uint8)
    safe[[0, -1]] = 0
    safe[:, [0, -1]] = 0
    clearance = cv2.distanceTransform(safe, cv2.DIST_L2, 5)
    limit = .42 * np.maximum(0., clearance - 2.)
    motion = np.hypot(flow[..., 0], flow[..., 1])
    flow *= np.minimum(1., limit / np.maximum(motion, .001))[..., None]
    nib, nib_pitch = _nib(ink, source_to_mm, board, settings.width_mm, safe, edits)
    return InkWarp(flow * pitch, pitch, nib, nib_pitch)


def registered_gold_image(
    artwork: np.ndarray, drawing: np.ndarray, board: BoardGeometry, config: ProcessConfig,
    side: Literal["top", "bottom"], polarity: str, edits: np.ndarray | None,
    *, pins: Pins = (), local_lineart: bool = False, plan: InkPlan | None = None,
    use_esrgan: bool = True,
) -> tuple[EasyEDAImageSpec | None, np.ndarray, np.ndarray, str]:
    """Run the ordinary master tracer once, with optional local registration."""
    from .vector_image import build_ultrafine_lineart_native_image

    settings = Registration(
        width_mm=max(config.min_copper_width_mm, getattr(config, f"{side}_color_line_width_mm")),
        strength=getattr(config, f"{side}_color_line_density"),
        pins=pins,
    )
    return build_ultrafine_lineart_native_image(
        drawing, artwork, board, mirror_x=side == "bottom", polarity=polarity,
        use_esrgan=use_esrgan,
        local_lineart=local_lineart, line_threshold=getattr(config, f"{side}_gold_mask_threshold"),
        edit_mask=edits, declutter=getattr(config, f"{side}_gold_mask_declutter"),
        margin_mm=max(.32, config.edge_clearance_mm), registration=settings,
        plan=plan,
    )
