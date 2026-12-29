"""Make a little more room between crowded strokes of an imported ink master."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates


_CUTOFF = 218
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class InkPlan:
    """Subpixel tracing constraints in the upright face's millimetres."""
    ease: bool
    protected: tuple[Box, ...] = ()
    focus: tuple[Box, ...] = ()

    def mirror(self, width_mm: float) -> InkPlan:
        def flipped(boxes: tuple[Box, ...]) -> tuple[Box, ...]:
            return tuple((width_mm-r, t, width_mm-l, b) for l, t, r, b in boxes)
        return InkPlan(self.ease, flipped(self.protected), flipped(self.focus))


def make_plan(frame: tuple, dims: tuple[float, float], zones: list[dict], report: dict) -> InkPlan | None:
    if not report["checked"]:
        return None
    x, y, width, height = frame[:4]

    def to_board(rect: list[float]) -> Box:
        left, top, right, bottom = rect
        if len(frame) == 5:
            left, top, right, bottom = 1-bottom, left, 1-top, right
        return ((x + left*width)*dims[0], (y + top*height)*dims[1],
                (x + right*width)*dims[0], (y + bottom*height)*dims[1])

    keep = [to_board(zone["rect"]) for zone in zones if zone["kind"] == "keep"]
    keep.extend(to_board(area["rect"]) for area in report["regions"] if area["kind"] == "restored")
    focus = tuple(to_board(zone["rect"]) for zone in zones if zone["kind"] == "simplify")
    return InkPlan(report["crowded"] > 0, tuple(keep), focus)


def spacing_field(ink: np.ndarray, transform: np.ndarray, plan: InkPlan) -> np.ndarray | None:
    """Reopen subpixel gaps softened by board fitting without cutting a path."""
    if not plan.ease or ink.size > 10_000_000:
        return None
    pitch = math.sqrt(abs(np.linalg.det(transform[:, :2])))
    pressure = _pressure(ink.astype(np.uint8), pitch)
    if not pressure.any():
        return None

    # A single continuous field is sampled by both sides of a closed curve.
    # Thin isolated strokes lack a strong core and receive no offset.
    raw = ink.astype(np.float32)
    core = cv2.dilate(cv2.GaussianBlur(raw, (0, 0), 1.35),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    strength = _ramp(core, .67, .90) * np.sqrt(pressure)
    if plan.protected or plan.focus:
        allowed = np.full(ink.shape, int(not plan.focus), np.uint8)
        inverse = cv2.invertAffineTransform(transform)
        for value, boxes in ((1, plan.focus), (0, plan.protected)):
            for left, top, right, bottom in boxes:
                mm = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
                px = mm @ inverse[:, :2].T + inverse[:, 2]
                cv2.fillConvexPoly(allowed, np.rint(px).astype(np.int32), value)
        strength *= _ramp(cv2.distanceTransform(allowed, cv2.DIST_L2, 5), 1., 4.)
    strength *= min(1.6, .066 / pitch)
    field = cv2.GaussianBlur(raw, (0, 0), 1.)
    return np.stack([cv2.Scharr(field, cv2.CV_32F, i, 1-i, scale=1/32) * strength for i in (1, 0)])


def ease_boundary(points: np.ndarray, field: np.ndarray) -> np.ndarray:
    coords = (points[:, 1]-.5, points[:, 0]-.5)
    offsets = np.column_stack([map_coordinates(axis, coords, order=1, prefilter=False) for axis in field])
    return points + offsets


def _ramp(field: np.ndarray, start: float, stop: float) -> np.ndarray:
    return np.clip((field - start) / (stop - start), 0., 1.)


def _pressure(ink: np.ndarray, pitch: float) -> np.ndarray:
    """Require both high coverage and repeated boundaries at the scale of a PCB detail."""
    # Count horizontal and vertical crossings. A single broad silhouette may
    # cover half the window, but has only one edge and must never be lightened.
    edges = np.zeros_like(ink)
    edges[1:] += ink[1:] ^ ink[:-1]
    edges[:, 1:] += ink[:, 1:] ^ ink[:, :-1]
    height, width = ink.shape
    step = max(1, round(.15 / pitch))
    size = max(1, round(width / step)), max(1, round(height / step))

    def local_mean(source: np.ndarray) -> np.ndarray:
        small = cv2.resize(source.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), .45 / (step * pitch))

    covered = local_mean(ink)
    per_mm = local_mean(edges) * (math.pi / (4 * pitch))
    dense = _ramp(covered, .32, .47) * _ramp(per_mm, 3.45, 4.95)
    return cv2.resize(dense, (width, height), interpolation=cv2.INTER_LINEAR)


def _simple_removals(ink: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Only remove a boundary pixel if both ink and paper remain connected.

    A single contiguous arc on the eight-neighbour ring is connected even
    with four-way adjacency. Both arcs must touch a cardinal neighbour.
    Process independent pixels together so two simultaneous removals cannot
    break a diagonal bridge or join a pupil to the surrounding paper.
    """
    pad = np.pad(ink, 1)
    ys, xs = np.nonzero(candidates)
    phase = 2 * (ys % 2) + xs % 2
    for group in range(4):
        y = ys[phase == group] + 1
        x = xs[phase == group] + 1
        ring = np.stack((
            pad[y - 1, x], pad[y - 1, x + 1], pad[y, x + 1], pad[y + 1, x + 1],
            pad[y + 1, x], pad[y + 1, x - 1], pad[y, x - 1], pad[y - 1, x - 1],
        ))
        neighbours = ring.sum(axis=0)
        transitions = np.count_nonzero(ring != np.roll(ring, 1, axis=0), axis=0)
        safe = (transitions == 2) & (neighbours >= 2) & ~ring[::2].all(axis=0)
        pad[y[safe], x[safe]] = 0
    return ink != pad[1:-1, 1:-1]


def _fit_guard(gray: np.ndarray, proposal: np.ndarray) -> np.ndarray:
    """Protect bridges that become fragile during the later board-fit interpolation."""
    blocked = np.zeros_like(gray)
    # The source and fitted artwork may be half a pixel out of phase in
    # either direction. Check the three non-trivial half-grid samples too.
    for kernel in ((2, 1), (1, 2), (2, 2)):
        source = (cv2.blur(gray, kernel) < _CUTOFF).astype(np.uint8)
        candidates = (source != 0) & (cv2.blur(proposal, kernel) >= _CUTOFF)
        unsafe = candidates & ~_simple_removals(source, candidates)
        # A half-grid sample depends on all the source pixels of its box.
        blocked |= cv2.dilate(unsafe.astype(np.uint8), np.ones(kernel[::-1], np.uint8), anchor=(0, 0))
    clearance = cv2.distanceTransform(1 - blocked, cv2.DIST_L2, 5)
    return _ramp(clearance, .8, 2.)


def _edge_adjustment(gray: np.ndarray, ink: np.ndarray, pressure: np.ndarray, pitch: float) -> np.ndarray:
    """Move the fringe of a grey stroke or one edge pixel of a wide binary band."""
    if not np.any((gray > 0) & (gray < 255)):
        # No fractional adjustment is possible in a one-bit drawing. Require
        # enough pen for a whole-pixel movement on both edges. A thin or
        # isolated binary outline stays byte-for-byte identical.
        depth = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
        core = depth >= max(3.8, 1.5 + .075 / pitch)
        near = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
        return np.where((depth == 1) & (near <= 3.1) & (pressure > .2), 255, gray).astype(np.uint8)

    # Ease the whole antialias ramp. Adjusting only the pixels that cross
    # the limit would let a subsequent resize merge nearby strands again.
    gain = np.rint(110 * pressure)
    lift = np.rint(gain * np.minimum(1., gray.astype(np.float32) / 120.)).astype(np.uint8)
    return cv2.add(gray, lift)


def ease_dense_ink(
    gray: np.ndarray, pitch_mm: float, protected: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Ease overlapping antialias fringes, preserving closed contours and fine lines.

    Input is a dark-on-light, 8-bit Codex master in its own upright frame.
    The reported pixel counts refer to its nominal imported-mask threshold,
    not to a guaranteed minimum copper width after fitting and manufacture.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("线稿应为非空单通道 8 位灰度图。")
    if not math.isfinite(pitch_mm) or pitch_mm <= 0:
        raise ValueError("线稿像素间距应为正数。")
    if protected is not None and protected.shape != gray.shape:
        raise ValueError("保护区需要与线稿尺寸一致。")

    ink = (gray < _CUTOFF).astype(np.uint8)
    before = int(np.count_nonzero(ink))
    result = gray.copy()
    metrics = dict(changed_pixels=0, removed_pixels=0, before_ink=before, after_ink=before,
                   reduction_pct=0., crowded=0)
    if not before or before == gray.size or min(gray.shape) < 5:
        return result, metrics

    pressure = _pressure(ink, pitch_mm)
    # The crop boundary has no complete eight-neighbour ring. Keep every
    # entry point of a clipped stroke and every open paper channel fixed.
    pressure[[0, -1], :] = 0.
    pressure[:, [0, -1]] = 0.
    if protected is not None:
        pressure[np.asarray(protected, dtype=bool)] = 0.
    if not pressure.any():
        return result, metrics
    regions = (pressure > 0).astype(np.uint8)

    # A stroke bordering a wide empty field needs no additional clearance on
    # that side. Taper off towards the ends of a narrow channel.
    room = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5) > .28 / pitch_mm
    distance = cv2.distanceTransform((~room).astype(np.uint8), cv2.DIST_L2, 5)
    pressure *= _ramp(distance * pitch_mm, .31, .43)
    # Near a thin strand the pen covers too little of a small brush to safely
    # take away its fringe. Leave hairline tips and small detached strokes alone.
    sigma = float(np.clip(.068 / pitch_mm, 1.3, 3.))
    support = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), sigma)
    pressure *= _ramp(support, .50, .62)

    # A tight bundle of hairlines can have high coverage as a group. Demand
    # a nearby core inside the individual stroke before reducing its weight.
    radius = max(1.25, .060 / pitch_mm)
    thin = cv2.distanceTransform(ink, cv2.DIST_L2, 5) < radius
    to_core = cv2.distanceTransform(thin.astype(np.uint8), cv2.DIST_L2, 5)
    pressure *= _ramp(radius + 1 - to_core, 0., 1.)
    proposal = _edge_adjustment(gray, ink, pressure, pitch_mm)
    if not np.any((ink != 0) & (proposal >= _CUTOFF)):
        return result, metrics

    safety = _fit_guard(gray, proposal)
    lightened = cv2.add(gray, np.rint((proposal - gray) * safety).astype(np.uint8))
    candidates = (ink != 0) & (lightened >= _CUTOFF)
    removed = _simple_removals(ink, candidates)
    count = int(np.count_nonzero(removed))
    if not count:
        return result, metrics
    blocked = candidates & ~removed
    lightened[blocked] = gray[blocked]
    _, labels = cv2.connectedComponents(regions, connectivity=8)
    metrics.update(
        changed_pixels=int(np.count_nonzero(lightened != gray)), removed_pixels=count,
        after_ink=before - count,
        reduction_pct=round(100 * count / before, 3), crowded=int(np.unique(labels[removed]).size),
    )
    return lightened, metrics
