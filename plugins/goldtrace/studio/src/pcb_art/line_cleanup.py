"""Clean aligned AniLines strokes and apply board-space brush edits before vectorization."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .ai_extractor import _tip_geometry


def _seeded_strokes(gray: np.ndarray, safe: np.ndarray, cutoff: int, pitch: float) -> np.ndarray:
    # Follow faint pixels only when they belong to a definite stroke. Work in place on
    # the native grid: there is no registration warp, rescaling or centerline redraw.
    weak = (gray < min(246, cutoff + 35)) & (safe > 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
    seeds = np.bincount(labels[gray < cutoff], minlength=count)
    spans = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    keep = (seeds >= 2) & (spans >= 0.24) & (stats[:, cv2.CC_STAT_AREA] >= 4)
    keep[0] = False
    return keep[labels]


def _remove_spurs(mask: np.ndarray, pitch: float) -> np.ndarray:
    """Remove short, free-ended branches while preserving junctions and closed loops."""
    skeleton = skeletonize(mask).astype(np.uint8)
    degree = cv2.boxFilter(skeleton, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    junction = (skeleton != 0) & (degree >= 4)
    branches = skeleton & ~junction
    count, labels, stats, _ = cv2.connectedComponentsWithStats(branches, connectivity=8)
    has_tip = np.bincount(labels[degree == 2], minlength=count) > 0
    attached = np.bincount(labels[cv2.dilate(junction.astype(np.uint8), None) > 0], minlength=count) > 0
    span = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    remove = attached & has_tip & (span < 0.34)
    remove[0] = False
    if remove.any():
        trimmed = remove[labels].astype(np.uint8)
        skeleton[trimmed != 0] = 0
        # Suppress only the immediate fringe of a pruned twig. Never thin the trunk.
        fringe = cv2.dilate(trimmed, None) & ~cv2.dilate(skeleton, None)
        mask[fringe != 0] = False
    return skeleton


def _join_facing_tips(mask: np.ndarray, skeleton: np.ndarray, gray: np.ndarray, pitch: float) -> None:
    """Bridge the closest compatible pairs, never crossing a third stroke."""
    degree = cv2.boxFilter(skeleton, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    tips = np.argwhere((skeleton != 0) & (degree == 2))
    pairs = cKDTree(tips).query_pairs(min(12, 0.42 / pitch), output_type="ndarray")
    if not pairs.size:
        return
    padded = np.pad(skeleton, 1)
    sampling = np.array([pitch, pitch])
    tangents = {
        index: _tip_geometry(padded, tuple(tips[index]), sampling)[0]
        for index in np.unique(pairs)
    }
    offsets = tips[pairs[:, 1]] - tips[pairs[:, 0]]
    distances = np.linalg.norm(offsets, axis=1)
    used: set[int] = set()
    for index in np.argsort(distances):
        first, last = pairs[index]
        if first in used or last in used:
            continue
        direction = offsets[index] / distances[index]
        facing = min(tangents[first] @ direction, -tangents[last] @ direction)
        if facing < 0.81 or tangents[first] @ tangents[last] > -0.80:
            continue
        steps = int(np.max(np.abs(offsets[index])))
        segment = np.rint(np.linspace(tips[first], tips[last], steps + 1)).astype(int)
        gaps = np.flatnonzero(~mask[tuple(segment.T)])
        if not gaps.size or gaps[-1] - gaps[0] + 1 != gaps.size:
            continue
        # A completely white gap needs short range and stronger tangent agreement.
        missing_mm = gaps.size * distances[index] * pitch / steps
        if missing_mm > 0.32:
            continue
        if (missing_mm > 0.18 or facing < 0.91) and gray[tuple(segment[gaps].T)].mean() > 242:
            continue
        if gaps.size > 2:
            interior = segment[gaps[1:-1]]
            if any(mask[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any() for y, x in interior):
                continue
        mask[tuple(segment.T)] = True
        used.update((first, last))


def _connect_diagonals(mask: np.ndarray, gray: np.ndarray, safe: np.ndarray) -> None:
    """VTracer can split corner-only contacts into many tiny independent paths.

    In each checkerboard 2×2, add only the darker of the two available neighbors.
    This makes the stroke edge-connected without a blanket dilation.
    """
    top_left, top_right = mask[:-1, :-1], mask[:-1, 1:]
    bottom_left, bottom_right = mask[1:, :-1], mask[1:, 1:]
    rows, cols = np.nonzero(
        (top_left != top_right) & (top_left == bottom_right) & (top_right == bottom_left)
    )
    top_x = cols + top_left[rows, cols]
    bottom_x = cols + bottom_left[rows, cols]
    use_top = (gray[rows, top_x] <= gray[rows + 1, bottom_x]) | (safe[rows + 1, bottom_x] == 0)
    use_top &= safe[rows, top_x] > 0
    mask[rows + ~use_top, np.where(use_top, top_x, bottom_x)] = True


def _remove_pinholes(mask: np.ndarray, pitch: float) -> None:
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    span = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    tiny = (span < 0.24) & (stats[:, cv2.CC_STAT_AREA] * pitch**2 < 0.018)
    tiny[0] = False
    tiny[labels[[0, -1], :]] = False
    tiny[labels[:, [0, -1]]] = False
    mask[tiny[labels]] = True


def _remove_background_flecks(
    strokes: np.ndarray, subject: np.ndarray, pitch: float, strength: float,
) -> np.ndarray:
    """Only remove whole short, disconnected marks away from the figure."""
    height, width = strokes.shape
    inside = cv2.resize(subject.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
    distance = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 3)
    near = np.bincount(labels[distance * pitch < 1.15], minlength=count)
    length = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    keep = (near > 0) | (length >= 15 * strength)
    keep[0] = False
    filtered = keep[labels]
    if filtered.sum() >= .55 * strokes.sum():
        return filtered

    # A busy illustration may give the segmenter only a prop. In that case
    # preserve details near long contours across the whole drawing.
    if count < strokes.size * .00015:
        return strokes
    anchors = length >= 6.
    anchors[0] = False
    if not anchors.any():
        return strokes
    distance = cv2.distanceTransform((~anchors[labels]).astype(np.uint8), cv2.DIST_L2, 3)
    nearby = np.bincount(labels[distance * pitch < .8], minlength=count)
    keep = (nearby > 0) | (length >= 4.5 * strength)
    keep[0] = False
    fallback = keep[labels]
    return fallback if fallback.sum() >= .70 * strokes.sum() else strokes


def _enclosed_details(mask: np.ndarray, gray: np.ndarray, labels: np.ndarray, pitch: float,
                      spans: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Protect dark marks inside large enclosed outlines even if subject segmentation misses them."""
    # Bridge narrow breaks for the enclosure test only. Do not expand the printed strokes.
    radius = max(1, min(4, round(.06 / pitch)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    support = cv2.dilate(mask.astype(np.uint8), kernel)
    contours, hierarchy = cv2.findContours(support, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    inside = np.zeros_like(support)
    for index, contour in enumerate(contours):
        if hierarchy[0, index, 3] >= 0 and cv2.contourArea(contour) * pitch**2 >= 4.:
            cv2.drawContours(inside, contours, index, 1, cv2.FILLED)
    # Marks such as a mouth are narrow islands surrounded by the enclosed space.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 5,) * 2)
    dark = (gray < 65) & (cv2.dilate(inside, kernel) > 0)
    seeds = np.bincount(labels[dark], minlength=len(spans))
    detail = (seeds >= 3) & (spans >= .25) & (areas >= .025)
    detail[0] = False
    return detail[labels]


def clean_local_lineart(gray: np.ndarray, safe: np.ndarray, cutoff: int, pitch: float,
                        *, subject: np.ndarray | None = None, declutter: float = 0.) -> np.ndarray:
    """Clean small disconnected marks in physical units without thickening every stroke."""
    mask = _seeded_strokes(gray, safe, cutoff, pitch)
    if not mask.any():
        return mask
    skeleton = _remove_spurs(mask, pitch)
    _join_facing_tips(mask, skeleton, gray, pitch)
    _connect_diagonals(mask, gray, safe)
    _remove_pinholes(mask, pitch)
    mask &= safe > 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    spans = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    areas = stats[:, cv2.CC_STAT_AREA] * pitch**2
    # Keep fine, long marks and intentional compact dots. Discard tiny isolated hatching.
    keep = ((spans >= 0.90) & (areas >= 0.020)) | (areas >= 0.145)
    keep[0] = False
    details = _enclosed_details(mask, gray, labels, pitch, spans, areas)
    ink = keep[labels]
    del labels
    if declutter > 0:
        if subject is not None:
            ink = _remove_background_flecks(ink, subject, pitch, declutter)
        ink = simplify_ink(ink, pitch, declutter)
    ink |= details
    close_ink_slits(ink, safe, pitch)
    return ink


def simplify_ink(mask: np.ndarray, pitch: float, strength: float) -> np.ndarray:
    """Suppress isolated hatching and sub-resolution pinholes without thinning the main stroke."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    spans = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    areas = stats[:, cv2.CC_STAT_AREA] * pitch**2
    keep = (spans >= strength * 1.25) | (areas >= strength * 0.16)
    keep[0] = False
    result = keep[labels]
    del labels
    _remove_pinholes(result, pitch / max(strength, 0.01))
    return result


def close_ink_slits(ink: np.ndarray, safe: np.ndarray, pitch: float) -> None:
    """Seal tiny enclosed voids inside predicted strokes, never open spaces between strands."""
    if pitch > .08:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=8)
    span = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * pitch
    small = (span < 1.7) & (stats[:, cv2.CC_STAT_AREA] * pitch**2 < .15)
    small[0] = False
    small[labels[[0, -1], :]] = False
    small[labels[:, [0, -1]]] = False
    for index in np.flatnonzero(small):
        x, y, width, height, _ = stats[index]
        box = np.s_[y - 1:y + height + 1, x - 1:x + width + 1]
        void = labels[box] == index
        if np.any(safe[box][void] == 0):
            continue
        radius = cv2.distanceTransform(void.astype(np.uint8), cv2.DIST_L2, 5).max()
        if radius * pitch <= .08:
            ink[box][void] = True


def apply_board_edits(
    ink: np.ndarray,
    edits: np.ndarray,
    source_to_mm: np.ndarray,
    board_width_mm: float,
    board_height_mm: float,
) -> None:
    """Map the upright outside-view canvas onto the source grid, accounting for pixel centers."""
    if edits.ndim != 2 or not edits.size or edits.dtype != np.uint8:
        raise ValueError("编辑蒙版必须是单通道 8 位灰度图。")
    height, width = edits.shape
    mapping = source_to_mm.astype(np.float64, copy=True)
    mapping[0] *= width / board_width_mm
    mapping[1] *= height / board_height_mm
    mapping[:, 2] += 0.5 * mapping[:, :2].sum(axis=1) - 0.5
    aligned = cv2.warpAffine(
        edits, mapping, (ink.shape[1], ink.shape[0]),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=128,
    )
    ink[aligned < 64] = True
    ink[aligned >= 192] = False
