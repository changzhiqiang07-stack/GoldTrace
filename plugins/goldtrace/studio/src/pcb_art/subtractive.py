"""Board-space material overrides and restrained two-tone artwork for ordinary PCB inks."""

from __future__ import annotations

import cv2
import numpy as np


def line_cutouts(
    line_edits: np.ndarray | None, materials: np.ndarray | None, with_enig: bool, width_mm: float,
    *, white_drawing: bool = False,
) -> np.ndarray | None:
    """Remove covered strokes on their original tracing grid, without resampling the strokes."""
    if materials is None:
        return line_edits
    if (materials.dtype != np.uint8 or materials.ndim != 2 or not materials.size
            or max(materials.shape) > 2048 or not np.isin(materials, (0, 10, 11, 20, 21, 30, 31, 40)).all()):
        raise ValueError("材料图层尺寸或编码不正确。")
    # An odd material code changes the ground underneath the original drawing.
    # Leave the vector source entirely untouched when every edit is a tint.
    remove = (materials > 0) & (materials % 10 == 0)
    if not remove.any():
        return line_edits
    # Explicit patterns are independently traced on the native edit canvas. Never shrink
    # them to the density of the AI prediction, which can be much lower than the board.
    if with_enig:
        radius = max(1, round(.20 * materials.shape[1] / width_mm))
        opposing = (materials == (40 if white_drawing else 30)).astype(np.uint8)
        remove |= cv2.dilate(opposing, np.ones((2 * radius + 1,) * 2, np.uint8)) != 0
    if line_edits is None:
        result = np.full(materials.shape, 128, dtype=np.uint8)
    else:
        shape = max((line_edits.shape, materials.shape), key=max)
        result = cv2.resize(line_edits, shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
        remove = cv2.resize(remove.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT) != 0
    result[remove] = 255
    return result


def _open_contour_fill(
    hint: np.ndarray, strokes: np.ndarray, ground: np.ndarray, px_per_mm: float,
) -> np.ndarray:
    """Recover unclosed shapes while keeping isolated marks out of the outer contour."""
    # The model is reliable inside the figure. At the edge, prefer long strokes
    # over small reflections. Scale down for small charms and narrow profiles.
    inset = max(1., min(1.5 * px_per_mm, .05 * min(hint.shape)))
    interior = cv2.distanceTransform(hint.astype(np.uint8), cv2.DIST_L2, 5) > inset
    if not interior.any():
        return ground
    _, labels, stats, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
    spans = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    substantial = spans >= 2 * inset
    substantial[0] = False
    anchors = interior | (ground & substantial[labels])
    # A circular closing joins the figure to nearby outlines. Distance maps
    # avoid a large convolution on the 1000 px material grid. Restrict this
    # repair to the original silhouette, preserving already closed cells.
    reach = 1.9 * inset
    grown = cv2.distanceTransform((~anchors).astype(np.uint8), cv2.DIST_L2, 5) < reach
    hull = cv2.distanceTransform(grown.astype(np.uint8), cv2.DIST_L2, 5) > reach - .5
    return ground | (hint & hull)


def unified_subject(
    art: np.ndarray, lines: np.ndarray, safe: np.ndarray, px_per_mm: float,
    source_hint: np.ndarray | None = None, *, infer_subject: bool = True,
) -> np.ndarray:
    """Snap a subject estimate to complete cells bounded by the original linework."""
    from .semantic_select import subject_mask

    if not lines.any():
        return np.zeros_like(safe)
    radius = max(1, round(.16 * px_per_mm))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    # Close only small breaks for flood filling. Padding keeps the background
    # connected around hair or clothing cropped at the board edges.
    inset = radius + 1
    wall = cv2.morphologyEx(np.pad(lines.astype(np.uint8), inset), cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - wall, connectivity=4)
    outside = labels[0, 0]
    labels = labels[inset:-inset, inset:-inset]
    hint = source_hint
    if hint is None and infer_subject:
        hint = subject_mask(art, lines)
    enclosed = (labels != 0) & (labels != outside)
    if hint is None:
        return (enclosed | (labels == 0)) & safe

    # The model chooses which object to fill. Only the linework decides the
    # edge of each cell. Bright reflections cannot split a garment or face.
    hits = np.bincount(labels[hint], minlength=count)
    keep = hits > .40 * stats[:, cv2.CC_STAT_AREA]
    keep[0] = keep[outside] = False
    filled = keep[labels]
    if np.count_nonzero(filled) < .16 * np.count_nonzero(enclosed):
        filled = enclosed
    # Include line interiors in the underprint, preventing a dark blue trench
    # beside each thin gold stroke. Copper openings still use the exact paths.
    nearby = cv2.dilate((filled | hint).astype(np.uint8), kernel, iterations=2) > 0
    ground = filled | ((labels == 0) & nearby)
    if source_hint is not None and np.count_nonzero(ground & hint) < .78 * hint.sum():
        ground = _open_contour_fill(hint, lines, ground, px_per_mm)
    return ground & safe


def color_regions(
    art: np.ndarray, luminance: np.ndarray, subject: np.ndarray, lines: np.ndarray,
    px_per_mm: float, fill_level: float, inverted: bool, with_enig: bool,
    *, white_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose one material per enclosed paint region, including across reflections."""
    def kernel(mm: float) -> np.ndarray:
        radius = max(1, round(mm * px_per_mm))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

    # A screen-only face needs a wider strip of contrasting mask on both
    # sides of an ink stroke. Otherwise an eyebrow vanishes into its fill.
    clearance = kernel(.13 if with_enig and not white_mask else .24)
    wall = cv2.dilate(lines.astype(np.uint8), clearance)
    interior = subject & (wall == 0)
    # Round the tips and seal narrow leaks between adjacent strands. The
    # actual drawing stays unaltered, including all fine internal details.
    cells = cv2.morphologyEx(interior.astype(np.uint8), cv2.MORPH_OPEN, kernel(.24))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cells, connectivity=4)
    empty = np.zeros_like(subject)
    if count == 1:
        return (empty if white_mask else subject.copy()), empty, empty

    # Weight the inside of a shape more than its outline. A gently varying
    # shadow or a sharp specular spot cannot divide a single closed region.
    weights = cv2.distanceTransform(cells, cv2.DIST_L2, 5)
    np.minimum(weights, max(1., .55 * px_per_mm), out=weights)
    active = cells != 0
    idx = labels[active]
    mass = np.bincount(idx, weights[active], minlength=count).clip(min=1)

    def average(pixels: np.ndarray) -> np.ndarray:
        return np.bincount(idx, weights[active] * pixels[active], minlength=count) / mass

    light = luminance[active]
    lo, hi = np.percentile(light, (4, 96))
    values = average(luminance)
    # Limit a small patch of glare or deep shadow to one local lightness
    # step. Otherwise it can move a whole midtone panel across a threshold.
    delta = np.clip(light - values[idx], -22., 22.)
    values += np.bincount(idx, weights[active] * delta, minlength=count) / mass
    # Partial contrast normalization keeps an already bright or dark
    # drawing recognizable. The slider moves the threshold, never a quota.
    if hi - lo > 32:
        values = .65 * np.clip((values - lo) / (hi - lo), 0, 1) + .35 * values / 255
    else:
        values /= 255
    if inverted or white_mask:
        values = 1 - values
    area = stats[:, cv2.CC_STAT_AREA] / px_per_mm**2
    threshold = max(.26, .76 - .80 * fill_level) + (0 if with_enig else .09)
    if white_mask:
        # Let the white substrate carry the light and midtones. Large fields
        # need a deeper shadow to earn solid black than a small ornament.
        threshold = .94 - .46 * fill_level + np.minimum(.12, area / 420)
    ink = (values >= threshold) & (area >= (.45 if with_enig else .95)) & (fill_level > 0)
    ink[0] = False

    # A bounded, saturated yellow ornament may take the finish of the
    # drawing. Pale skin, broad planes and OSP keep their ordinary materials.
    metal = np.zeros(count, bool)
    if with_enig and fill_level > 0:
        r, g, b = [average(channel) for channel in cv2.split(art)]
        if white_mask:
            # With all linework in ink, a whole warm plane can take the
            # finish. Exclude skin tones and nearly neutral pale highlights.
            gold = (r >= 135) & (r >= g) & (g - b >= 29) & (r - g < 1.15 * (g - b))
            bronze = (r >= 110) & (r - b >= 85) & (b < .31 * r) & (g - b >= 18) & (r - g < 4 * (g - b))
            metal = (gold | bronze) & (area >= 1.1)
        else:
            metal = (r >= 155) & (r >= g) & (g - b >= 44) & (r - g < .85 * (g - b))
            metal &= (area >= .6) & (area <= 7.5)
        metal[0] = False
    if white_mask:
        return empty, (ink & ~metal)[labels], metal[labels]

    # Continue covered copper under ink to avoid leaving a narrow copper
    # sliver around every print region. Extend dark cells to meet their edges.
    dark = (values < .26) & (area >= 1.)
    dark[0] = False
    shadow = cv2.dilate(dark[labels].astype(np.uint8), clearance)
    return subject & (shadow == 0), (ink & ~metal)[labels], metal[labels]


def tonal_regions(
    luminance: np.ndarray, subject: np.ndarray, lines: np.ndarray, px_per_mm: float,
    fill_level: float, inverted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose broad relief and sparse ink from two different bands of the original values."""
    empty = np.zeros_like(subject)
    if not subject.any():
        return empty, empty
    tone = 255 - luminance if inverted else luminance
    blur = max(1, round(.30 * px_per_mm))
    light = cv2.blur(tone, (2 * blur + 1, 2 * blur + 1))
    lo, hi = np.percentile(light[subject], (3, 97))
    if hi - lo < 9:
        # A flat two-color icon does not need invented highlights.
        return subject.copy(), empty
    values = np.clip((light - lo) / (hi - lo), 0, 1)
    # Exclude smooth background which is connected to an outer edge. Interiors
    # enclosed by native contours, including a pale face, remain eligible.
    border = np.concatenate((tone[0], tone[-1], tone[:, 0], tone[:, -1]))
    background = np.abs(light - np.median(border)) < 12
    _, components = cv2.connectedComponents((background & ~lines).astype(np.uint8))
    rim = np.unique(np.concatenate((components[0], components[-1], components[:, 0], components[:, -1])))
    outside = np.zeros(components.max() + 1, dtype=bool)
    outside[rim] = True
    outside[0] = False
    available = subject & ~outside[components]
    if not available.any():
        return empty, empty
    # Midtones show through the solder mask. Deliberately avoid a full-figure
    # copper slab on intricately inked portraits.
    mid = max(.30, float(np.percentile(values[available], 53)))
    copper = available & (values >= mid)
    if fill_level <= 0:
        return copper, empty
    # Rank bright planes and local highlights more highly than a broad sky.
    # The quota uses the entire eligible subject, not a separate quota per cell.
    radius = max(3, round(1.8 * px_per_mm))
    local = cv2.blur(values, (2 * radius + 1, 2 * radius + 1))
    score = values + .42 * np.clip(values - local, 0, 1)
    quota = .34 * min(1., fill_level)
    threshold = max(.52, float(np.quantile(score[available], 1 - quota)))
    light_ink = available & (score >= threshold)
    # Flat white backgrounds can tie for a whole quantile. Never turn an
    # equal-valued plateau into a solid screen across the artwork.
    if light_ink.sum() > 1.6 * quota * available.sum():
        light_ink &= score > threshold
    return copper, light_ink
