"""Perceptual image analysis and material separation in top-left raster space."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_multiotsu

from .models import (
    HalftoneMode, MaskColor, ProcessConfig, SegmentationResult, StylePreset,
    SurfaceFinish,
)


_STYLE_NAMES = {
    StylePreset.ANIME_FINE: "anime",
    StylePreset.INK_GOLD: "illustration",
    StylePreset.BADGE_CLEAN: "badge",
    StylePreset.PORTRAIT_TONE: "portrait",
}


def _validate_rgb(image: np.ndarray) -> None:
    if (not isinstance(image, np.ndarray) or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) == 0
            or image.dtype != np.uint8):
        raise ValueError("Expected a nonempty uint8 RGB image of shape (H, W, 3)")


def _thumbnail(image: np.ndarray, limit: int = 256) -> np.ndarray:
    h, w = image.shape[:2]
    scale = limit / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def _lab_units(encoded: np.ndarray) -> np.ndarray:
    """Decode OpenCV's byte LAB into units suitable for Delta-E and LCh."""
    lab = encoded.astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def _ramp(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _denoise(rgb: np.ndarray, strength: float) -> Tuple[np.ndarray, np.ndarray]:
    encoded = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    if strength == 0:
        return encoded, rgb.copy()
    smooth = cv2.bilateralFilter(encoded, 5 if strength < 0.7 else 7,
                                 8 + 34 * strength, 1 + 2 * strength)
    # A median across ink strokes can erase a whole eyelash. Blend only
    # small residuals so isolated grain is suppressed without moving edges.
    median = cv2.medianBlur(smooth, 3)
    residual = np.clip(median.astype(np.int16) - smooth, -8, 8)
    smooth = (smooth + np.rint(residual * strength).astype(np.int16)).astype(np.uint8)
    return smooth, cv2.cvtColor(smooth, cv2.COLOR_LAB2RGB)


def _border_palette(lab: np.ndarray) -> np.ndarray:
    """Deterministic LAB k-medians on a bounded sample of the outer strips."""
    h, w = lab.shape[:2]
    strip = max(1, round(min(h, w) * 0.045))
    border = np.concatenate([part.reshape(-1, 3) for part in
                             (lab[:strip], lab[-strip:], lab[:, :strip], lab[:, -strip:])])
    border = border[::max(1, math.ceil(len(border) / 2048))]
    centers = [np.median(border, axis=0)]
    for _ in range(3):
        distances = np.min([np.sum((border - c) ** 2, axis=1) for c in centers], axis=0)
        # Seed from the tail instead of picking a single outlying JPEG pixel.
        tail = distances >= np.percentile(distances, 93)
        if distances[tail].mean() < 7 ** 2:
            break
        index = np.argsort(distances)[int(0.965 * (len(border) - 1))]
        if distances[index] < 7 ** 2:
            break
        centers.append(border[index])
    for _ in range(3):
        nearest = np.argmin([np.sum((border - c) ** 2, axis=1) for c in centers], axis=0)
        centers = [np.median(border[nearest == i], axis=0) for i in range(len(centers))
                   if np.count_nonzero(nearest == i) >= max(1, len(border) * 0.025)]
    return np.asarray(centers, dtype=np.float32)


def _saliency(lab: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
    """Combine color rarity, frequency-tuned contrast and contour support at thumbnail scale."""
    blurred = cv2.GaussianBlur(lab, (3, 3), 0.9)
    background = np.full(lab.shape[:2], np.inf, dtype=np.float32)
    for center in _border_palette(lab):
        np.minimum(background, np.sum((blurred - center) ** 2, axis=2), out=background)
    np.sqrt(background, out=background)
    frequency = np.linalg.norm(blurred - lab.mean(axis=(0, 1)), axis=2)
    background /= max(15.0, float(np.percentile(background, 96)))
    frequency /= max(17.0, float(np.percentile(frequency, 96)))
    light = blurred[..., 0]
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, scale=0.125)
    density = cv2.GaussianBlur(_ramp(cv2.magnitude(gx, gy), 2, 12), (0, 0), 2.5)
    h, w = light.shape
    y, x = np.ogrid[:h, :w]
    center = np.exp(-2 * (((x + 0.5) / w - 0.5) ** 2
                          + ((y + 0.5) / h - 0.5) ** 2)).astype(np.float32)
    score = (0.62 * background.clip(0, 1) + 0.26 * frequency.clip(0, 1)
             + 0.22 * density) * (0.83 + 0.17 * center)
    score = _ramp(score, 0.04, max(0.48, float(np.percentile(score, 98))))
    outline = cv2.morphologyEx((score > 0.48).astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    interior = ndimage.binary_fill_holes(outline).astype(np.float32)
    score = np.maximum(score, 0.74 * cv2.GaussianBlur(interior, (0, 0), 1.1))
    return cv2.resize(score, output_size, interpolation=cv2.INTER_LINEAR).clip(0, 1)


def _style(lab: np.ndarray) -> Tuple[StylePreset, Dict[str, float]]:
    """Describe outlines, palette concentration and the shape of the L* histogram."""
    light = lab[..., 0]
    gray = np.rint(light * 2.55).astype(np.uint8)
    edges = cv2.Canny(gray, 45, 110)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64) / gray.size
    levels = np.arange(256)
    mass = hist.cumsum()
    mean = (hist * levels).sum()
    between = (mean * mass - (hist * levels).cumsum()) ** 2 / np.maximum(mass * (1 - mass), 1e-12)
    bimodality = float(np.clip(between.max() / max(1e-9, gray.var()), 0, 1))
    # Include chroma in the palette so equal-luminance logos still read as flat art.
    palette = (gray.astype(np.int32) // 16 * 256
               + (lab[..., 1].astype(np.int32) + 128) // 16 * 16
               + (lab[..., 2].astype(np.int32) + 128) // 16)
    counts = np.bincount(palette.ravel(), minlength=4096)
    dominant = float(np.partition(counts, -5)[-5:].sum() / gray.size)
    edge_density = float(np.mean(edges > 0))
    dark_lines = float(np.mean((ink > 16) & (gray < 150)))
    colorful = float(np.mean(chroma > 26))
    local_range = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    flat = float(np.mean(local_range.max(axis=2) < 2.5))
    peak_mass = float(np.partition(hist, -8)[-8:].sum())
    metrics = dict(mean_luminance=float(mean), edge_density=edge_density,
                   dark_line_ratio=dark_lines, flat_fraction=flat,
                   mean_chroma=float(chroma.mean()), colorful_fraction=colorful,
                   bimodality=bimodality, dominant_palette_fraction=dominant)
    if dominant > 0.80 and flat > 0.55 and edge_density < 0.12 and (
            dark_lines < 0.025 or bimodality > 0.95):
        preset = StylePreset.BADGE_CLEAN
    elif flat < 0.55 and peak_mass < 0.42 and bimodality < 0.94:
        preset = StylePreset.PORTRAIT_TONE
    elif dark_lines > 0.013 and (colorful > 0.15 or dominant > 0.55):
        preset = StylePreset.ANIME_FINE
    else:
        preset = StylePreset.INK_GOLD
    return preset, metrics


def recommend_auto_config(rgb_image: np.ndarray) -> Tuple[StylePreset, Dict[str, float]]:
    """Return the recommended preset and numeric image measurements behind it."""
    _validate_rgb(rgb_image)
    sample = _thumbnail(rgb_image)
    return _style(_lab_units(cv2.cvtColor(sample, cv2.COLOR_RGB2LAB)))


def _skin_guard(lab: np.ndarray) -> np.ndarray:
    """Protect low-texture warm/bright planes, releasing contrast around facial features."""
    light, a, b = cv2.split(lab)
    warm = (_ramp(light, 35, 64) * _ramp(a, -3, 6) * _ramp(b, 0, 10)
            * (1 - _ramp(a, 24, 40)) * (1 - _ramp(b, 32, 51)))
    bright = _ramp(light, 65, 88)
    gx = cv2.Sobel(light, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(light, cv2.CV_32F, 0, 1, scale=0.125)
    gradient = cv2.magnitude(gx, gy)
    energy = cv2.blur(gradient * gradient, (5, 5))
    deviation = np.sqrt(np.maximum(0, energy - cv2.blur(gradient, (5, 5)) ** 2))
    # Luminance alone misses a saturated lip boundary of the same L*.
    chromatic_edge = np.maximum(cv2.morphologyEx(a, cv2.MORPH_GRADIENT, _CROSS),
                                cv2.morphologyEx(b, cv2.MORPH_GRADIENT, _CROSS))
    contrast = np.maximum(np.maximum(gradient, deviation), chromatic_edge * 0.35)
    return np.maximum(warm, bright) * (1 - _ramp(contrast, 1.5, 9))


_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _metal(lab: np.ndarray, finish: SurfaceFinish, sensitivity: float) -> np.ndarray:
    """Conservative LCh finish swatches. The pale-skin veto is independent of the slider."""
    light, a, b = cv2.split(lab)
    if sensitivity == 0:
        return np.zeros(light.shape, bool)
    chroma = cv2.magnitude(a, b)
    hue = cv2.phase(a, b, angleInDegrees=True)
    pale_skin = ((light >= 57) & (a >= 0) & (b >= 1) & (hue < 88)
                 & (chroma < 35 + 0.48 * (light - 57)))
    if finish == SurfaceFinish.HASL:
        # Near-neutral silver, excluding paper white and warm grey/beige.
        score = ((1 - _ramp(chroma, 2, 13)) * _ramp(light, 55, 74)
                 * (1 - _ramp(light, 91, 98)) * (1 - _ramp(b, 2, 7)))
    elif finish == SurfaceFinish.OSP:
        # Copper ranges from reddish brown through the muted pink of rose copper.
        signed_hue = np.where(hue > 180, hue - 360, hue)
        rosy = (1 - _ramp(signed_hue, 22, 38)) * _ramp(chroma, 18, 35)
        score = (np.maximum(rosy, _ramp(chroma, 22, 52)) * _ramp(light, 29, 51)
                 * _ramp(signed_hue, -9, 6) * (1 - _ramp(signed_hue, 62, 75)))
    else:
        # ENIG gold: capture rich yellow-gold and antique amber-gold accents cleanly
        # while strictly vetoing pale skin and low-chroma beige/cream cloth.
        score = (_ramp(chroma, 22, 50) * _ramp(light, 28, 52)
                 * _ramp(hue, 50, 68) * (1 - _ramp(hue, 98, 112)))
    return (score >= 0.96 - 0.88 * sensitivity) & ~pale_skin


def _tones(light: np.ndarray, saliency: np.ndarray, config: ProcessConfig
           ) -> Tuple[np.ndarray, float, float]:
    """Stretch subject tones gently, preserve local facial/fold detail, then solve cuts."""
    weight = 1 + 8 * config.subject_focus * saliency ** 2
    bins = np.rint(light * 2.55).astype(np.uint8)
    histogram = np.bincount(bins.ravel(), weights=weight.ravel(), minlength=256)
    cdf = histogram.cumsum()
    low, high = np.searchsorted(cdf, cdf[-1] * np.array([0.025, 0.975])) / 2.55
    stretched = ((light - low) * (100 / max(high - low, 20.0))).clip(0, 100)
    effective = light + (stretched - light) * (0.24 * config.subject_focus * saliency)
    # Local detail preservation: keeps delicate eyes, fingers, and dress pleats crisp
    # inside silkscreen/copper tone layers instead of flattening into featureless blobs.
    local_base = cv2.GaussianBlur(effective, (0, 0), 4.5)
    local_detail = np.clip(effective - local_base, -18.0, 18.0)
    effective = np.clip(effective + local_detail * (0.28 + 0.22 * saliency), 0.0, 100.0)
    # Gently quiet foggy low-salience background highlights when subject_focus is high.
    if config.subject_focus > 0.2 and config.mask_color != MaskColor.WHITE:
        bg_quiet = (1.0 - saliency) ** 2 * config.subject_focus * 0.22
        effective = np.clip(effective * (1.0 - bg_quiet), 0.0, 100.0)
    # Work in increasing ink coverage, which also makes both balance controls
    # move in the same direction on light and dark solder masks.
    if config.mask_color == MaskColor.WHITE:
        effective = 100 - effective
    bins = np.rint(effective * 2.55).astype(np.uint8)
    histogram = np.bincount(bins.ravel(), weights=weight.ravel(), minlength=256)
    occupied = np.flatnonzero(histogram)
    if len(occupied) == 1:
        lower, upper = 33.0, 67.0
    elif len(occupied) == 2:
        lower, upper = np.percentile(occupied, [35, 65]) / 2.55
    else:
        levels = np.arange(256)
        try:
            cuts = threshold_multiotsu(classes=3, hist=(histogram, levels))
            # skimage cuts at the last bin of a class. Center each boundary
            # in its empty interval (also handles exactly three occupied bins).
            partitions = np.searchsorted(occupied, cuts, side="right")
            partitions = np.clip(partitions, [1, 2], [len(occupied) - 2, len(occupied) - 1])
            partitions[1] = max(partitions[1], partitions[0] + 1)
            lower, upper = (occupied[partitions - 1] + occupied[partitions]) / 5.1
        except ValueError:
            cdf = histogram.cumsum()
            lower, upper = np.searchsorted(cdf, cdf[-1] * np.array([1/3, 2/3])) / 2.55
    upper = float(np.clip(upper - 32 * (config.silk_balance - 0.5), 0.4, 100))
    lower = float(np.clip(lower - 32 * (config.copper_balance - 0.5), 0, upper - 0.4))
    return effective, lower, upper


_BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   dtype=np.float32) + 0.5) / 16


def _floyd(coverage: np.ndarray) -> np.ndarray:
    """Serpentine Floyd-Steinberg on physical cells, retaining solid regions."""
    h, w = coverage.shape
    errors = np.zeros((2, w + 2), dtype=np.float64)
    result = np.rint(coverage).astype(np.uint8)
    for y in range(h):
        current, following = errors[y % 2], errors[(y + 1) % 2]
        following.fill(0)
        direction = 1 if y % 2 == 0 else -1
        transitions = np.flatnonzero(coverage[y] != result[y])
        for x in transitions[::direction]:
            base = math.floor(coverage[y, x])
            value = coverage[y, x] + current[x + 1]
            level = base + int(value >= base + 0.5)
            result[y, x] = level
            error = (value - level) / 16
            current[x + 1 + direction] += 7 * error
            following[x + 1 - direction] += 3 * error
            following[x + 1] += 5 * error
            following[x + 1 + direction] += error
    return result


def _quantize(tone: np.ndarray, lower: float, upper: float, config: ProcessConfig,
              px_per_mm: float) -> np.ndarray:
    labels = (tone >= lower).astype(np.uint8) + (tone >= upper)
    if config.halftone_mode == HalftoneMode.NONE:
        return labels
    h, w = tone.shape
    cell = math.ceil(px_per_mm * max(0.20, config.min_copper_width_mm,
                                     config.min_copper_spacing_mm, config.min_island_mm))
    if min(h, w) < cell:
        return labels
    # Fold a short final row/column into its neighbor. Each printed cell
    # then spans at least 'cell' original pixels, even on odd-sized boards.
    ys, xs = np.arange(h // cell) * cell, np.arange(w // cell) * cell
    heights, widths = np.diff(np.append(ys, h)), np.diff(np.append(xs, w))
    block_sum = np.add.reduceat(np.add.reduceat(tone, ys, axis=0), xs, axis=1)
    mean = block_sum / (heights[:, None] * widths)
    band = min(6.0, (upper - lower) * 0.45)
    coverage = (_ramp(mean, lower - band, lower + band)
                + _ramp(mean, upper - band, upper + band))
    if config.halftone_mode == HalftoneMode.BAYER:
        ranks = _BAYER[np.arange(len(ys))[:, None] % 4, np.arange(len(xs)) % 4]
        dots = np.floor(coverage + 1 - ranks).astype(np.uint8)
    else:
        dots = _floyd(coverage)
    # Only change transition cells with low internal contrast. A thin ink
    # contour crossing a dot cell still receives full-resolution separation.
    maxima = np.maximum.reduceat(np.maximum.reduceat(tone, ys, axis=0), xs, axis=1)
    minima = np.minimum.reduceat(np.minimum.reduceat(tone, ys, axis=0), xs, axis=1)
    transition = (coverage != np.rint(coverage)) & (maxima - minima <= 2 * band)
    replacement = np.where(transition, dots, 3).astype(np.uint8)
    expanded = np.repeat(np.repeat(replacement, heights, axis=0), widths, axis=1)
    return np.where(expanded == 3, labels, expanded)


def _small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),
                                                                  connectivity=4)
    small = stats[:count, cv2.CC_STAT_AREA] < min_area
    small[0] = False
    return small[components]


def _clean(labels: np.ndarray, metal: np.ndarray, min_area: int) -> np.ndarray:
    """Absorb undersized islands/holes into surviving tones. Never grow metal into skin."""
    if min_area > 1:
        metal &= ~_small_components(metal, min_area)
        invalid = np.zeros(labels.shape, bool)
        for level in range(3):
            invalid |= _small_components((labels == level) & ~metal, min_area)
        if invalid.any():
            if np.any(~(invalid | metal)):
                indices = ndimage.distance_transform_edt(invalid | metal, return_distances=False,
                                                         return_indices=True)
                labels[invalid] = labels[indices[0][invalid], indices[1][invalid]]
            else:
                labels[invalid] = np.bincount(labels[invalid]).argmax()
    labels[metal] = 3
    return labels


def _bare_fr4(lab: np.ndarray, metal: np.ndarray, min_area: int) -> np.ndarray:
    """Detect warm olive/sage-tan regions matching natural exposed FR4 substrate."""
    # Target FR4 substrate in LAB units (~RGB 158, 172, 116 -> L~68.5, a~-13.5, b~27.0)
    target = np.array([68.5, -13.5, 27.0], dtype=np.float32)
    diff = lab - target
    # Weight chromaticity slightly higher than luminance so dark shadows never leak in.
    dist = np.sqrt(0.45 * diff[..., 0] ** 2 + 1.35 * diff[..., 1] ** 2 + 1.15 * diff[..., 2] ** 2)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    mask = (dist < 26.0) & (lab[..., 0] > 32.0) & (lab[..., 0] < 86.0) & (chroma > 14.0) & ~metal
    if min_area > 1 and mask.any():
        mask &= ~_small_components(mask, min_area)
    return mask


def segment_image_to_layers(rgb_image: np.ndarray, config: ProcessConfig,
                            px_per_mm: float) -> SegmentationResult:
    """Separate RGB artwork into exclusive positive-polarity uint8 PCB material masks.

    Unprinted substrate retains its solder mask unless bare FR4 is explicitly
    enabled. Exposed finish here is fill only; stage two owns the vector strokes.
    """
    _validate_rgb(rgb_image)
    if not math.isfinite(px_per_mm) or px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive and finite")
    encoded, smoothed = _denoise(rgb_image, config.denoise_strength)
    sample = _lab_units(_thumbnail(encoded))
    h, w = rgb_image.shape[:2]
    saliency = _saliency(sample, (w, h))
    preset, metrics = recommend_auto_config(rgb_image)
    lab = _lab_units(encoded)
    guard = _skin_guard(lab) if config.protect_smooth_skin else np.zeros_like(saliency)
    metal = _metal(lab, config.surface_finish, config.gold_fill_sensitivity)
    tone, lower, upper = _tones(lab[..., 0], saliency, config)
    labels = _quantize(tone, lower, upper, config, px_per_mm)
    min_area = math.ceil((config.min_island_mm * px_per_mm) ** 2)
    labels = _clean(labels, metal, min_area)
    bare_fr4 = _bare_fr4(lab, labels == 3, min_area) if config.enable_bare_fr4 else np.zeros((h, w), dtype=bool)
    if bare_fr4.any():
        labels = np.where(bare_fr4, 4, labels)
    metrics.update(copper_threshold=lower, silk_threshold=upper)
    return SegmentationResult(
        gold_fill_mask=(labels == 3).astype(np.uint8) * 255,
        silk_mask=(labels == 2).astype(np.uint8) * 255,
        copper_under_mask=(labels == 1).astype(np.uint8) * 255,
        bare_fr4_mask=(labels == 4).astype(np.uint8) * 255,
        saliency_map=saliency, skin_guard_map=guard, smoothed_rgb=smoothed,
        detected_style=_STYLE_NAMES[preset], auto_metrics=metrics,
    )
