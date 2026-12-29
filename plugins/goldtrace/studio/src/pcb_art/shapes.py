"""Routed board profiles in top-left-origin millimetres."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union

from .art_templates import BADGE_ASPECT, badge_drills, template_shape
from .drc import build_board_geometry
from .models import BoardGeometry, BoardShapeMode, DrillHole, HolePreset, ProcessConfig
from .outline_import import outline_polygon, outline_size


def _largest(geometry: BaseGeometry) -> Polygon:
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    parts = getattr(geometry, 'geoms', [geometry])
    polygons = [part for part in parts if isinstance(part, Polygon) and part.area > 0]
    if not polygons:
        raise ValueError('The shape has no connected area large enough for routing.')
    return max(polygons, key=lambda part: part.area)


def _rings(profile: Polygon) -> Tuple[np.ndarray, List[np.ndarray]]:
    return (np.array(profile.exterior.coords[:-1], dtype=np.float64),
            [np.array(ring.coords[:-1], dtype=np.float64) for ring in profile.interiors])


def _rounded(rectangle: Polygon, radius: float) -> Polygon:
    left, top, right, bottom = rectangle.bounds
    radius = min(radius, 0.49 * (right - left), 0.49 * (bottom - top))
    return rectangle.buffer(-radius).buffer(radius, 8)


def _enclosed_background(mask: np.ndarray) -> np.ndarray:
    """Find light areas that have no route to the outside of a binary silhouette."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(padded, None, (0, 0), 255)
    return cv2.bitwise_not(padded[1:-1, 1:-1])


def flat_background_mask(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Trace drawings on a plain backdrop, including small or off-centre subjects."""
    edges = np.concatenate((rgb[0], rgb[-1], rgb[1:-1, 0], rgb[1:-1, -1]))
    background = np.rint(np.median(edges, axis=0)).astype(np.uint8)
    spread = np.max(np.abs(edges.astype(np.int16) - background), axis=1)
    if np.percentile(spread, 85) > 12:
        return None

    # Measure contrast on the routing grid. A smaller segmentation grid loses
    # narrow exterior gaps, and hard background seeds can truncate fine tips.
    denoised = cv2.GaussianBlur(rgb, (5, 5), 0)
    contrast = cv2.absdiff(denoised, tuple(map(int, background))).max(axis=2)
    threshold = np.clip(np.percentile(contrast, 99) * .15, 13, 28)
    ink = (contrast > threshold).astype(np.uint8) * 255
    if not .001 <= cv2.countNonZero(ink) / ink.size <= .94:
        return None

    # Bridge small compression gaps before distinguishing outside space from
    # light areas inside the drawing. Keep deep windows in solid shapes.
    radius = max(1, round(max(ink.shape) * .009))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    pockets = _enclosed_background(closed)
    if pockets.any():
        # A face can sit far inside several thin outlines. Require a continuous
        # wall of actual ink around a window, even after thinning both edges.
        thickness = cv2.distanceTransform(closed, cv2.DIST_L2, 5)
        core = (thickness > 2.5 * radius).astype(np.uint8) * 255
        windows = _enclosed_background(core)
        closed |= pockets & ~windows
        # Dark hair may itself be a thick wall. A pocket containing strokes
        # (eyes, a mouth, lettering) belongs to the artwork and must stay solid.
        if windows.any():
            contours, hierarchy = cv2.findContours(pockets, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            for index, links in enumerate(hierarchy[0]):
                if links[2] >= 0:
                    cv2.drawContours(closed, contours, index, 255, cv2.FILLED)
    # Round small JPEG serrations without eroding dark, fine extensions.
    smooth = cv2.GaussianBlur(closed, (0, 0), .4 * radius)
    return ((smooth > 127) | (contrast > 2 * threshold)).astype(np.uint8) * 255


def lineart_subject_mask(lineart_mask: np.ndarray, target_shape: tuple[int, int]) -> Optional[np.ndarray]:
    """Extract enclosed figure region from a clean AI lineart mask with 3-edge hem closure.

    Virtual edge closure spans bottom/left/right border intervals where drawn contours
    exit the frame, preventing floodfill from leaking up into open flowing skirts while
    still stripping 100% of empty top and side flame background.
    """
    if lineart_mask is None or lineart_mask.size == 0:
        return None
    h, w = target_shape
    gray = lineart_mask if lineart_mask.ndim == 2 else cv2.cvtColor(lineart_mask, cv2.COLOR_RGB2GRAY)
    if gray.shape[:2] != (h, w):
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA if max(gray.shape[:2]) > max(h, w) else cv2.INTER_LINEAR)
    is_light_ink = float(np.median(gray[::4, ::4])) < 128.0
    ink = (gray > 37) if is_light_ink else (gray < 218)
    ink_ratio = float(ink.mean())
    if not (0.005 <= ink_ratio <= 0.45):
        return None
    ink_u8 = ink.astype(np.uint8)
    radius = max(5, int(round(0.024 * min(h, w))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    closed = cv2.morphologyEx(ink_u8, cv2.MORPH_CLOSE, kernel)

    work = closed.copy()
    m_edge = max(3, int(round(0.03 * min(h, w))))
    # Bottom edge span closure (open skirt hem exiting bottom border).
    bxs = np.flatnonzero(ink[h - m_edge:, :].any(axis=0))
    if bxs.size >= 2:
        work[h - 1, int(bxs[0]) : int(bxs[-1]) + 1] = 1
    # Left edge contiguous span closure.
    lys = np.flatnonzero(ink[:, :m_edge].any(axis=1))
    if lys.size >= 2:
        splits = np.where(np.diff(lys) > int(0.12 * h))[0] + 1
        for seg in np.split(lys, splits):
            if seg[-1] - seg[0] >= int(0.05 * h):
                work[int(seg[0]) : int(seg[-1]) + 1, 0] = 1
    # Right edge contiguous span closure.
    rys = np.flatnonzero(ink[:, w - m_edge:].any(axis=1))
    if rys.size >= 2:
        splits = np.where(np.diff(rys) > int(0.12 * h))[0] + 1
        for seg in np.split(rys, splits):
            if seg[-1] - seg[0] >= int(0.05 * h):
                work[int(seg[0]) : int(seg[-1]) + 1, w - 1] = 1

    ff = work.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(w):
        if ff[0, x] == 0:
            cv2.floodFill(ff, ff_mask, (x, 0), 2)
        if ff[h - 1, x] == 0:
            cv2.floodFill(ff, ff_mask, (x, h - 1), 2)
    for y in range(h):
        if ff[y, 0] == 0:
            cv2.floodFill(ff, ff_mask, (0, y), 2)
        if ff[y, w - 1] == 0:
            cv2.floodFill(ff, ff_mask, (w - 1, y), 2)
    subj = (ff != 2).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(subj, connectivity=8)
    if num <= 1:
        return None
    areas = stats[:, cv2.CC_STAT_AREA]
    main_id = 1 + int(np.argmax(areas[1:]))
    keep = np.zeros(num, dtype=bool)
    keep[main_id] = True
    keep[1:] |= areas[1:] >= max(64, int(round(0.04 * areas[main_id])))
    subj = keep[labels].astype(np.uint8)
    ratio = float(subj.mean())
    if not (0.05 <= ratio <= 0.88):
        return None
    return subj * 255


def extract_foreground_mask(
    rgb: np.ndarray,
    alpha: Optional[np.ndarray] = None,
    *,
    lineart_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Prefer source transparency, then flat-background tracing, then AI anime matting (+ lineart fusion)."""
    height, width = rgb.shape[:2]
    if alpha is not None and (alpha < 128).mean() >= 0.04:
        if alpha.shape != (height, width):
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_NEAREST)
        return (alpha >= 128).astype(np.uint8) * 255

    drawing = flat_background_mask(rgb)
    if drawing is not None:
        return drawing

    ink_subj = lineart_subject_mask(lineart_mask, (height, width)) if lineart_mask is not None else None
    ink_pad = None
    if ink_subj is not None:
        pad = max(3, int(round(0.012 * min(height, width))))
        k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        ink_pad = cv2.dilate((ink_subj > 0).astype(np.uint8), k_pad) > 0

    try:
        from .anime_matting import extract_character_matte, matte_to_silhouette_mask, refine_matte_with_lineart

        matte = extract_character_matte(rgb, alpha=None)
        if matte is not None and lineart_mask is not None:
            matte = refine_matte_with_lineart(matte, lineart_mask)
        if matte is not None:
            if ink_pad is not None:
                # Strip lineless background flames while recovering dark drawn skirt folds.
                combined = (((matte >= 0.42) | ((ink_subj > 0) & (matte >= 0.10))) & ink_pad).astype(np.uint8)
                k_sz = max(3, int(round(0.004 * min(height, width))) | 1)
                k_mc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
                combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_mc)
                combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_mc)
                # Fill small enclosed holes & keep primary figure + substantial secondary parts.
                num, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
                if num > 1:
                    areas = stats[:, cv2.CC_STAT_AREA]
                    main_id = 1 + int(np.argmax(areas[1:]))
                    keep = np.zeros(num, dtype=bool)
                    keep[main_id] = True
                    keep[1:] |= areas[1:] >= max(64, int(round(0.035 * areas[main_id])))
                    combined = keep[labels].astype(np.uint8)
                fused = (combined * 255) | _enclosed_background(combined * 255)
                f_ratio = float((fused > 0).mean())
                if 0.04 <= f_ratio <= 0.90:
                    return fused
                return ink_subj
            sil = matte_to_silhouette_mask(matte)
            if 0.02 <= float((sil > 0).mean()) <= 0.965:
                return sil
    except Exception:
        pass

    if ink_subj is not None:
        return ink_subj

    # Upgraded offline OpenCV fallback: NO hardcoded extent >= 0.44 box that slices characters.
    scale = min(1.0, 480 / max(width, height))
    cols, rows = max(12, round(width * scale)), max(12, round(height * scale))
    image = cv2.resize(rgb, (cols, rows), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)

    border = np.zeros((rows, cols), dtype=bool)
    border[:2, :] = True
    border[-2:, :] = True
    border[:, :2] = True
    border[:, -2:] = True
    samples = lab[border]
    bg_median = np.median(samples, axis=0)
    contrast = np.linalg.norm(lab - bg_median, axis=2)
    bg_thresh = max(14.0, float(np.percentile(contrast[border], 85)))

    gx = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.0)
    edge_norm = edges / max(float(np.percentile(edges, 95)), 1.0)

    yn = (np.arange(rows, dtype=np.float32)[:, None] + 0.5) / rows - 0.46
    xn = (np.arange(cols, dtype=np.float32)[None, :] + 0.5) / cols - 0.5
    radial = np.exp(-((xn / 0.46) ** 2 + (yn / 0.48) ** 2))
    chroma = np.linalg.norm(lab[..., 1:] - 128.0, axis=2)
    contrast_norm = np.clip((contrast - bg_thresh * 0.65) / max(18.0, bg_thresh * 1.4), 0.0, 1.0)
    salience = np.clip(0.55 * contrast_norm + 0.30 * np.clip(edge_norm, 0.0, 1.0) + 0.15 * np.clip(chroma / 48.0, 0.0, 1.0), 0.0, 1.0)
    score = salience * (0.35 + 0.65 * radial)

    seeds = np.full((rows, cols), cv2.GC_PR_BGD, np.uint8)
    seeds[border & (contrast <= bg_thresh * 1.15)] = cv2.GC_BGD
    # Probable foreground: salient or strong central prior without touching outer 2px frame.
    pr_fg = (~border) & ((score >= 0.34) | ((radial >= 0.58) & (contrast_norm >= 0.25)))
    seeds[pr_fg] = cv2.GC_PR_FGD
    core_fg = (~border) & (radial >= 0.52) & (salience >= 0.58)
    if np.count_nonzero(core_fg) >= 16:
        seeds[core_fg] = cv2.GC_FGD

    try:
        cv2.setRNGSeed(42)
        cv2.grabCut(image, seeds, None, None, None, 4, cv2.GC_INIT_WITH_MASK)
        foreground = (seeds & 1).astype(bool)
    except cv2.error:
        foreground = pr_fg
    if not 0.05 <= foreground.mean() <= 0.94:
        foreground = (score >= float(np.percentile(score, 62))) & ~border
        if foreground.mean() < 0.05:
            foreground = ((xn / 0.36) ** 2 + (yn / 0.42) ** 2) <= 1.0

    # Keep the largest connected component plus enclosed interior holes.
    fg_u8 = foreground.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num > 1:
        main_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_u8 = (labels == main_id).astype(np.uint8)
    subject = fg_u8 * 255
    subject = subject | _enclosed_background(subject)
    up = cv2.resize(subject, (width, height), interpolation=cv2.INTER_LINEAR)
    return (up >= 127).astype(np.uint8) * 255


def _subject(mask: np.ndarray, width: float, height: float, margin: float) -> np.ndarray:
    rows, cols = mask.shape
    pitch = (height / rows, width / cols)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count == 1:
        raise ValueError('The artwork is fully transparent.')
    areas = stats[:, cv2.CC_STAT_AREA]
    main = 1 + int(areas[1:].argmax())
    selected = labels == main
    others = np.flatnonzero(areas >= 0.08 * areas[main])
    distance = distance_transform_edt(~selected, sampling=pitch)
    for label in others:
        if label not in (0, main) and distance[labels == label].min() <= margin:
            selected |= labels == label
    if selected.sum() != areas[main]:
        distance = distance_transform_edt(~selected, sampling=pitch)
    expanded = (distance <= margin).astype(np.uint8)
    contours, hierarchy = cv2.findContours(expanded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for index, contour in enumerate(contours):
        if hierarchy[0, index, 3] >= 0 and cv2.contourArea(contour) * pitch[0] * pitch[1] < 15:
            cv2.drawContours(expanded, contours, index, 1, cv2.FILLED)
    return expanded * 255


def _route(mask: np.ndarray, width: float, height: float, radius: float,
           allow_cutouts: bool, addition: Optional[BaseGeometry] = None) -> Polygon:
    rows, cols = mask.shape
    dx, dy = width / cols, height / rows
    contours, hierarchy = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_CCOMP,
                                            cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise ValueError('The board mask contains no white pixels.')

    def contour_polygon(contour: np.ndarray) -> BaseGeometry:
        points = (contour[:, 0].astype(np.float64) + 0.5) * (dx, dy)
        return Polygon(points).buffer(0).simplify(0.05)

    pieces = []
    for index, contour in enumerate(contours):
        if hierarchy[0, index, 3] != -1 or len(contour) < 3:
            continue
        piece = contour_polygon(contour)
        child = hierarchy[0, index, 2]
        while allow_cutouts and child >= 0:
            hole = contours[child]
            if cv2.contourArea(hole) * dx * dy >= 20:
                left, top, span_x, span_y = cv2.boundingRect(hole)
                local = np.zeros((span_y + 2, span_x + 2), np.uint8)
                cv2.fillPoly(local, [hole - np.array([left - 1, top - 1], np.int32)], 1)
                if distance_transform_edt(local, sampling=(dy, dx)).max() >= 1:
                    piece = piece.difference(contour_polygon(hole))
            child = hierarchy[0, child, 0]
        pieces.append(piece)
    if addition is not None:
        pieces.append(addition)
    radius = max(1.0, radius)
    bounds = box(0, 0, width, height)
    closed = unary_union(pieces).buffer(radius, 8).buffer(-radius, 8).intersection(bounds)
    opened = _largest(closed.buffer(-radius, 8).buffer(radius, 8))
    shell = Polygon(opened.exterior).simplify(0.14)
    points = np.asarray(shell.exterior.coords[:-1])
    following = np.roll(points, -1, axis=0)
    delta = following - points
    trim = delta * np.minimum(0.15, 0.3 / np.maximum(np.linalg.norm(delta, axis=1), 1e-9))[:, None]
    smooth = np.stack((points + trim, following - trim), axis=1)
    outer = _largest(_largest(Polygon(smooth.reshape(-1, 2))).intersection(bounds))
    result = _screen_windows(Polygon(outer.exterior), opened, allow_cutouts)
    return _reinforce_thin_webs(result)


def _reinforce_thin_webs(profile: Polygon, min_web_mm: float = 2.6) -> Polygon:
    """Slightly thicken narrow structural necks/bridges while keeping cutouts valid."""
    try:
        if profile is None or profile.is_empty:
            return profile
        r = float(min_web_mm) / 2.0
        if r <= 0:
            return profile
        core = profile.buffer(-r).buffer(r, join_style=1)
        thin = profile.difference(core)
        if thin.is_empty:
            return profile
        patch = thin.buffer(0.45, join_style=1).intersection(profile.buffer(0.55, join_style=1))
        if patch.is_empty:
            return profile
        merged = unary_union([profile, patch]).buffer(0)
        outer = _largest(merged)
        if outer.is_empty or not outer.is_valid:
            return profile
        holes: List[Polygon] = []
        for ring in profile.interiors:
            hole = Polygon(ring).buffer(0)
            if hole.is_empty or not hole.is_valid:
                continue
            if outer.contains(hole) and outer.boundary.distance(hole) >= 1.5:
                holes.append(hole)
        candidate = _largest(outer.difference(unary_union(holes))) if holes else outer
        if isinstance(candidate, Polygon) and candidate.is_valid and not candidate.is_empty:
            return candidate
        return profile
    except Exception:
        return profile


def _screen_windows(outer: Polygon, profile: Polygon, allow_cutouts: bool) -> Polygon:
    if not allow_cutouts:
        return outer
    holes: List[Polygon] = []
    for ring in profile.interiors:
        pocket = Polygon(ring).simplify(0.12)
        eroded = pocket.buffer(-1.0)
        for part in getattr(eroded, 'geoms', [eroded]):
            window = part.buffer(1.0, 8)
            if (window.area >= 20 and outer.contains(window) and outer.boundary.distance(window) >= 2
                    and all(other.distance(window) >= 2 for other in holes)):
                holes.append(window)
    return _largest(outer.difference(unary_union(holes))) if holes else outer


def cnc_fillet_polygon(mask_u8: np.ndarray, width_mm: float, height_mm: float,
                       fillet_mm: float, allow_cutouts: bool) -> Tuple[np.ndarray, List[np.ndarray]]:
    return _rings(_route(mask_u8, width_mm, height_mm, fillet_mm, allow_cutouts))


def _torii_gate_shape(w_mm: float, h_mm: float, allow_cutouts: bool) -> Polygon:
    width, height = w_mm, h_mm
    across = np.linspace(0, 1, 33)
    eaves = [(width * fraction, height * 0.048 * (1 - (2 * fraction - 1)**2))
             for fraction in across]
    roof = Polygon(eaves + [(0.965 * width, 0.108 * height), (0.035 * width, 0.108 * height)])
    body = unary_union([roof, box(.085*width, .085*height, .915*width, .135*height),
                        box(.14*width, .115*height, .86*width, .275*height),
                        box(.055*width, .225*height, .945*width, .285*height),
                        Polygon([(0.155*width, .265*height), (.845*width, .265*height),
                                 (.89*width, .91*height), (.11*width, .91*height)]),
                        Polygon([(.09*width, .87*height), (.91*width, .87*height),
                                 (.98*width, height), (.02*width, height)])])
    body = body.buffer(1, 8).buffer(-2, 8).buffer(1, 8).intersection(box(0, 0, width, height))
    if allow_cutouts:
        # Place authentic high Torii lintel windows flanking the central head/Gakuzuka zone
        left, right = .21 * width, .38 * width
        top, bottom = .135 * height, .225 * height
        if right - left >= 2.2 and bottom - top >= 2.2:
            for start, end in [(left, right), (width - right, width - left)]:
                window = _rounded(box(start, top, end, bottom), 1.4)
                if window.area >= 20 and body.contains(window) and body.boundary.distance(window) >= 2.2:
                    body = body.difference(window)
    return _largest(body)


def _gothic_arch_shape(w_mm: float, h_mm: float, allow_cutouts: bool) -> Polygon:
    width, height = w_mm, h_mm
    curve = [(width * (.5 - .43 * (2*step - step**2)), height * (.22*step + .14*step**2))
             for step in np.linspace(0, 1, 33)]
    side = curve + [(.03*width, .36*height), (.03*width, .41*height), (0, .41*height), (0, height)]
    arch = Polygon(side + [(width - center, level) for center, level in reversed(side[1:])])
    rounded = arch.buffer(-1.5).buffer(1.5)
    base = _rounded(box(0, .45*height, width, height), 2.5)
    return _largest(rounded.intersection(box(0, 0, width, .7*height)).union(base))


def _circle_badge_shape(w_mm: float, h_mm: float, lanyard_ear: bool = False) -> Polygon:
    angles = np.arange(96) * (2 * np.pi / 96)
    if lanyard_ear and h_mm >= 28.0:
        ear_headroom = min(7.2, 0.105 * h_mm)
        rx = min(w_mm, h_mm - ear_headroom) / 2.0
        ry = (h_mm - ear_headroom) / 2.0
        cx = w_mm / 2.0
        cy = ear_headroom + ry
        return Polygon(np.column_stack((cx + np.cos(angles) * rx, cy + np.sin(angles) * ry)))
    return Polygon(np.column_stack(((1 + np.cos(angles)) * w_mm / 2,
                                    (1 + np.sin(angles)) * h_mm / 2)))


def _arknights_pass_shape(
    w_mm: float,
    h_mm: float,
    allow_cutouts: bool,
    board: BoardGeometry,
    config: ProcessConfig,
) -> Polygon:
    """Rhodes Island Operator Pass: ALWAYS notch on the LONG edge, slot + twin holes on the SHORT edge."""
    landscape = w_mm > h_mm
    short_mm, long_mm = (h_mm, w_mm) if landscape else (w_mm, h_mm)

    notch = min(2.4, 0.044 * short_mm)
    y_top = 0.115 * long_mm
    y_bot = 0.565 * long_mm
    raw = Polygon([
        (0.0, 0.0),
        (short_mm, 0.0),
        (short_mm, y_top),
        (short_mm - notch, y_top + notch),
        (short_mm - notch, max(y_top + notch + 2.0, y_bot - notch)),
        (short_mm, max(y_top + 2 * notch + 2.0, y_bot)),
        (short_mm, long_mm),
        (0.0, long_mm),
    ])
    body = _largest(raw.buffer(-1.6, 8).buffer(1.6, 8).intersection(box(0, 0, short_mm, long_mm)))

    y_center = min(7.2, max(5.2, 0.072 * long_mm))
    hole_inset_x = max(5.0, min(7.5, 0.105 * short_mm))
    hole_d = 3.2
    ring_d = 5.0 if config.hole_gold_ring else 0.0

    # Center oblong CNC lanyard slot on the SHORT edge
    if allow_cutouts and short_mm >= 32.0 and long_mm >= 36.0:
        max_slot_w = max(8.0, short_mm - 2.0 * (hole_inset_x + 4.8))
        slot_w = min(21.0, max_slot_w, max(12.0, 0.36 * short_mm))
        slot_h = min(4.2, max(3.4, 0.045 * long_mm))
        if slot_w > slot_h + 2.0:
            half_seg = (slot_w - slot_h) / 2.0
            slot = LineString([(short_mm / 2.0 - half_seg, y_center),
                               (short_mm / 2.0 + half_seg, y_center)]).buffer(slot_h / 2.0, 16)
            if slot.area >= 20.0 and body.contains(slot) and body.boundary.distance(slot) >= 2.0:
                body = _largest(body.difference(slot))

    # Twin corner lanyard holes on the SHORT edge
    holes_portrait: list[tuple[float, float]] = []
    for hx in (hole_inset_x, short_mm - hole_inset_x):
        center = Point(hx, y_center)
        land = max(hole_d, ring_d) / 2.0
        inset = max(hole_d / 2.0 + 1.4, land + config.edge_clearance_mm)
        if body.contains(center) and body.boundary.distance(center) >= inset:
            holes_portrait.append((hx, y_center))

    if landscape:
        # Map portrait (px in [0, h_mm], py in [0, w_mm]) -> landscape (x=py, y=px):
        # Short edge (py=0) -> LEFT short edge (x=0, vertical slot + twin corner holes)
        # Long edge (px=h_mm) -> BOTTOM long edge (y=h_mm, recessed chamfer grip notch)
        def _swap(ring_coords) -> list[tuple[float, float]]:
            return [(float(y), float(x)) for x, y in ring_coords]
        body = _largest(Polygon(_swap(body.exterior.coords), [_swap(r.coords) for r in body.interiors]))
        for hx, hy in holes_portrait:
            board.holes.append(DrillHole(hy, hx, hole_d, config.hole_gold_ring, ring_d))
    else:
        for hx, hy in holes_portrait:
            board.holes.append(DrillHole(hx, hy, hole_d, config.hole_gold_ring, ring_d))
    return body


def _standee_base(mask: np.ndarray, width: float, height: float) -> Polygon:
    shoulder = height - 4.2
    if shoulder < 4:
        raise ValueError('The board is too short for a standee tab.')
    rows, cols = mask.shape
    mask[round(rows * shoulder / height):] = 0
    occupied = np.flatnonzero(mask.any(axis=1))
    if not occupied.size:
        raise ValueError('The subject lies entirely inside the reserved tab area.')
    start = max(0.0, occupied[-1] * height / rows - 3)
    columns = np.flatnonzero(mask[int(start * rows / height):].any(axis=0))
    left = min(.2 * width, columns[0] * width / cols)
    right = max(.8 * width, (columns[-1] + 1) * width / cols)
    half_tab = min(12.0, .16 * width)
    return box(left, start, right, shoulder).union(
        box(width / 2 - half_tab, shoulder, width / 2 + half_tab, height))


def _attach_ear(profile: Polygon, board: BoardGeometry, config: ProcessConfig, *,
                preserve_windows: bool = False) -> Polygon:
    width, height = board.width_mm, board.height_mm
    radius = 5.5
    if min(width, height) < 2 * radius:
        raise ValueError('A lanyard ear requires at least 11 mm in both dimensions.')
    top = profile.bounds[1]
    crown = profile.intersection(box(0, top, width, top + .05))
    center = Point(width / 2, top)
    anchor = nearest_points(crown, center)[0]
    horizontal = float(np.clip(anchor.x, radius, width - radius))
    vertical = float(np.clip(top - 1.5, radius, height - radius))
    ear = Point(horizontal, vertical).buffer(radius, 24)
    joined = profile.union(ear).buffer(1, 8).buffer(-1, 8).intersection(box(0, 0, width, height))
    if not isinstance(joined, Polygon):
        raise ValueError('The lanyard ear cannot connect to this outline.')
    if preserve_windows:
        joined = Polygon(joined.exterior, profile.interiors)
        if not joined.is_valid or not joined.contains(Point(horizontal, vertical).buffer(3.2)):
            raise ValueError("挂绳孔与原板框开窗冲突，请关闭顶部挂绳耳。")
    board.holes.append(DrillHole(horizontal, vertical, 3.2, config.hole_gold_ring,
                                 5.2 if config.hole_gold_ring else 0.0))
    if preserve_windows:
        return joined
    return _screen_windows(Polygon(joined.exterior), joined, config.shape_allow_cutouts)


def build_shaped_board_geometry(work_rgb: np.ndarray, config: ProcessConfig,
                                alpha: Optional[np.ndarray] = None,
                                custom_shape_mask: Optional[np.ndarray] = None,
                                *, lineart_mask: Optional[np.ndarray] = None) -> BoardGeometry:
    rows, cols = work_rgb.shape[:2]
    mode = config.board_shape
    if mode == BoardShapeMode.ROUNDED_RECT:
        return build_board_geometry(cols, rows, config)
    precise = (mode == BoardShapeMode.CUSTOM_MASK and custom_shape_mask is not None
               and custom_shape_mask.dtype == np.float64)
    if mode in (BoardShapeMode.WORK_BADGE, BoardShapeMode.CHAMFER_CARD):
        config = config.model_copy(update={"board_height_mm": config.board_width_mm / BADGE_ASPECT})
    elif precise:
        original_width, original_height = outline_size(custom_shape_mask)
        config = config.model_copy(update={"board_height_mm": config.board_width_mm * original_height / original_width})
    blank = config.model_copy(update={'hole_preset': HolePreset.NONE})
    board = build_board_geometry(cols, rows, blank)
    width, height = board.width_mm, board.height_mm
    cutouts = config.shape_allow_cutouts
    if precise:
        profile = outline_polygon(custom_shape_mask, width, cutouts)
    elif mode == BoardShapeMode.TORII_GATE:
        profile = _torii_gate_shape(width, height, cutouts)
    elif mode == BoardShapeMode.GOTHIC_ARCH:
        profile = _gothic_arch_shape(width, height, cutouts)
    elif mode == BoardShapeMode.CIRCLE_BADGE:
        profile = _circle_badge_shape(width, height, lanyard_ear=config.shape_lanyard_ear)
    elif mode == BoardShapeMode.ARKNIGHTS_PASS:
        profile = _arknights_pass_shape(width, height, cutouts, board, config)
    elif mode in (BoardShapeMode.WORK_BADGE, BoardShapeMode.PORTRAIT_FRAME, BoardShapeMode.CHAMFER_CARD):
        exterior, windows = template_shape(mode.value, work_rgb, alpha, config, lineart_mask=lineart_mask)
        profile = Polygon(exterior, windows)
        if mode == BoardShapeMode.WORK_BADGE:
            board.holes.extend(badge_drills(width, height, config))
    elif mode == BoardShapeMode.OPEN_FRAME:
        from .open_frame import open_frame
        profile = open_frame(work_rgb, alpha, config, width, height, lineart_mask=lineart_mask)
    else:
        addition = None
        if mode == BoardShapeMode.CUSTOM_MASK and custom_shape_mask is not None:
            raw = custom_shape_mask
            if raw.ndim == 3:
                raw = raw[..., :3].mean(axis=2)
            mask = (raw >= (0.5 if raw.max() <= 1 else 128)).astype(np.uint8)
        else:
            mask = _subject(extract_foreground_mask(work_rgb, alpha, lineart_mask=lineart_mask), width, height,
                            config.shape_margin_mm)
            if mode == BoardShapeMode.POPOUT_FRAME:
                addition = _rounded(box(.10 * width, .14 * height, .90 * width, .96 * height), 4)
            elif mode == BoardShapeMode.STANDEE:
                addition = _standee_base(mask, width, height)
        profile = _route(mask, width, height, config.shape_smoothness_mm, cutouts, addition)

    custom_drills = mode not in (BoardShapeMode.WORK_BADGE, BoardShapeMode.CHAMFER_CARD)
    if config.shape_lanyard_ear and custom_drills:
        profile = _attach_ear(profile, board, config, preserve_windows=precise)
    if config.hole_preset != HolePreset.NONE and custom_drills:
        try:
            candidates = build_board_geometry(cols, rows, config).holes
        except ValueError:
            candidates = []
        for hole in candidates:
            center = Point(hole.x_mm, hole.y_mm)
            land = max(hole.diameter_mm, hole.ring_outer_diameter_mm) / 2
            inset = max(hole.diameter_mm / 2 + 1.5, land + config.edge_clearance_mm)
            if not profile.contains(center) or profile.boundary.distance(center) < inset:
                continue
            if all(center.distance(Point(other.x_mm, other.y_mm)) >= land +
                   max(other.diameter_mm, other.ring_outer_diameter_mm) / 2 + config.min_copper_spacing_mm
                   for other in board.holes):
                board.holes.append(hole)
    board.outline_mm, board.cutouts_mm = _rings(profile)
    board.shape_mode = mode.value
    return board
