"""Source-supported corrections to a proposed PCB ink layer, before board fitting.

An AI drawing is a proposal, not a measurement. Find groups of projecting
features on a single enclosed shape, compare them with the colour silhouette
and replace a terminal contour only if both sides can be joined to the ink.
The original colour art, ink layer and brush edits are never modified in place.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import copy
import hashlib
import math
from io import BytesIO
from threading import Lock

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import find_contours


@dataclass
class Candidate:
    label: int
    tips: np.ndarray
    axis: np.ndarray
    span: float
    guided: bool = False

    @property
    def center(self) -> np.ndarray:
        return self.tips.mean(axis=0)


def strip_corner_watermark(image: np.ndarray) -> np.ndarray:
    """Erase isolated small bottom-right watermark marks (e.g. Gemini star) on light lineart.

    Only removes dark connected components wholly contained inside the bottom-right
    8.5% x 8.5% corner box that do NOT touch its top or left inner boundary.
    """
    if image is None or image.size == 0:
        return image
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    if min(h, w) < 128:
        return image
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    # Only touch dark-on-light lineart sheets.
    if float(np.median(gray[::4, ::4])) < 180.0:
        return image
    cw = max(16, int(round(w * 0.085)))
    ch = max(16, int(round(h * 0.085)))
    x0, y0 = w - cw, h - ch
    patch = gray[y0:h, x0:w]
    ink = (patch < 215).astype(np.uint8)
    if not np.any(ink):
        return image
    num, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if num <= 1:
        return image
    max_area = int(round(h * w * 0.0035))
    remove = np.zeros(num, dtype=bool)
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 12 or area > max_area:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        # Must be disconnected from the inner top/left edges of the corner box.
        if x == 0 or y == 0:
            continue
        remove[cid] = True
    if not np.any(remove):
        return image
    out = arr.copy()
    erase_mask = remove[labels]
    if out.ndim == 3:
        out[y0:h, x0:w][erase_mask] = 255
    else:
        out[y0:h, x0:w][erase_mask] = 255
    return out


def _zones(zones: list[dict], kind: str, shape: tuple[int, int]) -> list[np.ndarray]:
    return [np.array(zone["rect"]) * np.tile(shape[::-1], 2) for zone in zones if zone["kind"] == kind]


def _in_boxes(p: np.ndarray, boxes: list[np.ndarray]) -> bool:
    return any(left <= p[0] <= right and top <= p[1] <= bottom for left, top, right, bottom in boxes)


def _normalized(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(1.e-8, np.linalg.norm(vectors, axis=-1, keepdims=True))


def _tips(loop: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Select convex corners with similar direction at two physical scales."""
    step = max(3, round(.34 / pitch))
    if len(loop) < 8 * step:
        return np.empty((0, 2)), np.empty((0, 2))
    points = ndi.gaussian_filter1d(loop.astype(float), max(.85, .044 / pitch), axis=0, mode="wrap")

    def corner(delta: int) -> tuple[np.ndarray, np.ndarray]:
        a = _normalized(np.roll(points, delta, axis=0) - points)
        b = _normalized(np.roll(points, -delta, axis=0) - points)
        is_convex = a[:, 0] * b[:, 1] > a[:, 1] * b[:, 0]
        return np.where(is_convex, (a * b).sum(axis=1), -1.), _normalized(-a - b)

    near, axes = corner(step)
    far, directions = corner(round(step * 1.8))
    peak = .65 * near + .35 * far
    local_max = ndi.maximum_filter1d(peak, size=2 * step + 1, mode="wrap")
    valid = (peak == local_max) & (peak > .06) & (near > -.28) & (far > -.35)
    indices = np.nonzero(valid)[0]
    return points[indices], _normalized(axes[indices] + directions[indices])


def _candidates(gray: np.ndarray, pitch: float, zones: list[dict]) -> tuple[np.ndarray, list[Candidate]]:
    """Use the drawing to locate distal details. Never search by skin tone or pose."""
    height, width = gray.shape
    paper = (gray >= 165).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    keep = _zones(zones, "keep", gray.shape)
    hints = _zones(zones, "contour", gray.shape)
    found = []
    large = (stats[:, 4] * pitch**2 >= 1.45) & (stats[:, 2:4].max(axis=1) * pitch >= 2.3)
    large[0] = False
    for label in np.flatnonzero(large):
        x, y, w, h, _ = stats[label]
        if w * h > height * width * .46 or min(x, y, width-x-w, height-y-h) < 1:
            continue
        local = (labels[y:y+h, x:x+w] == label).astype(np.uint8)
        loops, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(loops, key=len)[:, 0] + [x, y]
        tips, dirs = _tips(contour, pitch)
        if len(tips) < 3:
            continue
        tree = cKDTree(tips)
        used = set()
        groups = []
        for index, direction in enumerate(dirs):
            nearby = np.asarray(tree.query_ball_point(tips[index], 3.8 / pitch), int)
            close = nearby[dirs[nearby] @ direction > .42]
            if len(close) < 3:
                continue
            axis = _normalized(dirs[close].mean(axis=0))
            normal = np.array([-axis[1], axis[0]])
            separations = np.sort(tips[close] @ normal)
            width_mm = np.ptp(separations) * pitch
            if width_mm < .50 or width_mm > 4.8 or (np.diff(separations) * pitch > .15).sum() < 2:
                continue
            center = tips[close].mean(axis=0)
            if _in_boxes(center, keep):
                continue
            guided = _in_boxes(center, hints)
            # The solid part should continue behind the cluster. A random run
            # of corners on a large empty background is not a terminal shape.
            reach = (center - contour) @ axis
            if reach.max() * pitch < width_mm * (1.0 if guided else 1.28):
                continue
            support = float((dirs[close] @ axis).mean())
            item = Candidate(label, tips[close], axis, float(width_mm), guided)
            groups.append((len(close) + support, close, item))
        for _, group, item in sorted(groups, key=lambda entry: -entry[0]):
            if used.intersection(group):
                continue
            used.update(group)
            found.append(item)
    found.sort(key=lambda item: (not item.guided, -len(item.tips), -item.span))
    return labels, found[:40]


def _discriminant(lab: np.ndarray, inside: np.ndarray, outside: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Robust local foreground/background separation, including non-skin colours."""
    fg, bg = lab[inside], lab[outside]
    if min(len(fg), len(bg)) < 35:
        return None
    fg_low, fg_center, fg_high = np.percentile(fg, [15, 50, 85], axis=0)
    bg_low, bg_center, bg_high = np.percentile(bg, [15, 50, 85], axis=0)
    delta = fg_center - bg_center
    if np.linalg.norm(delta) < 14:
        return None
    scatter = (fg_high-fg_low)**2 + (bg_high-bg_low)**2 + np.array([100., 36., 36.])
    weights = delta / scatter
    weights /= np.dot(weights, delta)
    midpoint = (fg_center + bg_center) / 2
    score = (lab - midpoint) @ weights
    # Chroma subsampling in JPEGs can fill a narrow notch that is still
    # present in luminance. A strong, consistent luminance separation can
    # veto a false foreground pixel, never admit a specular background.
    if abs(delta[0]) > 34:
        light = (lab[..., 0] - midpoint[0]) / delta[0]
        if (light[inside] > .15).mean() > .88 and (light[outside] < -.1).mean() > .66:
            fine = light - cv2.GaussianBlur(light, (0, 0), 1.25)
            score = np.minimum(score, 1.5 * (light + .28 * fine) + .025)
    p = (score[inside] > .12).mean()
    q = (score[outside] < -.12).mean()
    return score.astype(np.float32), float(min(p, q))


@dataclass
class Patch:
    region: tuple[slice, slice]
    center: np.ndarray
    axis: np.ndarray
    interior: np.ndarray
    color: np.ndarray
    separation: float
    pitch: float
    old: np.ndarray
    tips: np.ndarray
    span: float
    guided: bool

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        yy, xx = np.indices(self.interior.shape, dtype=np.float32)
        dx, dy = xx - self.center[0], yy - self.center[1]
        a, b = self.axis
        return dx*a + dy*b, -dx*b + dy*a


def _candidate_patch(
    candidate: Candidate, labels: np.ndarray, rgb: np.ndarray, gray: np.ndarray, pitch: float,
) -> Patch | None:
    """Segment only the neighbourhood of a proposed terminal contour."""
    radius = max(3., candidate.span * 1.85) / pitch
    start = np.maximum(0, np.floor(candidate.center - radius).astype(int))
    stop = np.minimum(gray.shape[::-1], np.ceil(candidate.center + radius).astype(int) + 1)
    region = np.s_[start[1]:stop[1], start[0]:stop[0]]
    inside = labels[region] == candidate.label
    fg = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    bg = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
    core = fg > max(2., min(.24 / pitch, float(fg.max()) * .57))
    surround = (bg > .31 / pitch) & (bg < 1.15 / pitch)
    lab = cv2.cvtColor(rgb[region], cv2.COLOR_RGB2LAB).astype(np.float32)
    classified = _discriminant(lab, core, surround)
    if classified is None:
        return None
    score, separation = classified
    score = cv2.GaussianBlur(np.clip(score, -.54, .54), (0, 0), max(.65, .034 / pitch))
    _, pieces = cv2.connectedComponents((score > 0).astype(np.uint8), connectivity=8)
    counts = np.bincount(pieces[core])
    counts[0] = 0
    if not counts.max():
        return None
    shape = pieces == np.argmax(counts)
    # Keep a subpixel isocontour; discard nearby unconnected highlights.
    score[~shape] = np.minimum(score[~shape], -.005)
    return Patch(region, candidate.center-start, candidate.axis, inside, score, separation, pitch,
                 gray[region], candidate.tips-start, candidate.span, candidate.guided)


@dataclass
class Outline:
    draft: np.ndarray
    source: np.ndarray
    depth: np.ndarray
    gate: float
    separation: float
    error: float
    width: float
    tip_count: int
    peaks: int


def _silhouette(values: np.ndarray) -> np.ndarray:
    # Padding closes the contour at crop edges. Edge-touching arcs are
    # deliberately excluded from the repair below.
    curves = find_contours(np.pad(values, 1, constant_values=-1.), 0.)
    if not curves:
        return np.empty((0, 2))
    return max(curves, key=len)[:, ::-1] - 1.


def _arc(loop: np.ndarray, at_end: np.ndarray) -> np.ndarray | None:
    """Return the unique distal arc between the two sides of a stable stem."""
    first = np.flatnonzero(at_end & ~np.roll(at_end, 1))
    if len(first) != 1:
        return None
    count = np.count_nonzero(at_end)
    return np.roll(loop, -int(first[0]), axis=0)[:count]


def _resample(arc: np.ndarray, pitch: float) -> np.ndarray:
    distances = np.r_[0., np.linalg.norm(np.diff(arc, axis=0), axis=1).cumsum()]
    positions = np.linspace(0., distances[-1], max(3, round(distances[-1])))
    points = np.stack([np.interp(positions, distances, axis) for axis in arc.T], axis=1)
    return ndi.gaussian_filter1d(points, max(.85, .052 / pitch), axis=0, mode="nearest")


def _projections(arc: np.ndarray, pitch: float) -> int:
    """Count separate outward lobes, not the number of anatomical fingers."""
    from scipy.signal import find_peaks

    origin = (arc[0] + arc[-1]) / 2
    radius = np.linalg.norm(arc - origin, axis=1)
    peaks, _ = find_peaks(radius, distance=max(2., .23 / pitch), prominence=.085 / pitch)
    return len(peaks)


def _outline(patch: Patch) -> Outline | None:
    if patch.separation < (.72 if patch.guided else .80):
        return None
    support = cv2.distanceTransform(patch.interior.astype(np.uint8), cv2.DIST_L2, 5)
    pixel = patch.pitch
    body = np.argwhere(support > max(2., min(.32 / pixel, support.max() * .6)))[:, ::-1]
    if not len(body):
        return None
    toward_body = _normalized(patch.center - np.median(body, axis=0))
    if toward_body @ patch.axis < .52:
        return None
    axis = _normalized(.22 * patch.axis + .78 * toward_body)
    side = np.array([-axis[1], axis[0]])
    yy, xx = np.indices(patch.old.shape, dtype=np.float32)
    depth = (patch.center[0] - xx)*axis[0] + (patch.center[1] - yy)*axis[1]
    old_loop = _silhouette(patch.interior.astype(np.float32) - .5)
    new_loop = _silhouette(patch.color)
    if min(len(old_loop), len(new_loop)) < 12:
        return None
    old_depth = (patch.center - old_loop) @ axis
    new_depth = (patch.center - new_loop) @ axis
    height, width = support.shape
    # Require both stubs to be aligned; a short, wide patch cannot match
    # a nearby line by accident just because one endpoint is close.
    first = max((patch.center - patch.tips) @ axis) * pixel
    first = max(first + .65, 1.07 * patch.span, 1.45)
    last = min(old_depth.max(), new_depth.max()) * pixel - .32
    choices = []
    for gate in np.arange(first, last, .10) / pixel:
        old = _arc(old_loop, old_depth < gate)
        new = _arc(new_loop, new_depth < gate)
        if old is None or new is None or min(len(old), len(new)) < 12:
            continue
        if any(np.any((a < 2) | (a >= (width - 2, height - 2))) for a in (old, new)):
            continue
        ends = old[[0, -1]]
        stem_width = np.linalg.norm(ends[0] - ends[1]) * pixel
        if not .42 < stem_width < 4.8 or stem_width > patch.span * 1.9:
            continue
        if ((ends[0] - ends[1]) @ side) * ((new[0] - new[-1]) @ side) < 0:
            new = new[::-1]
        offset = (ends - new[[0, -1]]) @ side
        if np.max(np.abs(offset)) * pixel > .48:
            continue
        # A real seam extends beyond the coloured tip and has ink on both sides.
        tangents = _normalized(old[[0, -1]] - old[[6, -7]])
        continuations = _normalized(new[[0, -1]] - new[[6, -7]])
        agreement = np.min((tangents * continuations).sum(axis=1))
        if agreement < .64 or np.max(continuations @ axis) > -.36:
            continue
        cost = np.linalg.norm(offset) * pixel + .24 * (1. - agreement) + .36 * (gate*pixel - first)
        choices.append((cost, gate, old, new))
    if not choices:
        return None
    _, gate, old, new = min(choices, key=lambda v: v[0])
    old = _resample(old, pixel)
    new = _resample(new, pixel)
    # The draft was sampled along the inside of the pen. The source is
    # the actual colour boundary. Their normal separation can be half a nib.
    dist = cKDTree(new).query(old)[0] * pixel
    reverse = cKDTree(old).query(new)[0] * pixel
    error = float(max(np.percentile(dist, 90), np.percentile(reverse, 90)))
    reach = np.linalg.norm(old[0] - old[-1]) * pixel
    return Outline(old, new, depth, float(gate), patch.separation, error, float(reach),
                   _projections(old, pixel), _projections(new, pixel))


@dataclass
class Contact:
    point: np.ndarray
    tangent: np.ndarray
    component: int


def _contacts(patch: Patch, erased: np.ndarray) -> list[Contact]:
    """Find every stroke entering the proposed replacement and estimate its tangent."""
    rest = (patch.old < 218) & ~erased
    rim = (cv2.dilate(erased.astype(np.uint8), None) != 0) & rest
    # Two adjacent strokes can have touching antialias fringes. Match
    # their darker cores separately without losing a wholly pale contact.
    count, groups = cv2.connectedComponents(rim.astype(np.uint8))
    hard = rim & (patch.old < 150)
    strong = np.bincount(groups[hard], minlength=count) > 0
    rim &= hard | ~strong[groups]
    count, links, _, points = cv2.connectedComponentsWithStats(rim.astype(np.uint8))
    _, components, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8))
    contacts = []
    for i in range(1, count):
        label = components[links == i].max()
        x, y, w, h, area = stats[label]
        # Expanding an erase region to the ends of the old nib is safe
        # only when the fragment ends completely inside this crop.
        if (np.hypot(w, h) * patch.pitch < .80 and area * patch.pitch**2 < .20 and x > 1 and y > 1
                and x+w < rest.shape[1]-1 and y+h < rest.shape[0]-1):
            erased[components == label] = True
            continue
        distance = cv2.distanceTransform((links != i).astype(np.uint8), cv2.DIST_L2, 5) * patch.pitch
        spoke = (components == label) & (distance > .20) & (distance < .48)
        tangent = np.zeros(2)
        if spoke.any():
            tangent = _normalized(points[i] - np.argwhere(spoke)[:, ::-1].mean(axis=0))
        contacts.append(Contact(points[i], tangent, int(label)))
    return contacts


def _join(a: Contact, b: Contact) -> np.ndarray:
    """A cubic continuation, with equal end tangents for adjacent contours."""
    length = np.linalg.norm(b.point - a.point)
    t = np.linspace(0., 1., max(8, int(2 * length)))[:, None]
    start = a.point - .8 * a.tangent
    end = b.point - .8 * b.tangent
    first = start + a.tangent * length * .32
    last = end + b.tangent * length * .32
    return (1-t)**3 * start + 3*(1-t)**2*t * first + 3*(1-t)*t*t * last + t**3 * end


def _background(contacts: list[Contact], source: np.ndarray, pitch: float) -> list[np.ndarray] | None:
    """Continue opposed background strands behind the object, not into its notches."""
    paths = []
    # Match all opposed tangents before closing nearby parallel edges.
    # Scan order changes under rotation and must not decide the pairing.
    while len(contacts) > 1:
        fits = []
        for i, a in enumerate(contacts):
            for j in range(i + 1, len(contacts)):
                b = contacts[j]
                vector = _normalized(b.point - a.point)
                match = min(a.tangent @ vector, -b.tangent @ vector)
                if match > .76 and np.linalg.norm(a.point - b.point) * pitch < 4.6:
                    fits.append((match, i, j))
        if not fits:
            break
        _, i, j = max(fits)
        b, a = contacts.pop(j), contacts.pop(i)
        paths.append(_join(a, b))
    while contacts:
        a = contacts.pop(0)
        # Two nearby edges of a ribbon terminate together. Keep their
        # original entry points and do not run parallel lines into the tips.
        parallel = [(np.linalg.norm(b.point - a.point), i) for i, b in enumerate(contacts)
                    if a.component == b.component and a.tangent @ b.tangent > .64]
        group = [a]
        if parallel and min(parallel)[0] * pitch < .50:
            group.append(contacts.pop(min(parallel)[1]))
        vectors = source - np.mean([item.point for item in group], axis=0)
        distances = np.linalg.norm(vectors, axis=1) * pitch
        forward = _normalized(vectors) @ _normalized(sum(item.tangent for item in group))
        point = np.argmin(distances + 3. * (1. - forward))
        direction = _normalized(vectors[point])
        # A longer extension is only allowed for a nearly straight continuation.
        minimum = .92 if len(group) == 1 and distances[point] > 1.25 else .4
        if distances[point] > 3. or min(item.tangent @ direction for item in group) < minimum:
            return None
        dest = Contact(source[point], -direction, 0)
        paths.extend(_join(item, dest) for item in group)
    return paths


def _stroke(shape: tuple[int, int], paths: list[np.ndarray], width: float) -> np.ndarray:
    """Rasterize PCB centre lines at fine pitch for the existing Bézier tracer."""
    scale = 6
    layer = np.full((shape[0]*scale, shape[1]*scale), 255, np.uint8)
    for line in paths:
        samples = np.rint((line + .5) * scale - .5).astype(np.int32)
        cv2.polylines(layer, [samples], False, 0, max(2, round(width*scale)-1), cv2.LINE_8)
    return cv2.resize(layer, shape[::-1], interpolation=cv2.INTER_AREA)


def _replace(patch: Patch, outline: Outline) -> tuple[np.ndarray, np.ndarray] | None:
    # Only a terminal, not a split through an eye or the interior of a garment.
    if (outline.peaks < 3 or outline.tip_count < 3 or outline.peaks > 8
            or outline.peaks < outline.tip_count - 1
            or outline.width > patch.span * (1.35 if patch.guided else 1.16)
            or outline.error < (.29 if patch.guided else .48)
            or outline.error > min(3., patch.span * 1.05)
            or not .49 < len(outline.source)/len(outline.draft) < 1.60):
        return None
    old, new, pixel = outline.draft, outline.source.copy(), patch.pitch
    pad = max(3, round(.21/pixel))
    hull = cv2.convexHull(np.rint(np.vstack([old, new])).astype(np.int32))
    fill = np.zeros(patch.old.shape, np.uint8)
    cv2.fillConvexPoly(fill, hull, 1)
    rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad*2+1, pad*2+1))
    erased = (cv2.dilate(fill, rim) > 0) & (outline.depth < outline.gate)
    if (erased[0].any() or erased[:, 0].any() or erased[-1].any() or erased[:, -1].any()
            or erased.sum() * pixel**2 > 39.):
        return None
    contacts = _contacts(patch, erased)
    if not 2 <= len(contacts) <= 8:
        return None
    anchors = []
    for end in (0, -1):
        distances = [np.linalg.norm(link.point - old[end]) for link in contacts]
        if min(distances)*pixel > .28:
            return None
        anchors.append(contacts.pop(int(np.argmin(distances))))
    # Blend onto real ink centres over the final part of the contour.
    for direction, link in zip((1, -1), anchors):
        view = new[::direction]
        distance = np.r_[0., np.linalg.norm(np.diff(view, axis=0), axis=1).cumsum()]
        weight = np.clip(1. - distance * pixel / .84, 0., 1.)
        weight *= weight * (3. - 2. * weight)
        offset = link.point - view[0]
        if np.linalg.norm(offset) * pixel > .46:
            return None
        view += weight[:, None] * offset
    others = _background(contacts.copy(), new, pixel)
    if others is None:
        return None
    # Account for the native tracer's 218/255 coverage threshold. Use a
    # slightly lighter nib on subordinate strokes than on the silhouette.
    nib = max(1.45, .136 / pixel - .78)
    figure = _stroke(patch.old.shape, [new], nib)
    if others:
        background = _stroke(patch.old.shape, others, max(1.42, nib * .89))
        foreground = np.zeros_like(background)
        cv2.fillPoly(foreground, [np.rint(new).astype(np.int32)], 1)
        background[foreground > 0] = 255
        figure = np.minimum(figure, background)
    corrected = patch.old.copy()
    corrected[erased] = figure[erased]
    # Reject if a surviving boundary stroke would end loose or if a stray
    # piece of ink was created inside the replacement.
    halo = cv2.dilate(erased.astype(np.uint8), None) != 0
    fixed = halo & ~erased
    for cutoff, connectivity in ((150, 8), (218, 8), (218, 4)):
        before = ((patch.old < cutoff) & halo).astype(np.uint8)
        after = ((corrected < cutoff) & halo).astype(np.uint8)
        old_count, old_labels = cv2.connectedComponents(before, connectivity=connectivity)
        n, new_labels = cv2.connectedComponents(after, connectivity=connectivity)
        if n < 2 or not set(range(1, n)).issubset(set(new_labels[fixed])):
            return None
        # Never erase a separate detail such as a jewel inside a contour.
        missing = set(range(1, old_count)) - set(old_labels[fixed])
        if any(np.count_nonzero(old_labels == idx) * pixel**2 > .016 for idx in missing):
            return None
        for idx in np.unique(old_labels[fixed]):
            if idx and len(np.unique(new_labels[fixed & (old_labels == idx)])) > 1:
                return None
    return corrected, erased


# Re-rendering, switching materials and inspecting a proof often query the
# same immutable inputs. Keep only a few recent ink layers in process memory.
_CACHE: OrderedDict[bytes, tuple[np.ndarray, dict]] = OrderedDict()
_LOCK = Lock()


def _raster_boxes(shape: tuple[int, int], boxes: list[np.ndarray]) -> np.ndarray:
    result = np.zeros(shape, bool)
    for a, b, c, d in boxes:
        result[int(b):math.ceil(d), int(a):math.ceil(c)] = True
    return result


def _box(points: np.ndarray, shape: tuple[int, int], pad: float) -> list[float]:
    wh = np.array(shape[::-1])
    rect = np.vstack([points.min(axis=0) - pad, points.max(axis=0) + pad]) / wh
    return rect.clip(0., 1.).round(6).ravel().tolist()


def _overlaps(rect: list[float], regions: list[dict]) -> bool:
    left, top, right, bottom = rect
    for item in regions:
        x, y, r, b = item["rect"]
        w = min(right, r) - max(left, x)
        h = min(bottom, b) - max(top, y)
        if w > 0 and h > 0 and w*h > .18 * min((r-x)*(b-y), (right-left)*(bottom-top)):
            return True
    return False


def _strongest_areas(
    weights: np.ndarray, pitch: float, regions: list[dict], kind: str, limit: int,
) -> None:
    """Rank areas for review only. A low edge score must never delete ink."""
    if not weights.any() or not limit:
        return
    size = np.array(weights.shape[::-1])
    scale = max(1., max(size) / 720.)
    sample = cv2.resize(weights, tuple(np.maximum(1, np.rint(size/scale).astype(int))),
                        interpolation=cv2.INTER_AREA)
    span = max(6, round(2.45 / (pitch * scale)))
    local = cv2.boxFilter(sample, -1, (2 * span + 1, 2 * span + 1), borderType=cv2.BORDER_CONSTANT)
    for _ in range(16):
        _, maximum, _, (x, y) = cv2.minMaxLoc(local)
        if maximum < (.009 if kind == "crowded" else .024):
            break
        center = np.array([x+.5, y+.5]) * scale
        radius = np.array([3.55, 2.58]) / pitch
        rect = _box(np.array([center - radius, center + radius]), weights.shape, 0.)
        cv2.circle(local, (x, y), 2 * span, 0., -1)
        if not _overlaps(rect, regions):
            regions.append({"kind": kind, "rect": rect})
            limit -= 1
            if limit == 0:
                break


def _visual_checks(
    rgb: np.ndarray, gray: np.ndarray, adjusted: np.ndarray, pitch: float,
    regions: list[dict], zones: list[dict],
) -> None:
    """Add semantic landmarks and ambiguous details even when no edit was safe."""
    for kind in ("contour", "simplify", "keep"):
        for zone in zones:
            rect = list(zone["rect"])
            if zone["kind"] == kind and not _overlaps(rect, regions):
                regions.append({"kind": "review" if kind == "contour" else kind, "rect": rect})
    # Bright colour boundaries count as well as dark edges.  These distances
    # only rank inspection tiles, not the correctness of anatomy.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    blurred = cv2.GaussianBlur(lab, (5, 5), .87)
    edges = cv2.Canny(blurred, 22, 57, L2gradient=True)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    error = np.clip((distance * pitch - .24) / .56, 0., 1.) * (adjusted < 160)
    if edges.any():
        _strongest_areas(error, pitch, regions, "review", 2)
    changed = ((gray < 218) & (adjusted >= 218)).astype(np.float32)
    _strongest_areas(changed, pitch, regions, "crowded", 3)
    if len(regions) < 3:
        _strongest_areas((gray < 180).astype(np.float32), pitch, regions, "detail", 3-len(regions))


def guard_ink(
    source_rgb: np.ndarray, gray: np.ndarray, pitch_mm: float, mode: str, zones: list[dict],
) -> tuple[np.ndarray, dict]:
    """Return a derived source-space ink layer for all three fabrication paths."""
    if mode not in ("off", "balanced", "contour") or not math.isfinite(pitch_mm) or pitch_mm <= 0:
        raise ValueError("无效的线稿校正参数。")
    if (source_rgb.ndim != 3 or source_rgb.shape[2] != 3 or gray.ndim != 2 or
            source_rgb.dtype != np.uint8 or gray.dtype != np.uint8 or not gray.size):
        raise ValueError("轮廓校正需要彩色原画和单通道精绘稿。")
    report = dict(checked=False, restored=0, flagged=0, crowded=0, regions=[], notice="")
    if mode == "off":
        return gray.copy(), report
    if (not .010 <= pitch_mm <= .16 or min(gray.shape) < 40 or gray.size > 10_000_000
            or min(source_rgb.shape[:2]) < 24):
        report["notice"] = "当前取样精度不适合自动校正，保留原稿。"
        return gray.copy(), report
    digest = hashlib.blake2b(digest_size=20)
    digest.update(repr((gray.shape, source_rgb.shape, mode, pitch_mm, zones)).encode())
    for pixels in (source_rgb, gray):
        digest.update(np.ascontiguousarray(pixels))
    key = digest.digest()
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            return cached[0].copy(), copy.deepcopy(cached[1])

    source = cv2.resize(source_rgb, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    output = gray.copy()
    protected = _raster_boxes(gray.shape, _zones(zones, "keep", gray.shape))
    regions = []
    uncertain = []
    # Contour geometry is measured as a percentage of the source's long
    # edge. The physical board pitch is used only for spacing after this.
    fraction = 100. / max(gray.shape)
    labels, candidates = _candidates(gray, fraction, zones)
    for candidate in candidates:
        patch = _candidate_patch(candidate, labels, source, gray, fraction)
        if patch is None:
            continue
        outline = _outline(patch)
        if outline is None:
            continue
        proposal = _replace(patch, outline)
        if proposal is None:
            if (outline.error > .45 and outline.tip_count >= 3 and outline.width < patch.span * 1.3
                    and outline.tip_count <= 8):
                points = np.vstack((outline.draft, outline.source))
                points += np.array([patch.region[1].start, patch.region[0].start])
                uncertain.append({"kind": "review", "rect": _box(points, gray.shape, .52/fraction),
                                  "offset_mm": round(outline.error * pitch_mm / fraction, 3)})
            continue
        updated, area = proposal
        if (protected[patch.region] & area).any():
            continue
        # Large area changes are a reason to ask for visual review, never
        # a reason to rewrite the entire drawing.
        corner = np.array([patch.region[1].start, patch.region[0].start])
        rect = _box(np.argwhere(area)[:, ::-1] + corner, gray.shape, .45 / fraction)
        if _overlaps(rect, regions):
            continue
        regions.append({"kind": "restored", "rect": rect, "separation": round(outline.separation, 3),
                        "draft_lobes": outline.tip_count, "source_lobes": outline.peaks,
                        "offset_mm": round(outline.error * pitch_mm / fraction, 3)})
        protected[patch.region] |= area
        np.copyto(output[patch.region], updated, where=area)
    del labels
    report["restored"] = len(regions)
    for alert in sorted(uncertain, key=lambda item: -item["offset_mm"])[:2]:
        if not _overlaps(alert["rect"], regions):
            regions.append(alert)
    if mode == "balanced":
        from .ink_spacing import ease_dense_ink
        focus = _zones(zones, "simplify", gray.shape)
        if focus:
            protected |= ~_raster_boxes(gray.shape, focus)
        output, metrics = ease_dense_ink(output, pitch_mm, protected)
        report["crowded"] = metrics["crowded"]
        report["spacing"] = metrics
    _visual_checks(source, gray, output, pitch_mm, regions, zones)
    report["checked"] = True
    report["regions"] = regions[:8]
    report["flagged"] = sum(1 for item in report["regions"] if item["kind"] == "review")
    report["notice"] = ("请对照原图检查标记处的轮廓和遮挡。" if report["flagged"] else
                        "局部抽查不判断手指数量或人物表情。")
    with _LOCK:
        _CACHE[key] = output.copy(), copy.deepcopy(report)
        while len(_CACHE) > 4:
            _CACHE.popitem(last=False)
    return output, report


def review_sheet(
    source_rgb: np.ndarray, gray: np.ndarray, pitch_mm: float, mode: str, zones: list[dict],
) -> bytes:
    """A same-frame proof. The third column is input ink, before board alignment."""
    from PIL import ImageDraw, ImageFont

    corrected, report = guard_ink(source_rgb, gray, pitch_mm, mode, zones)
    if mode == "off":
        _, report = guard_ink(source_rgb, gray, pitch_mm, "contour", zones)
    regions = report["regions"]
    if not regions:
        regions = [{"kind": "detail", "rect": [0., 0., 1., 1.]}]
    try:
        heading = ImageFont.truetype("msyhbd.ttc", 26)
        body = ImageFont.truetype("msyh.ttc", 19)
        names = ["原画", "AI 精绘稿", "校正后 · 上板前" if mode != "off" else "保留原稿"]
        labels = {"restored": "轮廓校正", "review": "待复核", "keep": "保护区",
                  "crowded": "局部减密", "simplify": "指定减密区", "detail": "细节"}
    except OSError:
        try:
            heading = ImageFont.truetype("DejaVuSans.ttf", 24)
            body = ImageFont.truetype("DejaVuSans.ttf", 17)
        except OSError:
            heading = body = ImageFont.load_default()
        names = ["Source", "AI draft", "Adjusted ink" if mode != "off" else "Original ink"]
        labels = {"restored": "Contour", "review": "Review", "keep": "Protected", "crowded": "Spacing",
                  "simplify": "Spacing", "detail": "Detail"}
    width, height, margin = 475, 271, 16
    row_step = height + 51
    page = Image.new("RGB", ((width+margin)*3 + margin, 73 + row_step*len(regions)), "#141b25")
    draw = ImageDraw.Draw(page)
    sources = (Image.fromarray(source_rgb), Image.fromarray(gray), Image.fromarray(corrected))
    for i, label in enumerate(names):
        draw.text((margin+(width+margin)*i, 15), label, font=heading, fill="#f8f9fb" if i < 2 else "#f7cb73")
    size = np.asarray(gray.shape[::-1])
    for index, item in enumerate(regions):
        y = 65 + index*row_step
        left, top, right, bottom = item["rect"]
        center = np.array([(left+right)/2, (top+bottom)/2])
        extent = max((bottom-top)*size[1], (right-left)*size[0]/(width/height), 12.)
        span = np.minimum(1., extent*np.array([width/height, 1.])/size)
        start = np.maximum(0., np.minimum(1. - span, center - span/2))
        end = start + span
        label = labels[item["kind"]] if mode != "off" else labels["detail"]
        location = f"   x {center[0]*100:.1f}%    y {center[1]*100:.1f}%"
        draw.text((margin, y), label+location, font=body, fill="#bbcadb")
        draw.line((margin+310, y+15, page.width-margin, y+15), fill="#354556")
        scale = min(width/(span[0]*size[0]), height/(span[1]*size[1]))
        display = tuple(np.maximum(1, np.rint(span*size*scale).astype(int)))
        for i, image in enumerate(sources):
            crop = tuple(np.r_[start, end] * np.tile(image.size, 2))
            tile = image.resize(display, Image.Resampling.BICUBIC, box=crop)
            x = margin + (width+margin)*i + (width-tile.width)//2
            page.paste(tile, (x, y+34+(height-tile.height)//2))
    output = BytesIO()
    page.save(output, format="PNG", compress_level=3)
    return output.getvalue()
