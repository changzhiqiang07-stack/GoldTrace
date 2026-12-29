"""Extract top-left-origin, millimetre ENIG vectors from the segmentation image."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point as GeometryPoint, Polygon
from skimage.morphology import skeletonize

from .models import BoardGeometry, GoldLineResult, GoldPolyline, ProcessConfig, SegmentationResult


def _flow(lab: np.ndarray, skin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packed unit normals, anisotropy and color gradient of the Lab tensor."""
    dx = cv2.Scharr(lab, cv2.CV_32F, 1, 0, scale=1 / 32)
    dy = cv2.Scharr(lab, cv2.CV_32F, 0, 1, scale=1 / 32)
    weights = np.array([[1, 0.55, 0.55]], np.float32)
    xx = cv2.transform(dx * dx, weights)
    yy = cv2.transform(dy * dy, weights)
    xy = cv2.transform(dx * dy, weights)
    trace = xx + yy
    # Averaging raw tensors weights each doubled-angle director by its
    # gradient energy. Opposite signs reinforce each other across ink lines.
    weight = 1 / np.sqrt(4 + trace)
    tensor = cv2.merge((weight * trace, weight * (xx - yy), (2 * weight) * xy))
    # pyrDown prefilters at sigma ~1 px. The remaining blur on the half
    # grid brings the initial scale to 1.6 px in artwork coordinates.
    half = cv2.pyrDown(tensor)
    local = cv2.GaussianBlur(half, (0, 0), np.sqrt(1.6**2 - 1) / 2)
    diffused = local
    for _ in range(2):
        diffused = cv2.GaussianBlur(diffused, (0, 0), 1.0)
    energy, u, v = cv2.split(diffused)
    coherence = np.minimum(cv2.magnitude(u, v) / (energy + 1e-6), 1)
    # Interpolate directors, not signed normals, back onto the exact board grid.
    _, fu, fv = cv2.split(local)
    local_weight = 0.35 + 3 * cv2.pyrDown(skin)
    director = cv2.merge((u + local_weight * fu, v + local_weight * fv, coherence))
    u, v, coherence = cv2.split(cv2.pyrUp(director, dstsize=(lab.shape[1], lab.shape[0])))
    if skin.any():
        fe, fx, fy = cv2.split(cv2.GaussianBlur(tensor, (5, 5), 0.8))
        anchor = 12 * skin * cv2.magnitude(u, v) / (1 + fe)
        u += anchor * fx
        v += anchor * fy
    nx, ny = cv2.polarToCart(None, 0.5 * cv2.phase(u, v))
    return cv2.merge((nx, ny)), coherence, np.sqrt(trace)


def _sample(src: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return cv2.remap(src, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _ridge(response: np.ndarray, pos: np.ndarray, normal: np.ndarray, rows: slice) -> np.ndarray:
    ahead = _sample(response, pos + normal)
    behind = _sample(response, pos - normal)
    center = response[rows]
    return np.where((center >= ahead) & (center > behind), center, 0)


def _dog_kernels() -> tuple[np.ndarray, np.ndarray]:
    narrow = cv2.getGaussianKernel(9, 1.0, cv2.CV_32F).ravel()
    wide = cv2.getGaussianKernel(9, 1.6, cv2.CV_32F).ravel()
    kernel = 0.985 * wide - narrow
    # A wider DoG handles ink whose flat bottom spans most of the 9 taps.
    # The two outer quadrature weights each represent two pixels.
    offsets = np.array([-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6], np.float32)
    measure = np.array([2, 1.5, 1, 1, 1, 1, 1, 1, 1, 1.5, 2], np.float32)
    core = measure * np.exp(-0.5 * (offsets / 1.7)**2)
    surround = measure * np.exp(-0.5 * (offsets / 2.72)**2)
    broad_kernel = 0.985 * surround / surround.sum() - core / core.sum()
    return kernel, broad_kernel


_DOG, _BROAD_DOG = _dog_kernels()


def _valleys(light: np.ndarray, center: np.ndarray, pos: np.ndarray, normal: np.ndarray) -> np.ndarray:
    dog = _DOG[4] * center
    broad = _BROAD_DOG[5] * center
    shoulders = np.zeros_like(center)
    for j, s in enumerate((1, 2, 3, 4, 6), start=6):
        left = _sample(light, cv2.addWeighted(pos, 1, normal, -s, 0))
        right = _sample(light, cv2.addWeighted(pos, 1, normal, s, 0))
        pair = left + right
        broad += _BROAD_DOG[j] * pair
        if s <= 4:
            dog += _DOG[4 + s] * pair
        shoulders += np.maximum(0, np.minimum(left, right) - center)
    # The narrow DoG can be bimodal across broad, flat-bottomed ink. The
    # two-sided shoulder sum selects its centre; a single step scores zero.
    dark = np.maximum(0, np.maximum(10 * dog, 8 * broad))
    return np.minimum(dark, 0.25 * shoulders)


def _along_flow(response: np.ndarray, tangent: np.ndarray, pos: np.ndarray,
                rows: slice) -> np.ndarray:
    """Integrate bilinearly along curved streamlines in both directions."""
    total = response[rows].copy()
    weights = (0.90, 0.65, 0.38)
    for sign in (-1, 1):
        step = sign * tangent[rows]
        point = pos + step
        for i, weight in enumerate(weights):
            total += weight * _sample(response, point)
            if i + 1 < len(weights):
                direction = cv2.remap(tangent, point, None, cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_REPLICATE)
                # Orient each new director toward the previous step.
                flip = np.einsum("ijk,ijk->ij", step, direction) < 0
                step = direction
                np.negative(step, out=step, where=flip[..., None])
                point += step
    return total / (1 + 2 * sum(weights))


def _responses(seg: SegmentationResult, config: ProcessConfig, board: BoardGeometry
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = (board.width_px, board.height_px)

    def aligned(image: np.ndarray) -> np.ndarray:
        if image.shape[:2] == size[::-1]:
            return image
        interpolation = cv2.INTER_AREA if image.shape[1] > size[0] else cv2.INTER_LINEAR
        return cv2.resize(image, size, interpolation=interpolation)

    rgb = aligned(seg.smoothed_rgb)
    sal = aligned(seg.saliency_map)
    skin = aligned(seg.skin_guard_map)
    h, w = sal.shape
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    light = cv2.extractChannel(lab, 0)
    pos = np.empty((h, w, 2), np.float32)
    pos[..., 0] = np.arange(w, dtype=np.float32)
    pos[..., 1] = np.arange(h, dtype=np.float32)[:, None]
    normal = np.empty_like(pos)
    coh, gradient, ink, step, response = (np.empty_like(light) for _ in range(5))

    def field(rows: slice) -> None:
        # Halo spans both diffusion passes; even starts align the tensor pyramid.
        lo = max(0, (rows.start - 32) // 2 * 2)
        hi = min(h, rows.stop + 32)
        n, c, g = _flow(lab[lo:hi], skin[lo:hi])
        inner = slice(rows.start - lo, rows.stop - lo)
        normal[rows], coh[rows], gradient[rows] = n[inner], c[inner], g[inner]

    def across(rows: slice) -> None:
        ink[rows] = _valleys(light, light[rows], pos[rows], normal[rows])
        step[rows] = _ridge(gradient, pos[rows], normal[rows], rows)

    def fuse(rows: slice) -> None:
        # Only inspect genuine gradient maxima. Test along their own normal
        # so an intersecting ornament cannot knock a hole in a silhouette.
        eligible = (coh[rows] > 0.45) & (step[rows] >= 2)
        y, x = np.nonzero(eligible)
        y += rows.start
        n = normal[y, x]
        nearby = ink[y, x]
        for s in (-4, -2, 2, 4):
            sx = np.clip(x + np.rint(s * n[:, 0]).astype(np.intp), 0, w - 1)
            sy = np.clip(y + np.rint(s * n[:, 1]).astype(np.intp), 0, h - 1)
            np.maximum(nearby, ink[sy, sx], out=nearby)
        value = step[y, x]
        eligible[eligible] = nearby <= np.maximum(2, 0.62 * value)
        step[rows] = np.maximum(ink[rows], np.where(eligible, 1.6 * step[rows], 0))

    def along(rows: slice) -> None:
        response[rows] = _along_flow(step, tangent, pos[rows], rows)

    def suppress(rows: slice) -> None:
        step[rows] = _ridge(response, pos[rows], normal[rows], rows)

    # Dark ink can have a low skin score even when both flanks are skin.
    skin_near = cv2.dilate(skin, None, iterations=2)
    focal = np.zeros((h, w), np.uint8)

    def weight_ridges(rows: slice) -> None:
        y, x = np.nonzero(step[rows])
        y += rows.start
        c, s, b = coh[y, x], sal[y, x], boundary[y, x]
        gain = 0.35 + 0.65 * np.power(c, 1.2)
        gain *= 1 + config.subject_focus * (0.26 * s + 0.50 * b
                                            - 0.65 * (1 - s) * (1 - config.gold_detail_level))
        if config.protect_smooth_skin:
            crisp = np.minimum(1, ink[y, x] / 5) * c
            region = (skin_near[y, x] > 0.55) & (s > 0.55) & (c > 0.45)
            focal[y, x] = region.astype(np.uint8) + (region & (ink[y, x] > 3.5))
            gain *= 1 + skin[y, x] * (1.7 * crisp - 0.65 * np.maximum(0, 1 - response[y, x] / 12))
        gain *= np.clip(1.25 / (0.85 + 0.12 * local[y, x]), 0.60, 1.40)
        step[y, x] *= gain

    # Dense tensor work and fine remaps have different cache footprints.
    # Each phase writes disjoint row ranges and finishes before its consumer.
    field_rows = [slice(i, min(i + 192, h)) for i in range(0, h, 192)]
    blocks = [slice(i, min(i + 32, h)) for i in range(0, h, 32)]
    workers = min(4, len(field_rows)) if h * w >= 200_000 else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        dispatch = pool.map if workers > 1 else map
        list(dispatch(field, field_rows))
        list(dispatch(across, blocks))
        list(dispatch(fuse, field_rows))
        tangent = cv2.transform(normal, np.array([[0, -1], [1, 0]], np.float32))
        list(dispatch(along, blocks))
        list(dispatch(suppress, field_rows))
        gx = cv2.Scharr(sal, cv2.CV_32F, 1, 0, scale=1 / 16)
        gy = cv2.Scharr(sal, cv2.CV_32F, 0, 1, scale=1 / 16)
        boundary = cv2.dilate(np.minimum(1, 2 * cv2.magnitude(gx, gy)), None)
        local = cv2.blur(response, (31, 31))
        list(dispatch(weight_ridges, field_rows))
    return step, sal, boundary, focal


def _hysteresis(response: np.ndarray, focal: np.ndarray, config: ProcessConfig) -> np.ndarray:
    detail, sensitivity = config.gold_detail_level, config.gold_line_sensitivity
    floor = 1.0 + 4.5 * (1 - sensitivity) + 3 * (1 - detail)
    signals = response[response >= floor]
    if not signals.size:
        return np.zeros(response.shape, bool)
    high = max(floor, float(np.percentile(signals, np.clip(111 - 64 * detail - 18 * sensitivity, 15, 99))))
    low = max(0.22 * floor, high * (0.14 - 0.07 * detail))
    weak = (response >= low) | ((focal != 0) & (response >= 0.55 * low))
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    seeded = np.zeros(count, bool)
    strong = (response >= high) | ((focal == 2) & (response >= max(floor, 0.25 * high)))
    seeded[labels[strong]] = True
    seeded[0] = False
    return seeded[labels]


def _inside_board(board: BoardGeometry, inset: float) -> Polygon:
    """Physical centreline domain after edge, corner and drill clearances."""
    w, h = board.width_mm, board.height_mm
    if 2 * inset >= min(w, h):
        return Polygon()
    r = max(0.0, min(board.corner_radius_mm, w / 2, h / 2) - inset)
    corners = ((w - inset - r, h - inset - r), (inset + r, h - inset - r),
               (inset + r, inset + r), (w - inset - r, inset + r))
    vertices = []
    for i, center in enumerate(corners):
        theta = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 33)
        vertices.extend(center + r * np.column_stack((np.cos(theta), np.sin(theta))))
    domain = Polygon(vertices)
    for hole in board.holes:
        # Circumscribe the prohibited circle (chord error < 0.002 mm at 5 mm).
        radius = (hole.diameter_mm / 2 + inset) / np.cos(np.pi / 128)
        domain = domain.difference(GeometryPoint(hole.x_mm, hole.y_mm).buffer(radius, quad_segs=32))
    return domain


_NEIGHBORS = ((0, 1), (1, 1), (1, 0), (1, -1),
              (0, -1), (-1, -1), (-1, 0), (-1, 1))


def _bridge_tips(skeleton: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Extend a ridge tip across a small NMS gap only along matching artwork."""
    sk = np.pad(skeleton.astype(np.uint8), 6)
    counts = cv2.filter2D(sk, -1, np.ones((3, 3), np.uint8))
    y, x = np.nonzero((sk != 0) & (counts == 2))
    if not len(x):
        return skeleton
    h, w = skeleton.shape
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    color = np.pad(rgb, ((6, 6), (6, 6), (0, 0)), mode="edge")
    for dy, dx in _NEIGHBORS:
        # A two-pixel run behind the tip establishes an outward direction.
        aligned = (sk[y - dy, x - dx] != 0) & (sk[y - 2 * dy, x - 2 * dx] != 0)
        yy0, xx0 = y[aligned], x[aligned]
        base = color[yy0, xx0].astype(np.int16)
        active = np.ones(len(base), bool)
        for d in range(1, 5):
            yy, xx = yy0 + d * dy, xx0 + d * dx
            active &= np.max(np.abs(color[yy, xx] - base), axis=1) <= 32
            hit = active & (sk[yy, xx] != 0)
            if d > 1 and hit.any():
                for j in range(1, d):
                    sk[yy0[hit] + j * dy, xx0[hit] + j * dx] = 1
            active &= ~hit
    return sk[6:-6, 6:-6] != 0


def _trace(skeleton: np.ndarray) -> list[np.ndarray]:
    """Contract junction clusters, walk through each degree-two pixel once."""
    sk = np.pad(skeleton, 1)
    stride = sk.shape[1]
    flat = np.flatnonzero(sk)
    if not len(flat):
        return []
    ids = np.zeros(sk.size, np.int32)
    ids[flat] = np.arange(len(flat), dtype=np.int32)
    rows, cols = [], []
    for off in (1, stride, stride - 1, stride + 1):
        connected = sk.flat[flat + off]
        if off in (stride - 1, stride + 1):
            # A diagonal across an occupied orthogonal corner is a shortcut.
            connected &= ~(sk.flat[flat + stride] | sk.flat[flat + off - stride])
        rows.append(np.flatnonzero(connected))
        cols.append(ids[flat[connected] + off])
    a, b = np.concatenate(rows), np.concatenate(cols)
    degree = np.bincount(np.r_[a, b], minlength=len(flat))
    hubs = degree >= 3
    if hubs.any():
        neighbors = np.bincount(np.r_[a[hubs[b]], b[hubs[a]]], minlength=len(flat))
        hubs |= (degree == 2) & (neighbors == 2)
        hub_pixels = flat[hubs]
        grid = np.zeros(sk.shape, np.uint8)
        grid.flat[hub_pixels] = 1
        _, labels, _, centers = cv2.connectedComponentsWithStats(grid, connectivity=8)
        group = labels.flat[hub_pixels]
        hy, hx = np.divmod(hub_pixels, stride)
        variance = (hx - centers[group, 0])**2 + (hy - centers[group, 1])**2
        order = np.lexsort((hub_pixels, variance, group))
        first = order[np.r_[True, np.diff(group[order]) != 0]]
        representative = np.arange(len(flat))
        representative[hubs] = ids[hub_pixels[first]][group - 1]
        a, b = representative[a], representative[b]
        # Multiple boundary pixels may now describe the same undirected edge.
        unique = np.unique(np.minimum(a, b) * np.int64(len(flat)) + np.maximum(a, b))
        a, b = np.divmod(unique, len(flat))
        keep = a != b
        a, b = a[keep], b[keep]
        degree = np.bincount(np.r_[a, b], minlength=len(flat))

    # At degree two the next neighbor is prev XOR (neighbor1 XOR neighbor2).
    # Dense integer lists avoid allocating a Python set for every ridge pixel.
    xor = np.zeros(len(flat), np.int32)
    np.bitwise_xor.at(xor, a, b.astype(np.int32))
    np.bitwise_xor.at(xor, b, a.astype(np.int32))
    successor = xor.tolist()
    regular = (degree == 2).tolist()
    seen = bytearray(len(flat))
    paths: list[np.ndarray] = []
    coords = np.column_stack((flat % stride - 1, flat // stride - 1))

    def walk(start: int, head: int) -> None:
        path = [start]
        seen[start] = 1
        prev, curr = start, head
        while regular[curr] and not seen[curr]:
            seen[curr] = 1
            path.append(curr)
            prev, curr = curr, prev ^ successor[curr]
        path.append(curr)
        paths.append(coords[path])

    for starts, heads in ((a, b), (b, a)):
        free = degree[starts] != 2
        for start, head in zip(starts[free].tolist(), heads[free].tolist()):
            if (regular[head] and not seen[head]) or (not regular[head] and start < head):
                walk(start, head)
    for start, head in zip(a.tolist(), b.tolist()):
        if regular[start] and not seen[start]:
            walk(start, head)
    return paths


End = tuple[int, int]  # branch and side (0=start, 1=end)
Point = tuple[int, int]


def _incidence(paths: list[np.ndarray]) -> dict[Point, list[End]]:
    nodes: dict[Point, list[End]] = defaultdict(list)
    for i, path in enumerate(paths):
        for side, p in enumerate((path[0], path[-1])):
            nodes[(int(p[0]), int(p[1]))].append((i, side))
    return nodes


def _length(path: np.ndarray, closed: bool = False) -> float:
    return cv2.arcLength(path.astype(np.float32, copy=False), closed)


def _join(paths: list[np.ndarray], nodes: dict[Point, list[End]], tangents: bool
          ) -> list[np.ndarray]:
    pairs: dict[End, End] = {}
    for ends in nodes.values():
        if len(ends) == 2:
            a, b = ends
            if a[0] != b[0]:
                pairs[a], pairs[b] = b, a
        elif tangents and len(ends) >= 3:
            outward: dict[End, np.ndarray] = {}
            for i, side in ends:
                path = paths[i] if side == 0 else paths[i][::-1]
                if np.array_equal(path[0], path[-1]):
                    continue
                vector = path[min(5, len(path) - 1)] - path[0]
                outward[i, side] = vector / max(1, np.linalg.norm(vector))
            angles = [(-float(outward[a] @ outward[b]), a, b)
                      for a, b in combinations(outward, 2)]
            for alignment, a, b in sorted(angles, reverse=True):
                if alignment > 0.5 and a not in pairs and b not in pairs:
                    pairs[a], pairs[b] = b, a
    if not pairs:
        return paths
    merged: list[np.ndarray] = []
    visited: set[int] = set()
    # Start open chains at their free ends; the second pass picks up rings.
    ends = [(i, side) for i in range(len(paths)) for side in (0, 1)]
    for start in [*(end for end in ends if end not in pairs), *ends]:
        end: End | None = start
        pieces: list[np.ndarray] = []
        while end is not None and end[0] not in visited:
            i, side = end
            visited.add(i)
            path = paths[i] if side == 0 else paths[i][::-1]
            pieces.append(path[1:] if pieces else path)
            end = pairs.get((i, 1 - side))
        if pieces:
            merged.append(pieces[0] if len(pieces) == 1 else np.concatenate(pieces))
    return merged


def _prune_and_merge(paths: list[np.ndarray], limit_px: float
                     ) -> tuple[list[np.ndarray], set[Point], int]:
    pruned = 0
    while True:
        nodes = _incidence(paths)
        discard: set[int] = set()
        for ends in nodes.values():
            if len(ends) < 3:
                continue
            short, trunk = [], []
            for i, side in ends:
                path = paths[i] if side == 0 else paths[i][::-1]
                terminal = len(nodes[tuple(path[-1])]) == 1
                (short if terminal and _length(path) < limit_px else trunk).append((i, side))
            if not short:
                continue
            # A small whisker can occur on a very short eye or lip. Keep a
            # through pair even when both arms fall below the spur threshold.
            if len(trunk) < 2:
                directions = {}
                for i, side in ends:
                    path = paths[i] if side == 0 else paths[i][::-1]
                    delta = path[min(4, len(path) - 1)] - path[0]
                    directions[i, side] = delta / max(1, np.hypot(*delta))
                pairs = [(a, b) for a, b in combinations(ends, 2)
                         if not trunk or trunk[0] in (a, b)]
                keep = min(pairs, key=lambda pair: directions[pair[0]] @ directions[pair[1]])
                short = [end for end in short if end not in keep]
            discard.update(i for i, _ in short)
        if not discard:
            break
        pruned += len(discard)
        paths = [p for i, p in enumerate(paths) if i not in discard]
        paths = _join(paths, _incidence(paths), tangents=False)
    hubs = {p for p, ends in nodes.items() if len(ends) >= 3}
    return _join(paths, nodes, tangents=True), hubs, pruned


def _smooth(chains: list[np.ndarray], rings: list[bool], smoothness: float) -> list[np.ndarray]:
    """Simplify each pinned span, then cut corners for all spans in two batches."""
    if not chains:
        return []
    eps = 0.025 + 0.055 * smoothness
    simplified = []
    for points, ring in zip(chains, rings):
        p = cv2.approxPolyDP(points, eps, ring).reshape(-1, 2)
        simplified.append(p if len(p) >= (3 if ring else 2) else points)
    sizes = np.array([len(p) for p in simplified])
    pts = np.concatenate(simplified).astype(np.float64)
    rings_array = np.asarray(rings)
    for _ in range(2):
        ends = sizes.cumsum() - 1
        starts = ends - sizes + 1
        delta = np.roll(pts, -1, axis=0) - pts
        delta[ends] = (pts[starts] - pts[ends]) * rings_array[:, None]
        length = np.hypot(delta[:, 0], delta[:, 1])
        cut = delta * np.minimum(0.25, 2 * eps / np.maximum(length, 1e-12))[:, None]
        incoming = np.roll(cut, 1, axis=0)
        incoming[starts] = cut[ends]
        pts = np.stack((pts - incoming, pts + cut), axis=1).reshape(-1, 2)
        sizes *= 2
    # Drop redundant collinear subdivisions before geometric clipping and
    # export. The 2 micron tolerance is small relative to the stroke width.
    result = []
    for chain, ring in zip(np.split(pts, sizes.cumsum()[:-1]), rings):
        clean = cv2.approxPolyDP(chain.astype(np.float32), 0.002, ring).reshape(-1, 2)
        result.append(clean.astype(np.float64) if len(clean) >= (3 if ring else 2) else chain)
    return result


@dataclass
class _Candidate:
    line: GoldPolyline
    score: float


def _vectorize(paths: list[np.ndarray], hubs: set[Point], response: np.ndarray,
               saliency: np.ndarray, boundary: np.ndarray, config: ProcessConfig,
               board: BoardGeometry) -> list[_Candidate]:
    if not paths:
        return []
    sizes = np.array([len(p) for p in paths])
    offsets = sizes.cumsum() - sizes
    pixels = np.concatenate(paths)
    x, y = pixels.T
    r = response[y, x]
    strength = np.add.reduceat(r / (20 + r), offsets, dtype=np.float64) / sizes
    sal = np.add.reduceat(saliency[y, x], offsets, dtype=np.float64) / sizes
    silhouette = np.add.reduceat(boundary[y, x], offsets, dtype=np.float64) / sizes
    hub_mask = np.zeros(response.shape, bool)
    if hubs:
        hx, hy = np.asarray(list(hubs)).T
        hub_mask[hy, hx] = True
    pinned = hub_mask[y, x]
    coords = pixels.astype(np.float32) / board.px_per_mm
    chains: list[np.ndarray] = []
    rings: list[bool] = []
    spans: list[tuple[int, int, int, bool, float]] = []
    for i, (off, n) in enumerate(zip(offsets, sizes)):
        points = coords[off:off + n]
        closed = np.array_equal(points[0], points[-1])
        minimum = config.min_line_length_mm
        if closed and sal[i] >= 0.55 and strength[i] >= 0.32:
            minimum *= 0.5
        if cv2.arcLength(points, False) < minimum:
            continue
        pins = np.flatnonzero(pinned[off:off + n - int(closed)])
        first = len(chains)
        if not pins.size:
            chains.append(points[:-1] if closed else points)
            rings.append(closed)
        else:
            if closed:
                points = np.vstack((points[pins[0]:-1], points[:pins[0] + 1]))
                pins = pins - pins[0]
            cuts = np.unique(np.r_[0, pins, len(points) - 1])
            for a, b in zip(cuts, cuts[1:]):
                chains.append(points[a:b + 1])
                rings.append(False)
        spans.append((i, first, len(chains), closed, minimum))

    smoothed = _smooth(chains, rings, config.line_smoothness)
    candidates = []
    scale = max(config.min_line_length_mm * 3, min(board.width_mm, board.height_mm) * 0.15)
    for i, first, stop, closed, minimum in spans:
        points = smoothed[first]
        if stop > first + 1:
            points = np.concatenate([points, *(p[1:] for p in smoothed[first + 1:stop])])
        if closed and not rings[first]:
            points = points[:-1]
        length = cv2.arcLength(points.astype(np.float32), closed)
        if length < minimum:
            continue
        score = 0.35 * strength[i] + 0.20 * sal[i] + 0.20 * silhouette[i] + 0.25 * min(1, length / scale)
        line = GoldPolyline(points, max(config.min_copper_width_mm, config.secondary_line_width_mm),
                            tier="secondary", closed=closed, salience=float(sal[i]))
        candidates.append(_Candidate(line, float(score)))
    candidates.sort(key=lambda c: c.score, reverse=True)
    for candidate in candidates[:round(0.26 * len(candidates)) or 1]:
        candidate.line.tier = "primary"
        candidate.line.width_mm = max(config.min_copper_width_mm, config.primary_line_width_mm)
    return candidates


def _clip_lines(candidates: list[_Candidate], config: ProcessConfig, board: BoardGeometry
                ) -> list[tuple[GoldPolyline, LineString]]:
    if not candidates:
        return []
    lines = [c.line for c in candidates]
    coords = [np.vstack((p.points_mm, p.points_mm[0])) if p.closed else p.points_mm for p in lines]
    ids = np.repeat(np.arange(len(lines)), [len(p) for p in coords])
    geoms = shapely.linestrings(np.concatenate(coords), indices=ids)
    widths = np.array([p.width_mm for p in lines])
    domains = {w: _inside_board(board, config.edge_clearance_mm + w / 2) for w in np.unique(widths)}
    inside = np.empty(len(lines), bool)
    for width, domain in domains.items():
        shapely.prepare(domain)
        same = widths == width
        inside[same] = shapely.covers(domain, geoms[same])
    clipped = []
    for i, (line, geom) in enumerate(zip(lines, geoms)):
        if inside[i]:
            clipped.append((line, geom))
            continue
        cut = domains[line.width_mm].intersection(geom)
        if line.closed and cut.geom_type == "MultiLineString":
            cut = shapely.line_merge(cut)
        for part in shapely.get_parts(cut):
            if part.geom_type != "LineString" or part.length < config.min_line_length_mm:
                continue
            coords_mm = np.asarray(part.coords)
            closed = part.is_closed
            clipped.append((GoldPolyline(coords_mm[:-1] if closed else coords_mm, line.width_mm,
                                         line.tier, closed, line.salience), part))
    return clipped


def _arc_probes(strokes: list[tuple[GoldPolyline, LineString]], ppm: float
                ) -> tuple[list[np.ndarray], np.ndarray]:
    """Midpoints of equal arc-length cells, each at most one raster pixel long."""
    geoms = [g for _, g in strokes]
    coords, owner = shapely.get_coordinates(geoms, return_index=True)
    sizes = np.bincount(owner)
    starts = sizes.cumsum() - sizes
    dx, dy = np.diff(coords, axis=0, prepend=coords[:1]).T
    delta = np.hypot(dx, dy)
    # A positive separator keeps interpolation strictly within each stroke.
    delta[starts] = 1.0
    arc = np.cumsum(delta)
    lengths = arc[starts + sizes - 1] - arc[starts]
    bins = np.maximum(1, np.ceil(lengths * ppm).astype(int))
    offsets = bins.cumsum() - bins
    group = np.repeat(np.arange(len(bins)), bins)
    fractions = (np.arange(len(group)) - offsets[group] + 0.5) / bins[group]
    targets = arc[starts[group]] + fractions * lengths[group]
    samples = np.column_stack([np.interp(targets, arc, axis) for axis in coords.T])
    return np.split(np.rint(samples * ppm).astype(np.int32), bins.cumsum()[:-1]), lengths


def _accept_lines(candidates: list[_Candidate], config: ProcessConfig, board: BoardGeometry,
                  result: GoldLineResult) -> None:
    strokes = _clip_lines(candidates, config, board)
    if not strokes:
        return
    ppm = board.px_per_mm
    probes, lengths = _arc_probes(strokes, ppm)
    tree = STRtree([geom for _, geom in strokes])
    accepted = np.zeros(len(strokes), bool)
    widest = max(line.width_mm for line, _ in strokes)
    pixels = [np.rint(line.points_mm * ppm).astype(np.int32) for line, _ in strokes]
    owner = np.full(result.gold_line_mask.shape, len(strokes), np.int32)
    # Paint best priority last. Each cell conservatively includes half a
    # probe interval and rasterization error, including at rounded vertices.
    for i in reversed(range(len(strokes))):
        line = strokes[i][0]
        radius = max(0.08, 0.45 * (line.width_mm + widest))
        cv2.polylines(owner, [pixels[i]], line.closed, i, int(np.ceil(2 * radius * ppm)) + 4,
                      cv2.LINE_8)
    counts = np.array([len(p) for p in probes])
    x, y = np.concatenate(probes).T
    higher = owner[y, x] < np.repeat(np.arange(len(strokes)), counts)
    possible = np.add.reduceat(higher, counts.cumsum() - counts) > 0.8 * counts

    batches: dict[tuple[int, bool], list[np.ndarray]] = defaultdict(list)
    for i, (line, geom) in enumerate(strokes):
        # Only this mm-space arc measurement can discard a whole stroke.
        if possible[i]:
            duplicate = False
            reach = max(0.08, 0.45 * (line.width_mm + widest))
            near = tree.query(geom, predicate="dwithin", distance=reach)
            for j in near[accepted[near]]:
                other, center = strokes[j]
                radius = max(0.08, 0.45 * (line.width_mm + other.width_mm))
                covered = geom.intersection(center.buffer(radius, quad_segs=12)).length
                if covered > 0.8 * lengths[i] + 1e-9:
                    duplicate = True
                    break
            if duplicate:
                result.suppressed_crowded += 1
                continue
        accepted[i] = True
        result.polylines.append(line)
        result.total_length_mm += float(lengths[i])
        if line.tier == "primary":
            result.primary_count += 1
        else:
            result.secondary_count += 1
        thickness = max(1, round(line.width_mm * ppm))
        batches[thickness, line.closed].append(pixels[i])
    for (thickness, closed), paths in batches.items():
        cv2.polylines(result.gold_line_mask, paths, closed, 255, thickness, cv2.LINE_8)


def extract_gold_lines(
    rgb_image: np.ndarray,
    seg: SegmentationResult,
    config: ProcessConfig,
    board: BoardGeometry,
) -> GoldLineResult:
    """Return smoothed physical paths and the binary mask drawn from those paths.

    The supplied segmentation owns the denoised working image and auxiliary
    maps. The original RGB image is part of the pipeline interface.
    """
    mask = np.zeros((board.height_px, board.width_px), np.uint8)
    result = GoldLineResult([], mask, primary_count=0, secondary_count=0,
                            total_length_mm=0.0, pruned_spurs=0, suppressed_crowded=0)
    if not config.enable_gold_lines or config.gold_line_sensitivity <= 0.01:
        return result
    response, saliency, boundary, focal = _responses(seg, config, board)
    fill = seg.gold_fill_mask
    if fill.shape != mask.shape:
        fill = cv2.resize(fill, (board.width_px, board.height_px), interpolation=cv2.INTER_NEAREST)
    interior = cv2.erode(fill, None, iterations=2) != 0
    response[interior] = 0
    supported = _hysteresis(response, focal, config)
    if not supported.any():
        return result
    skeleton = skeletonize(supported, method="zhang")
    skeleton = _bridge_tips(skeleton, seg.smoothed_rgb)
    skeleton[interior] = False
    paths = _trace(skeleton)
    spur_mm = max(0.6, 0.65 * config.min_line_length_mm)
    paths, hubs, result.pruned_spurs = _prune_and_merge(paths, spur_mm * board.px_per_mm)
    candidates = _vectorize(paths, hubs, response, saliency, boundary, config, board)
    _accept_lines(candidates, config, board, result)
    return result
