"""Click-to-select subject regions, per-region PCB overrides, line polish, and external hot-reload."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import os
from pathlib import Path
import sys
import time
import uuid
from typing import Any, Literal, Optional

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

RegionAction = Literal["solid_gold", "line_only", "suppress"]
SelectMode = Literal["enclosed", "subject"]
CombineOp = Literal["replace", "add", "subtract"]


@dataclass(frozen=True)
class RegionOverride:
    id: str
    name: str
    action: RegionAction
    enabled: bool
    mask: np.ndarray  # uint8 (H, W), values 0 or 255

    def to_summary(self) -> dict[str, Any]:
        pixels = int(np.count_nonzero(self.mask > 127))
        total = max(1, int(self.mask.shape[0] * self.mask.shape[1]))
        return {
            "id": self.id,
            "name": self.name,
            "action": self.action,
            "enabled": self.enabled,
            "pixels": pixels,
            "area_pct": round(pixels * 100.0 / total, 2),
        }


@dataclass
class HotReloadWatch:
    path: str
    mtime_ns: int
    size: int
    sha256: str


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        return arr[:, :, :3]
    return arr


def _ensure_gray_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def _line_barrier(rgb: np.ndarray, lineart: Optional[np.ndarray]) -> np.ndarray:
    """Return binary uint8 barrier (1 = line wall, 0 = open interior), sealing 1-2px micro-gaps."""
    h, w = rgb.shape[:2]
    if lineart is not None:
        gray = _ensure_gray_u8(lineart)
        if gray.shape[:2] != (h, w):
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        wall = (gray < 175).astype(np.uint8)
        # Seal tiny 1-2px micro-gaps so flood-fill locks cleanly inside enclosed regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        wall = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, kernel, iterations=1)
        return wall

    # Fallback: Lab color edges when no line art has been extracted yet
    lab = cv2.cvtColor(_ensure_rgb_u8(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.bilateralFilter(lab, 5, 20, 5)
    sq = np.zeros((h, w), dtype=np.float32)
    for c in range(3):
        gx = cv2.Scharr(lab[:, :, c], cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(lab[:, :, c], cv2.CV_32F, 0, 1)
        sq += gx * gx + gy * gy
    mag = np.sqrt(sq)
    norm = float(np.percentile(mag, 99.0)) + 1e-6
    wall = (mag / norm > 0.20).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(wall, cv2.MORPH_CLOSE, kernel, iterations=1)


def _nearest_open_seed(wall: np.ndarray, px: int, py: int, max_radius: int = 8) -> tuple[int, int]:
    h, w = wall.shape[:2]
    px = max(0, min(w - 1, px))
    py = max(0, min(h - 1, py))
    if wall[py, px] == 0:
        return px, py
    for r in range(1, max_radius + 1):
        y0, y1 = max(0, py - r), min(h, py + r + 1)
        x0, x1 = max(0, px - r), min(w, px + r + 1)
        ys, xs = np.where(wall[y0:y1, x0:x1] == 0)
        if ys.size:
            dy = (ys + y0) - py
            dx = (xs + x0) - px
            idx = int(np.argmin(dx * dx + dy * dy))
            return int(xs[idx] + x0), int(ys[idx] + y0)
    return px, py


def _flood_open_region(wall: np.ndarray, sx: int, sy: int) -> np.ndarray:
    h, w = wall.shape[:2]
    if wall[sy, sx] != 0:
        return np.zeros((h, w), dtype=np.uint8)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    ff_mask[1:-1, 1:-1] = wall
    img_dummy = np.zeros((h, w), dtype=np.uint8)
    cv2.floodFill(img_dummy, ff_mask, (sx, sy), 255, flags=4 | (255 << 8))
    return (img_dummy > 0).astype(np.uint8) * 255


def _color_distance_lab(lab: np.ndarray, seed_lab: np.ndarray, *, l_weight: float = 0.55) -> np.ndarray:
    dL = lab[:, :, 0] - seed_lab[0]
    da = lab[:, :, 1] - seed_lab[1]
    db = lab[:, :, 2] - seed_lab[2]
    return np.sqrt(l_weight * dL * dL + da * da + db * db)


def _lab_color_gradient(lab_s: np.ndarray) -> np.ndarray:
    """Compute smooth Lab color-gradient magnitude to serve as a color fence."""
    gx_l = cv2.Scharr(lab_s[:, :, 0], cv2.CV_32F, 1, 0) / 32.0
    gy_l = cv2.Scharr(lab_s[:, :, 0], cv2.CV_32F, 0, 1) / 32.0
    gx_a = cv2.Scharr(lab_s[:, :, 1], cv2.CV_32F, 1, 0) / 32.0
    gy_a = cv2.Scharr(lab_s[:, :, 1], cv2.CV_32F, 0, 1) / 32.0
    gx_b = cv2.Scharr(lab_s[:, :, 2], cv2.CV_32F, 1, 0) / 32.0
    gy_b = cv2.Scharr(lab_s[:, :, 2], cv2.CV_32F, 0, 1) / 32.0
    return np.sqrt(
        0.75 * (gx_l * gx_l + gy_l * gy_l)
        + 1.35 * (gx_a * gx_a + gy_a * gy_a + gx_b * gx_b + gy_b * gy_b)
    )


def select_region_mask(
    rgb: np.ndarray,
    lineart: Optional[np.ndarray],
    nx: float,
    ny: float,
    *,
    mode: SelectMode = "enclosed",
    tolerance: float = 22.0,
    global_similar: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select an enclosed line-art cell (with Lab color + gradient dual fence) or a color-unified subject mass."""
    src = _ensure_rgb_u8(rgb)
    h, w = src.shape[:2]
    px = max(0, min(w - 1, int(round(float(nx) * (w - 1)))))
    py = max(0, min(h - 1, int(round(float(ny) * (h - 1)))))
    tol = float(np.clip(tolerance, 5.0, 60.0))

    wall = _line_barrier(src, lineart)
    sx, sy = _nearest_open_seed(wall, px, py)

    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_s = cv2.bilateralFilter(lab, 5, 18, 5)
    color_grad = _lab_color_gradient(lab_s)
    grad_thr = max(10.0, tol * 0.85)
    color_wall = (color_grad > grad_thr).astype(np.uint8)

    if mode == "enclosed":
        # Dual fence: line-art wall + source Lab color-gradient barrier + seed Lab color guard.
        # Prevents open lower-eyelid / semi-open contours from leaking into surrounding skin or background.
        y0, y1 = max(0, sy - 2), min(h, sy + 3)
        x0, x1 = max(0, sx - 2), min(w, sx + 3)
        patch_open = (wall[y0:y1, x0:x1] == 0)
        if np.any(patch_open):
            seed_lab = np.median(lab_s[y0:y1, x0:x1][patch_open], axis=0)
        else:
            seed_lab = lab_s[sy, sx]

        dist = _color_distance_lab(lab_s, seed_lab, l_weight=0.75)
        color_guard = (dist > tol * 1.05).astype(np.uint8)
        dual_wall = ((wall > 0) | (color_wall > 0) | (color_guard > 0)).astype(np.uint8)
        # Ensure the clicked seed itself is open if it is not on a line-art wall
        if wall[sy, sx] == 0:
            dual_wall[sy, sx] = 0

        filled = _flood_open_region(dual_wall, sx, sy)
        # Softly absorb 1-px border transition pixels that still match the seed color
        if np.any(filled):
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            dil = cv2.dilate(filled, k3, iterations=1)
            # Only expand into line walls or gentle color transitions, never deep into contrasting color
            allow_edge = (wall > 0) | (dist <= tol * 1.25)
            filled = np.where((dil > 127) & allow_edge, 255, filled).astype(np.uint8)
        return filled, _mask_stats(filled, sx, sy, mode)

    # mode == "subject": Lab color similarity + dual-fence cell promotion + thin-line bridging
    dual_open_wall = ((wall > 0) | (color_wall > 0)).astype(np.uint8)
    if wall[sy, sx] == 0:
        dual_open_wall[sy, sx] = 0
    seed_cell = _flood_open_region(dual_open_wall, sx, sy)
    seed_pixels = int(np.count_nonzero(seed_cell))
    if 12 <= seed_pixels <= int(0.12 * h * w):
        seed_lab = np.median(lab_s[seed_cell > 127], axis=0)
    else:
        y0, y1 = max(0, sy - 4), min(h, sy + 5)
        x0, x1 = max(0, sx - 4), min(w, sx + 5)
        seed_lab = np.median(lab_s[y0:y1, x0:x1].reshape(-1, 3), axis=0)

    dist = _color_distance_lab(lab_s, seed_lab, l_weight=0.55)
    cand = (dist <= tol).astype(np.uint8)

    # Promote enclosed dual-fence cells whose interior predominantly matches the target color
    open_space = (dual_open_wall == 0).astype(np.uint8)
    num_cells, cell_labels, cell_stats, _ = cv2.connectedComponentsWithStats(open_space, connectivity=4)
    promoted = np.zeros((h, w), dtype=np.uint8)
    if num_cells > 1:
        hit_counts = np.bincount(cell_labels[cand > 0], minlength=num_cells)
        areas = cell_stats[:, cv2.CC_STAT_AREA]
        good_cells = (np.arange(num_cells) > 0) & (areas < int(0.45 * h * w)) & (hit_counts >= 0.52 * np.maximum(areas, 1))
        seed_lbl = int(cell_labels[sy, sx])
        if seed_lbl > 0 and areas[seed_lbl] < int(0.20 * h * w):
            good_cells[seed_lbl] = True
        promoted = good_cells[cell_labels].astype(np.uint8)
    combined = np.maximum(cand & open_space, promoted)

    if not global_similar:
        # Bridge across thin line-art dividers (e.g., hair strands) while respecting strong color walls
        bridge_r = max(3, min(12, int(round(min(h, w) * 0.007))))
        k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_r * 2 + 1, bridge_r * 2 + 1))
        bridged = cv2.dilate(combined, k_bridge, iterations=1)
        _, b_labels = cv2.connectedComponents(bridged, connectivity=8)
        b_lbl = int(b_labels[sy, sx])
        if b_lbl > 0:
            interior_dil = cv2.dilate(combined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
            region = ((b_labels == b_lbl) & (interior_dil > 0)).astype(np.uint8)
        else:
            region = combined
    else:
        interior_dil = cv2.dilate(combined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        region = interior_dil

    mask_u8 = _remove_tiny_fg(region * 255, min_px=16)
    return mask_u8, _mask_stats(mask_u8, sx, sy, mode)


def apply_brush_strokes(
    current: Optional[np.ndarray],
    shape_hw: tuple[int, int],
    points: list[list[float]],
    *,
    mode: Literal["add", "erase"] = "add",
    radius_px: int = 16,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Paint smooth brush (add) or eraser (subtract) strokes onto a 0/255 selection mask."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if current is None or current.shape[:2] != (h, w):
        mask = np.zeros((h, w), dtype=np.uint8)
    else:
        mask = ((current > 127).astype(np.uint8) * 255).copy()
    r = max(2, min(160, int(round(radius_px))))
    color = 255 if mode == "add" else 0
    px_pts: list[tuple[int, int]] = []
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        x = max(0, min(w - 1, int(round(float(pt[0]) * (w - 1)))))
        y = max(0, min(h - 1, int(round(float(pt[1]) * (h - 1)))))
        px_pts.append((x, y))
    if len(px_pts) == 1:
        cv2.circle(mask, px_pts[0], r, color, thickness=-1, lineType=cv2.LINE_AA)
    elif len(px_pts) > 1:
        for i in range(len(px_pts) - 1):
            cv2.line(mask, px_pts[i], px_pts[i + 1], color, thickness=r * 2, lineType=cv2.LINE_AA)
        cv2.circle(mask, px_pts[-1], r, color, thickness=-1, lineType=cv2.LINE_AA)
    mask = ((mask > 127).astype(np.uint8) * 255)
    sx, sy = px_pts[-1] if px_pts else (0, 0)
    return mask, _mask_stats(mask, sx, sy, f"brush_{mode}")


def _remove_tiny_fg(mask_255: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1:
        return mask_255
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask_255 > 127).astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask_255
    keep = np.zeros(n, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_px).astype(np.uint8) * 255
    return keep[labels]


def _mask_stats(mask_255: np.ndarray, sx: int, sy: int, mode: str) -> dict[str, Any]:
    h, w = mask_255.shape[:2]
    ys, xs = np.where(mask_255 > 127)
    pixels = int(ys.size)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if pixels else None
    return {
        "mode": mode,
        "seed": [sx, sy],
        "pixels": pixels,
        "area_pct": round(pixels * 100.0 / max(1, h * w), 2),
        "bbox": bbox,
    }


def combine_selection_masks(
    current: Optional[np.ndarray],
    incoming: np.ndarray,
    op: CombineOp = "replace",
) -> np.ndarray:
    inc = (incoming > 127).astype(np.uint8) * 255
    if current is None or op == "replace" or current.shape != inc.shape:
        return inc
    cur = (current > 127).astype(np.uint8) * 255
    if op == "add":
        return np.maximum(cur, inc)
    if op == "subtract":
        return np.where(inc > 127, 0, cur).astype(np.uint8)
    return inc


def render_selection_overlay_png(mask_255: np.ndarray, *, max_edge: int = 1200) -> bytes:
    """Render a crisp semi-transparent gold tint + bright contour RGBA PNG for canvas overlay."""
    h, w = mask_255.shape[:2]
    scale = min(1.0, float(max_edge) / float(max(h, w)))
    if scale < 0.999:
        rw, rh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        m = cv2.resize(mask_255, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        rw, rh = w, h
        m = mask_255

    bin_m = (m > 127).astype(np.uint8)
    rgba = np.zeros((rh, rw, 4), dtype=np.uint8)
    # Warm luminous gold fill
    rgba[bin_m > 0] = (255, 206, 74, 102)
    # Crisp 2px outer border
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(bin_m, k, iterations=1)
    edge = (bin_m > 0) & (eroded == 0)
    rgba[edge] = (255, 238, 150, 245)

    buf = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Feature 2: PCB_lightgraph-inspired polish controls
# ---------------------------------------------------------------------------

def polish_speckle_cleanup(gray: np.ndarray, min_px: int) -> np.ndarray:
    """Remove isolated foreground ink speckles < min_px AND fill enclosed background pinholes < min_px.

    Strictly monotonic: increasing min_px only cleans more tiny artifacts without blurring or
    bloating surviving lines.
    """
    n_min = int(max(0, min_px))
    out = _ensure_gray_u8(gray).copy()
    if n_min <= 0:
        return out

    h, w = out.shape[:2]
    ink = (out < 170).astype(np.uint8)

    # 1. Remove isolated foreground ink speckles smaller than n_min
    nf, flabels, fstats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if nf > 1:
        drop_fg = np.zeros(nf, dtype=bool)
        drop_fg[1:] = fstats[1:, cv2.CC_STAT_AREA] < n_min
        if np.any(drop_fg):
            out[drop_fg[flabels]] = 255
            ink[drop_fg[flabels]] = 0

    # 2. Fill tiny enclosed background pinholes/islands (< n_min) that do NOT touch image border
    bg = (1 - ink).astype(np.uint8)
    nb, blabels, bstats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    if nb > 1:
        border_labels = set(np.unique(blabels[0, :]).tolist())
        border_labels.update(np.unique(blabels[h - 1, :]).tolist())
        border_labels.update(np.unique(blabels[:, 0]).tolist())
        border_labels.update(np.unique(blabels[:, w - 1]).tolist())
        fill_bg = np.zeros(nb, dtype=bool)
        for lbl in range(1, nb):
            if lbl not in border_labels and bstats[lbl, cv2.CC_STAT_AREA] < n_min:
                fill_bg[lbl] = True
        if np.any(fill_bg):
            out[fill_bg[blabels]] = 0

    return out


def polish_edge_smooth(gray: np.ndarray, strength: int) -> np.ndarray:
    """Smooth jagged pixel staircases into clean curves while protecting thin 1-2px traces from breaking."""
    s = int(max(0, min(12, strength)))
    src = _ensure_gray_u8(gray)
    if s <= 0:
        return src.copy()

    h, w = src.shape[:2]
    ink = (src < 170).astype(np.uint8)
    if not np.any(ink):
        return src.copy()

    # Protect thin traces (distance to background <= 1.6px) + 1px skeleton so fine lines never break
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    thin = (ink > 0) & (dt <= 1.6)
    skel = skeletonize(ink > 0)
    protect = thin | skel

    # 2x supersampled Gaussian contour smoothing + crisp re-thresholding
    up = cv2.resize(src.astype(np.float32), (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    sigma = 0.55 * float(s)
    blurred = cv2.GaussianBlur(up, (0, 0), sigma)
    # Soft S-curve around 148 to keep smooth anti-aliased edges without bloating strokes
    centered = (blurred - 148.0) / max(10.0, 26.0 - s * 1.1)
    sharp = 255.0 / (1.0 + np.exp(-np.clip(centered, -12.0, 12.0)))
    down = cv2.resize(sharp.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    out = np.clip(down + 0.5, 0, 255).astype(np.uint8)

    # Restore protected thin strokes (never lighten a protected thin stroke)
    out = np.where(protect, np.minimum(out, src), out)
    return out


def apply_region_overrides_and_polish(
    raw_mask: Optional[np.ndarray],
    rgb: Optional[np.ndarray],
    overrides: list[RegionOverride],
    *,
    speckle_cleanup_px: int = 0,
    edge_smooth: int = 0,
) -> Optional[np.ndarray]:
    """Produce the effective gold mask by applying global polish + ordered region overrides."""
    active_overrides = [ov for ov in overrides if ov.enabled]
    if raw_mask is None:
        if not active_overrides or rgb is None:
            return None
        base = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    else:
        base = _ensure_gray_u8(raw_mask).copy()

    if speckle_cleanup_px > 0:
        base = polish_speckle_cleanup(base, speckle_cleanup_px)
    if edge_smooth > 0:
        base = polish_edge_smooth(base, edge_smooth)

    if not active_overrides:
        return base

    h, w = base.shape[:2]
    polished_lines = base.copy()
    out = base.copy()
    for ov in active_overrides:
        m = ov.mask
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        sel = m > 127
        if ov.action == "solid_gold":
            out[sel] = 0
        elif ov.action == "line_only":
            out[sel] = polished_lines[sel]
        elif ov.action == "suppress":
            out[sel] = 255

    # Run a light final speckle pass if enabled so region boundaries stay clean
    if speckle_cleanup_px > 0:
        out = polish_speckle_cleanup(out, min(speckle_cleanup_px, 16))
    return out


def count_ink_components(gray: np.ndarray) -> int:
    ink = (_ensure_gray_u8(gray) < 170).astype(np.uint8)
    n, _ = cv2.connectedComponents(ink, connectivity=8)
    return max(0, int(n) - 1)


# ---------------------------------------------------------------------------
# Feature 2.3: External editor hot-reload (Ctrl+S auto-refresh)
# ---------------------------------------------------------------------------

def _hotreload_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share")
    d = Path(base) / "GoldTrace" / "hotreload"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file_fingerprint(path: Path) -> tuple[int, int, str, bytes]:
    data = path.read_bytes()
    st = path.stat()
    digest = hashlib.sha256(data).hexdigest()
    return st.st_mtime_ns, st.st_size, digest, data


def prepare_external_lineart(
    session_id: str,
    side: str,
    gray_mask: np.ndarray,
    *,
    launch: bool = True,
) -> tuple[HotReloadWatch, bool]:
    """Export active lineart to a local editable PNG and optionally open it in the OS default editor."""
    out_path = _hotreload_dir() / f"{session_id}_{side}_lineart.png"
    img = Image.fromarray(_ensure_gray_u8(gray_mask), mode="L")
    img.save(out_path, format="PNG")
    mtime_ns, size, digest, _ = _file_fingerprint(out_path)
    launched = False
    if launch:
        try:
            if os.name == "nt":
                os.startfile(str(out_path))  # type: ignore[attr-defined]
                launched = True
            else:
                import shutil
                import subprocess
                opener = "open" if sys.platform == "darwin" else shutil.which("xdg-open")
                if opener:
                    subprocess.Popen(
                        [opener, str(out_path)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    launched = True
        except OSError:
            launched = False
    return HotReloadWatch(path=str(out_path), mtime_ns=mtime_ns, size=size, sha256=digest), launched


def poll_external_lineart(watch: HotReloadWatch) -> tuple[bool, Optional[np.ndarray], HotReloadWatch]:
    """Check if the external editable PNG changed on disk; if so, reload grayscale pixels cleanly."""
    path = Path(watch.path)
    if not path.is_file():
        return False, None, watch
    try:
        st = path.stat()
    except OSError:
        return False, None, watch
    if st.st_mtime_ns == watch.mtime_ns and st.st_size == watch.size:
        return False, None, watch

    # Retry briefly in case an external editor (Photoshop/Paint/CSP) is mid-write
    for attempt in range(3):
        try:
            mtime_ns, size, digest, data = _file_fingerprint(path)
            if digest == watch.sha256:
                return False, None, HotReloadWatch(watch.path, mtime_ns, size, digest)
            with Image.open(BytesIO(data)) as im:
                gray = np.asarray(im.convert("L"), dtype=np.uint8)
            return True, gray, HotReloadWatch(watch.path, mtime_ns, size, digest)
        except OSError:
            if attempt < 2:
                time.sleep(0.08)
    return False, None, watch


def new_region_id() -> str:
    return uuid.uuid4().hex[:10]


# ---------------------------------------------------------------------------
# Non-UV PCB Shading Modes (four_tone / halftone / hatching + skin protection)
# ---------------------------------------------------------------------------

def _detect_skin_mask(rgb_u8: np.ndarray, subject_hint: np.ndarray | None = None) -> np.ndarray:
    """Detect warm skin AND pale/cool-lit smooth anime faces to keep portraits spotless."""
    ycrcb = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2YCrCb)
    y = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_ycc = (y >= 135) & (cr >= 131) & (cr <= 176) & (cb >= 78) & (cb <= 130)

    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_s = lab[:, :, 0] * (100.0 / 255.0)
    a_s = lab[:, :, 1] - 128.0
    b_s = lab[:, :, 2] - 128.0
    chroma = np.hypot(a_s, b_s)
    skin_lab = (l_s >= 64.0) & (a_s >= 2.0) & (a_s <= 26.0) & (b_s >= 4.0) & (b_s <= 32.0)
    warm_skin = skin_ycc & skin_lab

    # Pale/ivory anime skin: bright, smooth, warm-neutral (excludes cool silver/blue cloth & armor).
    gray_f = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_smooth = cv2.boxFilter(np.hypot(gx, gy), cv2.CV_32F, (9, 9))
    pale_skin = (l_s >= 70.0) & (chroma <= 20.0) & (a_s >= 0.5) & (b_s >= -1.5) & (grad_smooth <= 34.0)
    if subject_hint is not None and subject_hint.shape == pale_skin.shape:
        pale_skin = pale_skin & subject_hint

    skin = (warm_skin | pale_skin).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k_open, iterations=1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k_close, iterations=1)
    # Fill small enclosed holes inside skin regions (e.g. eyes, brows, mouth) so faces stay spotless.
    if np.any(skin):
        inv = (skin == 0).astype(np.uint8)
        hn, hl, hs, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        if hn > 1:
            border = set(np.unique(np.concatenate([hl[0, :], hl[-1, :], hl[:, 0], hl[:, -1]])).tolist())
            max_hole = max(120, int(round(0.004 * skin.size)))
            fill = np.zeros(hn, dtype=bool)
            fill[1:] = hs[1:, cv2.CC_STAT_AREA] <= max_hole
            for bid in border:
                if bid < hn:
                    fill[bid] = False
            skin[fill[hl]] = 1
    skin = cv2.dilate(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    return skin > 0


def _normalize_tone(gray: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Return contrast-balanced luminance in [0, 1] (0=deepest shadow, 1=brightest highlight)."""
    vals = gray[valid_mask]
    if vals.size < 64:
        return np.clip(gray / 255.0, 0.0, 1.0)
    lo = float(np.percentile(vals, 5))
    hi = float(np.percentile(vals, 95))
    if hi - lo < 36.0:
        mid = 0.5 * (lo + hi)
        lo = max(0.0, mid - 18.0)
        hi = min(255.0, mid + 18.0)
    norm = np.clip((gray - lo) / max(1.0, hi - lo), 0.0, 1.0)
    return np.clip(norm * norm * (3.0 - 2.0 * norm), 0.0, 1.0).astype(np.float32)


_MASK_LUMINANCE = {
    "white": 0.88,
    "yellow": 0.58,
    "green": 0.16,
    "purple": 0.12,
    "blue": 0.11,
    "red": 0.10,
    "black": 0.04,
}
_SILK_LUMINANCE = {
    "white": 0.95,
    "yellow": 0.72,
    "red": 0.18,
    "blue": 0.12,
    "black": 0.04,
}


def _should_invert_silk_tone(mask_color: str, silk_color: str) -> bool:
    """Return True when silkscreen ink is darker than soldermask (shadow-driven polarity)."""
    m_lum = _MASK_LUMINANCE.get(mask_color.lower(), 0.10)
    s_lum = _SILK_LUMINANCE.get(silk_color.lower(), 0.95)
    return s_lum < m_lum


def _filter_min_area(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1 or not np.any(mask):
        return mask.astype(bool)
    u8 = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def _smooth_binary_aa(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros(mask.shape, dtype=np.float32)
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.55), 0.0, 1.0)


def _generate_halftone_dots(
    ink_density: np.ndarray,
    eligible: np.ndarray,
    px_per_mm: float,
    strength: float,
    *,
    allow_solid: bool = True,
    pitch_scale: float = 1.0,
    max_r_ratio: float | None = None,
    threshold_shift: float = 0.0,
    clearance_px: np.ndarray | None = None,
) -> np.ndarray:
    """Generate clean whole-circle 45-deg manga halftone dots (zero chopped half-dots)."""
    del allow_solid
    h, w = ink_density.shape
    pitch_mm = (0.62 - 0.20 * strength) * pitch_scale
    pitch_px = max(4.0, pitch_mm * px_per_mm)
    # JLCPCB silkscreen minimum feature size is 0.15 mm diameter (radius >= 0.078 mm).
    min_r_px = max(0.85, 0.078 * px_per_mm)
    ratio = max_r_ratio if max_r_ratio is not None else 0.37
    max_r_px = max(min_r_px * 1.15, pitch_px * ratio)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inv_sqrt2 = 0.70710678
    u = (xx + yy) * inv_sqrt2 / pitch_px
    v = (yy - xx) * inv_sqrt2 / pitch_px
    iu = np.round(u)
    iv = np.round(v)
    du = u - iu
    dv = v - iv
    dist_px = np.hypot(du, dv) * pitch_px

    # Snap density & eligibility lookups to each dot's lattice center so every dot is whole.
    cx = np.clip(np.rint((iu - iv) * inv_sqrt2 * pitch_px).astype(np.int32), 0, w - 1)
    cy = np.clip(np.rint((iu + iv) * inv_sqrt2 * pitch_px).astype(np.int32), 0, h - 1)

    k_sz = max(3, int(round(pitch_px * 1.25)) | 1)
    local_d = cv2.boxFilter(ink_density.astype(np.float32), cv2.CV_32F, (k_sz, k_sz))
    center_d = local_d[cy, cx]
    center_ok = eligible[cy, cx]

    t_start = max(0.08, 0.40 - 0.28 * strength) + threshold_shift
    t_full = max(t_start + 0.22, 0.88 - 0.12 * strength)
    norm_d = np.clip((center_d - t_start) / max(0.22, t_full - t_start), 0.0, 1.0)
    radius_px = np.where(
        center_ok & (norm_d > 0.05),
        min_r_px + (max_r_px - min_r_px) * np.power(norm_d, 0.72),
        0.0,
    )
    if clearance_px is not None:
        # Whole-dot clearance guarantee: drop any dot whose radius would touch lineart or border.
        radius_px = np.where(clearance_px[cy, cx] >= (radius_px + 0.25), radius_px, 0.0)
    # Also ensure every dot fits wholly inside the image bounds (zero border half-dots).
    in_bounds = (cx - radius_px >= 0.0) & (cx + radius_px <= w - 1.0) & (cy - radius_px >= 0.0) & (cy + radius_px <= h - 1.0)
    radius_px = np.where(in_bounds, radius_px, 0.0)
    return (radius_px > 0.0) & (dist_px <= radius_px) & eligible


def _lineart_locked_smooth(
    raw_mask: np.ndarray,
    existing_lines: np.ndarray,
    px_per_mm: float,
    min_area_mm2: float = 1.0,
) -> np.ndarray:
    """Smooth shadow zones strictly inside ink-enclosed cells so shadows never bleed across outlines."""
    if not np.any(raw_mask):
        return np.zeros(raw_mask.shape, dtype=bool)
    smoothed = _smooth_cel_mask(raw_mask, px_per_mm, min_area_mm2=min_area_mm2)
    if existing_lines is None or not np.any(existing_lines):
        return smoothed
    # Close 1-2px micro-gaps to form a crisp ink wall separating adjacent panels.
    k_wall = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    barrier = cv2.morphologyEx(existing_lines.astype(np.uint8), cv2.MORPH_CLOSE, k_wall, iterations=1)
    open_space = (barrier == 0).astype(np.uint8)
    num, labels = cv2.connectedComponents(open_space, connectivity=4)
    if num <= 1:
        return smoothed
    raw_u8 = raw_mask.astype(np.uint8)
    total_counts = np.bincount(labels.ravel(), minlength=num).astype(np.float32)
    active_counts = np.bincount(labels.ravel(), weights=raw_u8.ravel(), minlength=num).astype(np.float32)
    ratios = active_counts / np.maximum(1.0, total_counts)
    # Cells with enough original shadow keep the smoothed shape inside that cell.
    # Cells barely touched (< 18% raw fill) reject stray bleed entirely.
    allowed_cell = np.zeros(num, dtype=bool)
    allowed_cell[1:] = ratios[1:] >= 0.18
    # Very large open background cells still respect raw smoothed shadow directly.
    big_open = total_counts > (raw_mask.size * 0.25)
    locked = smoothed & (allowed_cell[labels] | big_open[labels])
    # Never lose genuine isolated shadow regions that lie on tiny closed pockets.
    min_px = max(24, int(round(min_area_mm2 * px_per_mm * px_per_mm)))
    return _filter_min_area(locked, min_px)


def _keep_zones_mask(config: Any, shape_hw: tuple[int, int], bottom: bool) -> np.ndarray:
    """Return binary mask of Agent-declared keep zones and focus rect in upright board coordinates."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=bool)
    side = "bottom" if bottom else "top"
    rects: list[tuple[float, float, float, float]] = []
    focus = getattr(config, f"{side}_focus_rect", None)
    if focus is not None and len(focus) == 4:
        fx0, fy0, fx1, fy1 = (float(v) for v in focus)
        if 0.0 <= fx0 < fx1 <= 1.0 and 0.0 <= fy0 < fy1 <= 1.0:
            rects.append((fx0, fy0, fx1, fy1))
    zones = getattr(config, f"{side}_ink_zones", None) or []
    for z in zones:
        kind = z.get("kind") if isinstance(z, dict) else getattr(z, "kind", None)
        rect = z.get("rect") if isinstance(z, dict) else getattr(z, "rect", None)
        if kind == "keep" and rect and len(rect) == 4:
            rx0, ry0, rx1, ry1 = (float(v) for v in rect)
            if 0.0 <= rx0 < rx1 <= 1.0 and 0.0 <= ry0 < ry1 <= 1.0:
                rects.append((rx0, ry0, rx1, ry1))
    for rx0, ry0, rx1, ry1 in rects:
        x0 = max(0, int(np.floor(rx0 * w)))
        x1 = min(w, int(np.ceil(rx1 * w)))
        y0 = max(0, int(np.floor(ry0 * h)))
        y1 = min(h, int(np.ceil(ry1 * h)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _smooth_cel_mask(raw_mask: np.ndarray, px_per_mm: float, min_area_mm2: float = 1.4) -> np.ndarray:
    """Smooth shadow zone into sweeping cel-contour curves and drop tiny detached specks."""
    if not np.any(raw_mask):
        return np.zeros(raw_mask.shape, dtype=bool)
    r_close = max(2, int(round(0.35 * px_per_mm)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
    closed = cv2.morphologyEx(raw_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    sigma = max(1.0, 0.35 * px_per_mm)
    smooth = cv2.GaussianBlur(closed.astype(np.float32), (0, 0), sigma) >= 0.50
    min_px = max(24, int(round(min_area_mm2 * px_per_mm * px_per_mm)))
    return _filter_min_area(smooth, min_px)


def _lineart_enclosed_subject(existing_lines: np.ndarray, px_per_mm: float) -> np.ndarray | None:
    """Find enclosed character interior from ink strokes with 3-edge virtual hem closure."""
    h, w = existing_lines.shape
    ink_u8 = existing_lines.astype(np.uint8)
    r_close = max(7, int(round(1.8 * px_per_mm)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))
    closed = cv2.morphologyEx(ink_u8, cv2.MORPH_CLOSE, k_close)

    work = closed.copy()
    m_edge = max(3, int(round(0.03 * min(h, w))))
    bxs = np.flatnonzero(ink_u8[h - m_edge:, :].any(axis=0))
    if bxs.size >= 2:
        work[h - 1, int(bxs[0]) : int(bxs[-1]) + 1] = 1
    lys = np.flatnonzero(ink_u8[:, :m_edge].any(axis=1))
    if lys.size >= 2:
        splits = np.where(np.diff(lys) > int(0.12 * h))[0] + 1
        for seg in np.split(lys, splits):
            if seg[-1] - seg[0] >= int(0.05 * h):
                work[int(seg[0]) : int(seg[-1]) + 1, 0] = 1
    rys = np.flatnonzero(ink_u8[:, w - m_edge:].any(axis=1))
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
    subj = ff != 2
    ratio = float(subj.mean())
    if 0.06 <= ratio <= 0.92:
        return subj
    r_near = max(5, int(round(2.2 * px_per_mm)))
    k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_near + 1, 2 * r_near + 1))
    near_ink = cv2.dilate(ink_u8, k_near) > 0
    if 0.06 <= float(near_ink.mean()) <= 0.92:
        return near_ink
    return None


def _generate_hatching_lines(
    ink_density: np.ndarray,
    eligible: np.ndarray,
    px_per_mm: float,
    strength: float,
    *,
    allow_solid: bool = True,
    spacing_scale: float = 1.0,
    line_half_mm: float = 0.078,
    threshold_shift: float = 0.0,
    deep_threshold_shift: float = 0.0,
) -> np.ndarray:
    """Generate sleek single-direction +45 deg parallel manga hatching (NO coarse #### cross-hatch)."""
    del allow_solid
    h, w = ink_density.shape
    spacing_mid_mm = (0.84 - 0.22 * strength) * spacing_scale
    spacing_mid_px = max(4.4, spacing_mid_mm * px_per_mm)
    spacing_deep_px = max(2.6, 0.5 * spacing_mid_px)
    eff_half_mm = max(0.076, float(line_half_mm))
    line_half_px = max(0.85, eff_half_mm * px_per_mm)

    t_mid = max(0.12, 0.42 - 0.26 * strength) + threshold_shift
    t_deep = max(0.38, 0.70 - 0.22 * strength) + threshold_shift + deep_threshold_shift

    mid_zone = _smooth_cel_mask(eligible & (ink_density >= t_mid), px_per_mm, min_area_mm2=1.0) & eligible
    deep_zone = _smooth_cel_mask(eligible & (ink_density >= t_deep), px_per_mm, min_area_mm2=0.8) & eligible
    if not np.any(mid_zone) and not np.any(deep_zone):
        return np.zeros((h, w), dtype=bool)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inv_sqrt2 = 0.70710678
    proj = (xx + yy) * inv_sqrt2
    d_mid = np.abs((proj + 0.5 * spacing_mid_px) % spacing_mid_px - 0.5 * spacing_mid_px)
    d_deep = np.abs((proj + 0.5 * spacing_deep_px) % spacing_deep_px - 0.5 * spacing_deep_px)

    raw = (mid_zone & (d_mid <= line_half_px)) | (deep_zone & (d_deep <= line_half_px))
    if not np.any(raw):
        return raw
    # Prune tiny stub hatch ticks so only crisp long manga strokes remain.
    min_diag = max(5.0, 0.75 * px_per_mm)
    u8 = raw.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    if n <= 1:
        return np.zeros_like(raw, dtype=bool)
    diags = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = np.zeros(n, dtype=bool)
    keep[1:] = diags[1:] >= min_diag
    return keep[labels]


def apply_mono_shading_to_layers(
    layers: Any,
    work_rgb: np.ndarray,
    config: Any,
    *,
    bottom: bool = False,
    vectorize: bool = False,
) -> None:
    """Apply clean, matte-aware non-UV PCB shading with universal dense-lineart protection."""
    mode = getattr(config, "mono_shading_mode", "none")
    if mode == "none" or mode not in ("cel_duo", "four_tone", "halftone", "hatching"):
        return

    craft = config.craft_mode
    use_back_override = bottom and getattr(config, "back_craft_mode", "same") != "same"
    if use_back_override:
        craft = type(config.craft_mode)(config.back_craft_mode)
    if craft.value == "color_silk_enig":
        return

    board = layers.board
    h, w = layers.board_mask.shape[:2]
    src = _ensure_rgb_u8(work_rgb)
    if src.shape[:2] != (h, w):
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)

    raw_board_mask = layers.board_mask[:, ::-1] if bottom else layers.board_mask
    margin_px = max(2, int(round(max(0.45, float(config.edge_clearance_mm)) * board.px_per_mm)))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_px * 2 + 1, margin_px * 2 + 1))
    safe = cv2.erode((raw_board_mask > 0).astype(np.uint8), k_erode) > 0
    if not np.any(safe):
        return

    strength = float(np.clip(getattr(config, "mono_shading_strength", 55), 0, 100)) / 100.0
    if strength <= 0.01:
        return
    protect_skin = bool(getattr(config, "mono_protect_skin", True))

    mask_color_obj = (
        config.back_mask_color
        if use_back_override and getattr(config, "back_mask_color", None) is not None
        else getattr(config, "mask_color", "black")
    )
    silk_color_obj = (
        config.back_silk_color
        if use_back_override and getattr(config, "back_silk_color", None) is not None
        else getattr(config, "silk_color", "white")
    )
    mask_color_val = getattr(mask_color_obj, "value", str(mask_color_obj)).lower()
    silk_color_val = getattr(silk_color_obj, "value", str(silk_color_obj)).lower()
    dark_silk = _should_invert_silk_tone(mask_color_val, silk_color_val)

    hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV)
    source_is_lineart = float(hsv[:, :, 1].mean()) < 14.0

    copper_attr = "bottom_copper" if bottom else "top_copper"
    mask_open_attr = "bottom_mask_open" if bottom else "top_mask_open"
    silk_attr = "bottom_silk" if bottom else "top_silk"
    gold_attr = "bottom_gold_surface_mask" if bottom else "gold_surface_mask"
    emboss_attr = "bottom_emboss_mask" if bottom else "top_emboss_mask"
    gold_aa_attr = "bottom_gold_aa_alpha" if bottom else "top_gold_aa_alpha"
    silk_aa_attr = "bottom_silk_aa_alpha" if bottom else "top_silk_aa_alpha"

    cur_copper = getattr(layers, copper_attr)
    cur_mask_open = getattr(layers, mask_open_attr)
    cur_silk = getattr(layers, silk_attr)
    cur_gold = getattr(layers, gold_attr)
    if cur_copper is None or cur_silk is None:
        return

    existing_lines = (cur_silk > 0) | ((cur_gold > 0) if cur_gold is not None else False)
    # Crisp breathing gap around every ink/gold stroke on ALL substrate colors.
    halo_r = max(2, int(round(0.11 * board.px_per_mm)))
    line_buf = cv2.dilate(
        existing_lines.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_r * 2 + 1, halo_r * 2 + 1)),
    ) > 0

    copper_clr_r = max(3, int(round(0.22 * board.px_per_mm)))
    copper_line_buf = cv2.dilate(
        existing_lines.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (copper_clr_r * 2 + 1, copper_clr_r * 2 + 1)),
    ) > 0

    # Universal dense-lineart attenuation (protects intricate hair/eyes while letting dress folds shade cleanly).
    k_fine = max(5, int(round(1.3 * board.px_per_mm)) | 1)
    k_med = max(9, int(round(2.6 * board.px_per_mm)) | 1)
    lines_f = existing_lines.astype(np.float32)
    dens_fine = cv2.boxFilter(lines_f, cv2.CV_32F, (k_fine, k_fine))
    dens_med = cv2.boxFilter(lines_f, cv2.CV_32F, (k_med, k_med))
    dense = np.maximum(dens_fine * 1.15, dens_med)
    detail_atten = np.power(np.clip(1.0 - (dense - 0.095) / 0.145, 0.0, 1.0), 1.15).astype(np.float32)

    # Strictly intersect shading with the drawn lineart-enclosed figure so lineless
    # background flames/smoke around the character never get floating shading clouds.
    lineart_subject = _lineart_enclosed_subject(existing_lines, board.px_per_mm)
    subject_soft: np.ndarray
    tone_region: np.ndarray
    matte = None
    if not source_is_lineart:
        try:
            from .anime_matting import extract_character_matte
            matte = extract_character_matte(src, alpha=None)
        except Exception:
            matte = None

    has_matte = matte is not None and 0.04 <= float((matte >= 0.45).mean()) <= 0.94
    if lineart_subject is not None:
        if has_matte:
            inter = lineart_subject & (matte >= 0.25)
            subject = inter if float(inter.mean()) >= 0.05 else lineart_subject
            subject_soft = np.where(
                lineart_subject,
                np.clip((matte - 0.15) / 0.50, 0.25, 1.0),
                0.0,
            ).astype(np.float32)
        else:
            subject = lineart_subject
            subject_soft = lineart_subject.astype(np.float32)
        tone_region = subject & safe
    elif has_matte:
        subject = matte >= 0.35
        subject_soft = np.clip((matte - 0.20) / 0.55, 0.0, 1.0).astype(np.float32)
        tone_region = (matte >= 0.45) & safe
    else:
        subject = np.ones((h, w), dtype=bool)
        if not source_is_lineart:
            lab_bg = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
            border_px = np.concatenate((lab_bg[0], lab_bg[-1], lab_bg[:, 0], lab_bg[:, -1]))
            bg_med = np.median(border_px, axis=0)
            dist_bg = np.linalg.norm(lab_bg - bg_med, axis=2)
            bg_cand = (dist_bg < 22.0).astype(np.uint8)
            ff_bg = bg_cand.copy()
            ff_m2 = np.zeros((h + 2, w + 2), np.uint8)
            for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                if ff_bg[sy, sx] == 1:
                    cv2.floodFill(ff_bg, ff_m2, (sx, sy), 2)
            subject = ff_bg != 2
        if float(subject.mean()) < 0.04 or float(subject.mean()) > 0.96:
            subject = np.ones((h, w), dtype=bool)
        subject_soft = subject.astype(np.float32)
        tone_region = subject & safe

    sm = cv2.bilateralFilter(src, 9, 45, 9)
    skin_mask = _detect_skin_mask(sm, subject_hint=subject) if protect_skin else np.zeros((h, w), dtype=bool)
    keep_mask = _keep_zones_mask(config, (h, w), bottom=bottom)
    if protect_skin and np.any(skin_mask):
        sk_r = max(2, int(round(0.55 * board.px_per_mm)))
        skin_mask = cv2.dilate(
            skin_mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sk_r * 2 + 1, sk_r * 2 + 1)),
        ) > 0
    if np.any(keep_mask):
        skin_mask = skin_mask | keep_mask

    if source_is_lineart:
        ink_u8 = existing_lines.astype(np.uint8)
        if float(subject.mean()) < 0.08 or float(subject.mean()) > 0.92:
            close_r = max(5, int(round(0.7 * board.px_per_mm)))
            closed = cv2.morphologyEx(
                ink_u8, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r * 2 + 1, close_r * 2 + 1)),
            )
            cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(ink_u8)
            if cnts:
                cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
            if 0.04 < float(filled.mean()) < 0.95:
                subject = filled > 0
                subject_soft = subject.astype(np.float32)
        free = (subject & ~line_buf & safe).astype(np.uint8)
        acc = np.zeros((h, w), np.float32)
        offsets_mm = (0.16, 0.32, 0.52, 0.78)
        dir_x, dir_y = (-0.42, -0.82) if dark_silk else (0.42, 0.82)
        for dmm in offsets_mm:
            d = max(2.0, dmm * board.px_per_mm)
            M = np.float32([[1.0, 0.0, dir_x * d], [0.0, 1.0, dir_y * d]])
            shifted = cv2.warpAffine(free, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
            acc += ((free > 0) & (shifted == 0)).astype(np.float32)
        acc /= float(len(offsets_mm))
        eff_density = np.clip(acc * 1.45, 0.0, 1.0).astype(np.float32)
        eff_density = np.where(eff_density >= 0.14, np.maximum(eff_density, 0.52) * detail_atten, 0.0).astype(np.float32)
        lum = np.where(dark_silk, 1.0 - eff_density, eff_density).astype(np.float32)
        eligible = safe & ~line_buf & subject & (eff_density >= 0.10)
        if np.any(keep_mask):
            eligible = eligible & ~keep_mask
            eff_density = np.where(keep_mask, 0.0, eff_density)
    else:
        # Edge-preserving Lab L* cel tone field (inpainted at <= 768px to prevent ink bleed).
        lab_full = cv2.cvtColor(src, cv2.COLOR_RGB2LAB)
        l_chan = lab_full[:, :, 0]
        ink_u8 = existing_lines.astype(np.uint8) * 255
        max_dim = max(h, w)
        if max_dim > 768:
            sc = 768.0 / float(max_dim)
            sw = max(32, int(round(w * sc)))
            sh = max(32, int(round(h * sc)))
            l_small = cv2.resize(l_chan, (sw, sh), interpolation=cv2.INTER_AREA)
            m_small = cv2.resize(ink_u8, (sw, sh), interpolation=cv2.INTER_NEAREST)
            inp_l = cv2.inpaint(l_small, m_small, 3, cv2.INPAINT_TELEA)
            cel = cv2.bilateralFilter(inp_l, 9, 42, 9)
            cel = cv2.bilateralFilter(cel, 7, 30, 7)
            tone = cv2.resize(cel, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        else:
            inp_l = cv2.inpaint(l_chan, ink_u8, 3, cv2.INPAINT_TELEA)
            cel = cv2.bilateralFilter(inp_l, 9, 42, 9)
            cel = cv2.bilateralFilter(cel, 7, 30, 7)
            tone = cel.astype(np.float32)

        vals = tone[tone_region] if np.any(tone_region) else tone[safe]
        lo = float(np.percentile(vals, 5))
        hi = float(np.percentile(vals, 95))
        if hi - lo < 36.0:
            mid = 0.5 * (lo + hi)
            lo = max(0.0, mid - 18.0)
            hi = min(255.0, mid + 18.0)
        lum = np.clip((tone - lo) / max(1.0, hi - lo), 0.0, 1.0).astype(np.float32)

        if dark_silk:
            raw_tone = np.power(np.clip((0.80 - lum) / 0.80, 0.0, 1.0), 1.15).astype(np.float32)
            eff_density = (raw_tone * detail_atten * subject_soft).astype(np.float32)
            eligible = safe & ~line_buf & subject & (eff_density >= 0.08)
            if (protect_skin and np.any(skin_mask)) or np.any(keep_mask):
                excl = skin_mask if protect_skin else keep_mask
                eligible = eligible & ~excl
                eff_density = np.where(excl, 0.0, eff_density)
        else:
            raw_tone = np.power(np.clip((lum - 0.30) / 0.70, 0.0, 1.0), 1.25).astype(np.float32)
            eff_density = (raw_tone * detail_atten * subject_soft).astype(np.float32)
            eligible = safe & ~line_buf & subject & (eff_density >= 0.08)
            if (protect_skin and np.any(skin_mask)) or np.any(keep_mask):
                excl = skin_mask if protect_skin else keep_mask
                eligible = eligible & ~excl
                eff_density = np.where(excl, 0.0, eff_density)

    # Distance clearance for whole-circle halftone placement (zero clipped dots).
    clearance_px = cv2.distanceTransform((~line_buf & safe).astype(np.uint8), cv2.DIST_L2, 5)

    add_copper = np.zeros((h, w), dtype=bool)
    add_mask_open = np.zeros((h, w), dtype=bool)
    add_silk = np.zeros((h, w), dtype=bool)

    allow_enig = (
        craft.value != "mask_silk_only"
        and getattr(config.surface_finish, "value", str(config.surface_finish)) != "osp"
    )
    min_blk = max(36, int(round(0.45 * board.px_per_mm * board.px_per_mm)))
    close_k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    open_k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    if mode == "cel_duo":
        t_mid = max(0.20, 0.56 - 0.30 * strength)
        t_deep = max(0.45, 0.80 - 0.26 * strength)
        add_copper = _lineart_locked_smooth(
            eligible & (eff_density >= t_mid), existing_lines, board.px_per_mm, min_area_mm2=1.2,
        ) & safe & ~copper_line_buf & subject & ~keep_mask
        add_silk = _lineart_locked_smooth(
            eligible & (eff_density >= t_deep), existing_lines, board.px_per_mm, min_area_mm2=0.8,
        ) & safe & ~line_buf & subject & ~keep_mask
    elif mode == "four_tone":
        board_area = max(1, int(np.count_nonzero(safe)))
        enig_cap = int(board_area * 0.035)
        if dark_silk:
            shadow = 1.0 - lum
            mid_lo = max(0.24, 0.40 - 0.10 * strength)
            mid_hi = min(0.78, 0.66 + 0.08 * strength)
            raw_copper = safe & ~copper_line_buf & subject & (shadow >= mid_lo) & (shadow <= mid_hi)
            if protect_skin and np.any(skin_mask):
                raw_copper = raw_copper & ~skin_mask
            raw_copper = cv2.morphologyEx(raw_copper.astype(np.uint8), cv2.MORPH_CLOSE, close_k5)
            cel_sigma = max(0.8, 0.22 * board.px_per_mm)
            smooth_c = cv2.GaussianBlur(raw_copper.astype(np.float32), (0, 0), cel_sigma) >= 0.5
            add_copper = _filter_min_area(smooth_c & safe & ~copper_line_buf & subject, min_blk)
            silk_elig = eligible & (eff_density >= 0.42) & ~add_copper
            add_silk = _generate_halftone_dots(
                eff_density, silk_elig, board.px_per_mm, strength,
                allow_solid=False, clearance_px=clearance_px,
            )
            if allow_enig and not source_is_lineart:
                rim_cand = safe & ~copper_line_buf & ~add_silk & subject & (lum >= 0.90) & (detail_atten >= 0.55)
                if protect_skin and np.any(skin_mask):
                    rim_cand = rim_cand & ~skin_mask
                rim_cand = cv2.morphologyEx(rim_cand.astype(np.uint8), cv2.MORPH_OPEN, open_k3) > 0
                rim_cand = _filter_min_area(rim_cand, min_blk)
                if np.count_nonzero(rim_cand) <= enig_cap:
                    add_mask_open = rim_cand
                else:
                    cutoff = float(np.percentile(lum[rim_cand], 100.0 * (1.0 - enig_cap / max(1, np.count_nonzero(rim_cand)))))
                    add_mask_open = _filter_min_area(rim_cand & (lum >= cutoff), min_blk)
        else:
            mid_lo = max(0.22, 0.36 - 0.08 * strength)
            mid_hi = min(0.82, 0.70 + 0.08 * strength)
            raw_copper = safe & ~copper_line_buf & subject & (lum >= mid_lo) & (lum <= mid_hi)
            if protect_skin and np.any(skin_mask):
                raw_copper = raw_copper & ~skin_mask
            raw_copper = cv2.morphologyEx(raw_copper.astype(np.uint8), cv2.MORPH_CLOSE, close_k5)
            cel_sigma = max(0.8, 0.22 * board.px_per_mm)
            smooth_c = cv2.GaussianBlur(raw_copper.astype(np.float32), (0, 0), cel_sigma) >= 0.5
            add_copper = _filter_min_area(smooth_c & safe & ~copper_line_buf & subject, min_blk)
            silk_elig = eligible & (eff_density >= (0.42 if not source_is_lineart else 0.16)) & ~add_copper
            add_silk = _generate_halftone_dots(
                eff_density, silk_elig, board.px_per_mm, strength,
                allow_solid=False, clearance_px=clearance_px,
            )
            if allow_enig and not source_is_lineart:
                spec_cand = safe & ~copper_line_buf & ~add_silk & subject & (lum >= 0.88) & (detail_atten >= 0.55)
                if protect_skin and np.any(skin_mask):
                    spec_cand = spec_cand & ~skin_mask
                spec_cand = cv2.morphologyEx(spec_cand.astype(np.uint8), cv2.MORPH_OPEN, open_k3) > 0
                spec_cand = _filter_min_area(spec_cand, min_blk)
                if np.count_nonzero(spec_cand) <= enig_cap:
                    add_mask_open = spec_cand
                else:
                    cutoff = float(np.percentile(lum[spec_cand], 100.0 * (1.0 - enig_cap / max(1, np.count_nonzero(spec_cand)))))
                    add_mask_open = _filter_min_area(spec_cand & (lum >= cutoff), min_blk)
    elif mode == "halftone":
        t_start = max(0.08, 0.40 - 0.28 * strength)
        eligible_smooth = _lineart_locked_smooth(
            eligible & (eff_density >= t_start), existing_lines, board.px_per_mm, min_area_mm2=0.75,
        ) & safe & ~line_buf & subject & ~keep_mask
        add_silk = _generate_halftone_dots(
            eff_density, eligible_smooth, board.px_per_mm, strength,
            allow_solid=False, clearance_px=clearance_px,
        )
        if strength >= 0.35:
            t_deep = max(0.50, 0.82 - 0.22 * strength)
            add_copper = _lineart_locked_smooth(
                eligible & (eff_density >= t_deep), existing_lines, board.px_per_mm, min_area_mm2=1.2,
            ) & safe & ~copper_line_buf & subject & ~keep_mask
    elif mode == "hatching":
        hatch_elig = _lineart_locked_smooth(
            eligible, existing_lines, board.px_per_mm, min_area_mm2=0.8,
        ) & safe & ~line_buf & subject & ~keep_mask
        add_silk = _generate_hatching_lines(
            eff_density, hatch_elig, board.px_per_mm, strength,
            allow_solid=False, line_half_mm=0.078,
        )

    # Always enforce safe-board clipping on ALL three shading layers (copper, silk, mask open).
    add_copper = add_copper & safe
    add_silk = add_silk & safe
    add_mask_open = add_mask_open & safe

    if np.any(add_copper):
        cur_copper = (cur_copper > 0) | add_copper
        setattr(layers, copper_attr, (cur_copper.astype(np.uint8) * 255))
    if np.any(add_mask_open):
        cur_mask_open = (cur_mask_open > 0) | add_mask_open
        setattr(layers, mask_open_attr, (cur_mask_open.astype(np.uint8) * 255))
        if cur_gold is not None:
            new_gold = (cur_gold > 0) | add_mask_open
            setattr(layers, gold_attr, (new_gold.astype(np.uint8) * 255))
        gold_aa = getattr(layers, gold_aa_attr, None)
        if gold_aa is not None and gold_aa.shape == (h, w):
            sm_gold = _smooth_binary_aa(add_mask_open)
            setattr(layers, gold_aa_attr, np.maximum(gold_aa, sm_gold))
    if np.any(add_silk):
        cur_silk = (cur_silk > 0) | add_silk
        setattr(layers, silk_attr, (cur_silk.astype(np.uint8) * 255))
        silk_aa = getattr(layers, silk_aa_attr, None)
        if silk_aa is not None and silk_aa.shape == (h, w):
            sm_silk = _smooth_binary_aa(add_silk)
            setattr(layers, silk_aa_attr, np.maximum(silk_aa, sm_silk))

    fin_copper = getattr(layers, copper_attr)
    fin_open = getattr(layers, mask_open_attr)
    if fin_copper is not None and fin_open is not None:
        emboss = ((fin_copper > 0) & ~(fin_open > 0)).astype(np.uint8) * 255
        setattr(layers, emboss_attr, emboss)

    if not vectorize:
        overlays = getattr(layers, "shading_overlays", None)
        if isinstance(overlays, dict):
            prefix = "bottom" if bottom else "top"
            if np.any(add_copper):
                overlays[f"{prefix}_copper"] = _smooth_binary_aa(add_copper)
            else:
                overlays.pop(f"{prefix}_copper", None)
            if np.any(add_silk):
                overlays[f"{prefix}_silk"] = _smooth_binary_aa(add_silk)
            else:
                overlays.pop(f"{prefix}_silk", None)
            if np.any(add_mask_open):
                overlays[f"{prefix}_gold"] = _smooth_binary_aa(add_mask_open)
            else:
                overlays.pop(f"{prefix}_gold", None)
        return

    if np.any(add_copper) or np.any(add_mask_open) or np.any(add_silk):
        from .vector_image import (
            _mirror_board_mm_for_upright_bottom,
            build_board_safe_mask_in_src_px,
            vectorize_binary_mask_to_easyeda_image,
        )

        M_px_to_mm = np.array([
            [1.0 / board.px_per_mm, 0.0, 0.0],
            [0.0, 1.0 / board.px_per_mm, 0.0],
        ], dtype=np.float64)
        eff_board = _mirror_board_mm_for_upright_bottom(board) if bottom else board
        safe_mask = build_board_safe_mask_in_src_px(
            board.height_px, board.width_px, M_px_to_mm, eff_board,
            margin_mm=max(0.45, config.edge_clearance_mm),
        ) > 0
        add_copper = add_copper & safe_mask
        add_silk = add_silk & safe_mask
        add_mask_open = add_mask_open & safe_mask

        def _append_native(layer_id: int, bmask: np.ndarray) -> None:
            if not np.any(bmask):
                return
            spec = vectorize_binary_mask_to_easyeda_image(
                bmask, M_px_to_mm, board, mirror_x=bottom, filter_speckle=2,
            )
            if spec is None:
                return
            existing = layers.native_images.get(layer_id)
            if existing is None:
                layers.native_images[layer_id] = [spec]
            elif isinstance(existing, list):
                existing.append(spec)
            else:
                layers.native_images[layer_id] = [existing, spec]

        _append_native(2 if bottom else 1, add_copper)
        _append_native(4 if bottom else 3, add_silk)
        _append_native(6 if bottom else 5, add_mask_open)
