"""Ultra-fine 4x AI lineart/4-tone vectorization into native EasyEDA Pro cubic-Bezier IMAGE primitives."""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import tempfile
import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from shapely import STRtree, prepare
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from skimage.measure import find_contours

from .line_cleanup import apply_board_edits, clean_local_lineart, simplify_ink
from .ink_spacing import InkPlan, ease_boundary, spacing_field
from .models import BoardGeometry
from .registered_gold import InkWarp, Registration, make_warp
from .subtractive import color_regions, line_cutouts, tonal_regions, unified_subject

MM_TO_MIL = 1000.0 / 25.4
_TOK_RE = re.compile(r"[MmLlHhVvCcQqZz]|-?\d*\.?\d+(?:[eE][+-]?\d+)?")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRATCH = Path.home() / ".gemini" / "antigravity" / "scratch"
_LAB_OVERRIDE = os.environ.get("GOLDTRACE_LAB")
_LAB_ROOTS = (Path(_LAB_OVERRIDE).expanduser(),) if _LAB_OVERRIDE else (
    _REPO_ROOT.parent / "lineart_lab",
    _SCRATCH / "lineart_lab",
)
_LAB_PYTHON_CANDIDATES = tuple(
    root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    for root in _LAB_ROOTS
)
_CACHE_ROOT = Path(os.environ.get("GOLDTRACE_CACHE_DIR") or _REPO_ROOT / ".cache").expanduser()
_ORIGINAL_CACHE = _SCRATCH / "pcb-art-studio" / ".cache"
# Concurrent previews share a CPU and the same memory budget. Publish a completed PNG atomically.
_INFERENCE_LOCK = threading.Lock()


@dataclass
class EasyEDAImageSpec:
    """Native EasyEDA Pro V2.2 IMAGE record geometry (Y-up mil, centered at (0,0), nonzero fill)."""

    start_x: float
    start_y: float
    width: float
    height: float
    paths: list[list[Any]]
    # Preserve the path grouping from VTracer, including holes belonging to a solid.
    component_sizes: tuple[int, ...] = ()


# Store geometry only. Resolution, ink, substrate and finish are deliberately
# absent from the key. A changed drawing, crop, keepout or brush invalidates it.
_LINE_MASTERS: OrderedDict[bytes, tuple[EasyEDAImageSpec, str]] = OrderedDict()
_MASTER_LOCK = threading.Lock()
_ESRGAN_MEM_CACHE: OrderedDict[tuple[int, int, bytes], np.ndarray] = OrderedDict()
_ESRGAN_MEM_LOCK = threading.Lock()


def _master_key(board: BoardGeometry, drawing: np.ndarray, art: np.ndarray,
                edits: np.ndarray | None, options: tuple) -> bytes:
    digest = hashlib.sha256(repr((board.width_mm, board.height_mm, board.corner_radius_mm,
                                  board.holes, options)).encode())
    for layer in (drawing, art, edits, board.outline_mm, *board.cutouts_mm):
        if layer is None:
            digest.update(b"-")
        else:
            digest.update(repr((layer.shape, layer.dtype.str)).encode())
            digest.update(np.ascontiguousarray(layer))
    return digest.digest()


def _model_file(relative: str) -> Optional[Path]:
    return next((root / relative for root in (_REPO_ROOT, *_LAB_ROOTS) if (root / relative).is_file()), None)


def _read_prediction(path: Path, size: tuple[int, int], mode: str) -> Optional[np.ndarray]:
    if path.is_file():
        try:
            with Image.open(path) as png:
                if png.size == size:
                    return np.asarray(png.convert(mode), dtype=np.uint8)
        except (OSError, ValueError):
            # Treat a truncated old cache entry as a miss.
            pass
    return None


def _prediction_path(rgb: np.ndarray, model: str, cache_dir: Optional[Path]) -> Path:
    height, width = rgb.shape[:2]
    digest = hashlib.sha256(f"{height}x{width}:".encode("ascii"))
    digest.update(np.ascontiguousarray(rgb))
    return (cache_dir or _CACHE_ROOT / model) / (digest.hexdigest()[:24] + ".png")


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.uint8)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        return arr[:, :, :3]
    return arr


def _cached_prediction(
    rgb: np.ndarray,
    model: str,
    cache_dir: Optional[Path],
    predict: Callable[[Path, Path], None],
) -> np.ndarray:
    """Read compatible local/legacy predictions, writing only to the selected destination."""
    output = _prediction_path(rgb, model, cache_dir)
    scale, mode = (2, "L") if model == "anilines2x" else (4, "RGB")
    size = (rgb.shape[1] * scale, rgb.shape[0] * scale)
    with _INFERENCE_LOCK:
        cached = _read_prediction(output, size, mode)
        if cached is None and cache_dir is None:
            cached = _read_prediction(_ORIGINAL_CACHE / model / output.name, size, mode)
        if cached is not None:
            return cached

        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            source, target = Path(temp) / "source.png", Path(temp) / "result.png"
            Image.fromarray(rgb).save(source)
            predict(source, target)
            prediction = _read_prediction(target, size, mode)
            if prediction is None:
                raise RuntimeError("本地模型未输出完整图像，请检查模型与运行环境。")
            target.replace(output)
            return prediction


def _predict_esrgan(source: Path, target: Path) -> None:
    weights = _model_file("weights/RealESRGAN_x4plus_anime_6B.pth")
    if weights is None:
        raise RuntimeError("未找到 Real-ESRGAN 权重。")
    try:
        from .esrgan_worker import run_tiled_4x
        run_tiled_4x(weights, source, target)
        return
    except (ImportError, OSError, RuntimeError):
        pass

    python = next((p for p in _LAB_PYTHON_CANDIDATES if p.is_file()), None)
    if python is None:
        raise RuntimeError("未找到 Real-ESRGAN 运行环境。")
    worker = Path(__file__).with_name("esrgan_worker.py")
    subprocess.run(
        [str(python), "-B", str(worker), str(weights), str(source), str(target)],
        capture_output=True, timeout=240, check=True,
    )


def sharpen_4x_anime(rgb: np.ndarray, cache_dir: Optional[Path] = None) -> np.ndarray:
    """4x AI sharpen anime lineart / cel screenprints using cached Real-ESRGAN x4plus_anime_6B.

    Includes a 4-entry in-memory LRU cache so switching board shapes or crafts reuses
    the exact 4x master in < 1 ms without re-decoding PNGs or losing fine hairlines.
    """
    rgb_u8 = _ensure_rgb_u8(rgb)
    h, w = rgb_u8.shape[:2]
    if max(h, w) >= 2200 or max(h, w) < 128:
        return rgb_u8
    mem_key = None
    if cache_dir is None:
        mem_key = (h, w, hashlib.sha256(np.ascontiguousarray(rgb_u8)).digest())
        with _ESRGAN_MEM_LOCK:
            cached = _ESRGAN_MEM_CACHE.get(mem_key)
            if cached is not None:
                _ESRGAN_MEM_CACHE.move_to_end(mem_key)
                return cached.copy()
    try:
        result = _cached_prediction(rgb_u8, "esrgan4x", cache_dir, _predict_esrgan)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
        # Unsharp fallback only when Real-ESRGAN weights/env are unavailable.
        up = cv2.resize(rgb_u8, (w * 2, h * 2), interpolation=cv2.INTER_LANCZOS4)
        blur = cv2.GaussianBlur(up, (0, 0), 1.0)
        result = cv2.addWeighted(up, 1.35, blur, -0.35, 0)
    if mem_key is not None:
        with _ESRGAN_MEM_LOCK:
            _ESRGAN_MEM_CACHE[mem_key] = result
            if len(_ESRGAN_MEM_CACHE) > 4:
                _ESRGAN_MEM_CACHE.popitem(last=False)
    return result.copy()


def _predict_anilines(source: Path, target: Path) -> None:
    network = _model_file("repos/AniLines/network/line_extractor.py")
    weights = _model_file("weights/anilines_basic.pth")
    python = next((p for p in _LAB_PYTHON_CANDIDATES if p.is_file()), None)
    if network is None or weights is None or python is None:
        raise RuntimeError("本地 AniLines 组件不完整，请检查 GOLDTRACE_LAB 下的 .venv、repos/AniLines 和 weights/anilines_basic.pth。")
    worker = Path(__file__).with_name("anilines_worker.py")
    try:
        subprocess.run(
            [str(python), "-B", str(worker), str(network.parents[1]), str(weights), str(source), str(target)],
            capture_output=True, timeout=240, check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("本地 AniLines 提线超时，请缩小原图后重试。") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"本地 AniLines 提线失败（退出码 {exc.returncode}），请检查模型、PyTorch 和可用内存。") from exc


def extract_anilines_2x(
    raw_art_rgb: np.ndarray, cache_dir: Optional[Path] = None, *, required: bool = False,
) -> Optional[np.ndarray]:
    """Optional hybrid refinement may skip AniLines. An explicit local request must report errors."""
    rgb = _ensure_rgb_u8(raw_art_rgb)
    if max(rgb.shape[:2]) < 384:
        return None
    try:
        return _cached_prediction(rgb, "anilines2x", cache_dir, _predict_anilines)
    except RuntimeError:
        if required:
            raise
    except (OSError, ValueError) as exc:
        if required:
            raise RuntimeError("无法运行本地 AniLines，请检查模型路径与缓存目录的访问权限。") from exc
    return None


def generate_local_lineart(rgb: np.ndarray) -> np.ndarray:
    """Extract grayscale strokes in the full artwork frame, without auto-cropping."""
    if rgb.ndim not in (2, 3) or (rgb.ndim == 3 and rgb.shape[2] not in (3, 4)) or not rgb.size:
        raise RuntimeError("原图为空或格式无效，请重新上传。")
    art = _ensure_rgb_u8(rgb)
    height, width = art.shape[:2]
    long_edge = max(height, width)
    scale = min(1280, max(384, long_edge)) / long_edge
    size = (round(width * scale), round(height * scale))
    # The U-Net downsamples its 2x input four times.
    if min(size) < 8:
        raise RuntimeError("原图过窄，请裁剪或补边后再提线。")
    # On small compressed illustrations AniLines otherwise follows individual
    # JPEG steps and the two sides of every coarse pixel. Keep the original RGB
    # for printing and registration, enlarging only the full-frame model input.
    if 240 <= long_edge < 768 and np.ptp(art) > 32:
        large = sharpen_4x_anime(art)
        # Some stickers already have a distinct black ink layer on pale
        # colours. Extract those strokes once, not an outline of each edge.
        if np.mean(np.min(large, axis=2) >= 230) > .70:
            brightest = np.max(large, axis=2)
            black = np.mean(brightest < 32)
            if .01 < black < .15 and black > .75 * np.mean(brightest < 95):
                # A dark logo or isolated eyes do not define a complete figure.
                rows, cols = np.where(brightest < 60)
                if np.ptp(rows) > .45 * large.shape[0] and np.ptp(cols) > .45 * large.shape[1]:
                    return cv2.convertScaleAbs(brightest, alpha=3.)
        enlarged_edge = max(large.shape[:2])
        factor = min(1., 960 / enlarged_edge)
        target = (round(large.shape[1] * factor), round(large.shape[0] * factor))
        art = cv2.resize(large, target, interpolation=cv2.INTER_AREA)
    elif scale != 1:
        art = cv2.resize(art, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4)
    try:
        mask = extract_anilines_2x(art, required=True)
    except Exception:
        mask = None
    if mask is None or not np.any(mask < 145) or not np.any(mask >= 145):
        from .standalone_lineart import extract_builtin_local_lineart
        mask, _ = extract_builtin_local_lineart(art)
    return mask


def compute_ecc_matrix_mask_to_art(
    mask_rgb: np.ndarray,
    raw_art_rgb: np.ndarray,
    light_on_dark: Optional[bool] = None,
) -> np.ndarray:
    """Return 2x3 affine matrix mapping (x_mask, y_mask) -> (x_raw_art, y_raw_art)."""
    mh, mw = mask_rgb.shape[:2]
    ah, aw = raw_art_rgb.shape[:2]
    scale = min(1.0, 512.0 / float(max(ah, aw)))
    sw, sh = max(32, int(round(aw * scale))), max(32, int(round(ah * scale)))

    art_u8 = _ensure_rgb_u8(raw_art_rgb)
    art_g = cv2.resize(cv2.cvtColor(art_u8, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(art_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(art_g, cv2.CV_32F, 0, 1, ksize=3)
    e_art = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.4)
    e_art = np.clip(e_art / max(float(np.percentile(e_art, 99.0)), 1e-3), 0.0, 1.0).astype(np.float32)

    msk_g = cv2.cvtColor(_ensure_rgb_u8(mask_rgb), cv2.COLOR_RGB2GRAY)
    if light_on_dark is None:
        light_on_dark = float(np.median(msk_g)) < 128.0
    ink_f = (msk_g.astype(np.float32) / 255.0) if light_on_dark else ((255.0 - msk_g.astype(np.float32)) / 255.0)
    ink_s = cv2.resize(ink_f, (sw, sh), interpolation=cv2.INTER_AREA)
    e_msk = cv2.GaussianBlur(ink_s, (0, 0), 2.4).astype(np.float32)
    e_msk = np.clip(e_msk / max(float(np.percentile(e_msk, 99.0)), 1e-3), 0.0, 1.0).astype(np.float32)

    warp = np.eye(2, 3, dtype=np.float32)
    best_warp = warp.copy()
    best_corr = _edge_corr(e_art, e_msk)
    same_aspect = abs((aw / max(1.0, float(ah))) - (mw / max(1.0, float(mh)))) < 0.015
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)

    warp_tr = warp.copy()
    try:
        _, warp_tr = cv2.findTransformECC(e_art, e_msk, warp_tr, cv2.MOTION_TRANSLATION, crit)
        if abs(float(warp_tr[0, 2])) <= 0.08 * sw and abs(float(warp_tr[1, 2])) <= 0.08 * sh:
            w_msk = cv2.warpAffine(e_msk, warp_tr, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            c_tr = _edge_corr(e_art, w_msk)
            req_tr = 0.018 if same_aspect else 0.003
            if c_tr > best_corr + req_tr:
                best_warp = warp_tr
                best_corr = c_tr
    except cv2.error:
        pass

    warp_af = warp.copy()
    try:
        affine_corr, warp_af = cv2.findTransformECC(e_art, e_msk, warp_af, cv2.MOTION_AFFINE, crit)
        a00, a01, dx_a = float(warp_af[0, 0]), float(warp_af[0, 1]), float(warp_af[0, 2])
        a10, a11, dy_a = float(warp_af[1, 0]), float(warp_af[1, 1]), float(warp_af[1, 2])
        det = a00 * a11 - a01 * a10
        if (0.94 <= a00 <= 1.06 and 0.94 <= a11 <= 1.06
                and abs(a01) <= 0.015 and abs(a10) <= 0.015
                and 0.88 <= det <= 1.14
                and abs(dx_a) <= 0.08 * sw and abs(dy_a) <= 0.08 * sh):
            w_msk = cv2.warpAffine(e_msk, warp_af, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            c_af = _edge_corr(e_art, w_msk)
            req_af = 0.015 if same_aspect else 0.005
            # Different-aspect redraws need the small rotation as well as translation.
            # Full-size, same-aspect masks keep the stricter guard against drift.
            matched_redraw = not same_aspect and affine_corr > 0.40 and c_af >= best_corr - 0.002
            if matched_redraw or c_af > best_corr + req_af:
                best_warp = warp_af
    except cv2.error:
        pass

    w3 = np.vstack([best_warp.astype(np.float64), [0.0, 0.0, 1.0]])
    w_inv = np.linalg.inv(w3)
    s_a = np.array([[aw / sw, 0.0, 0.0], [0.0, ah / sh, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    s_m_inv = np.array([[sw / mw, 0.0, 0.0], [0.0, sh / mh, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (s_a @ w_inv @ s_m_inv)[:2, :]


def compose_aspect_fill_to_mm(raw_w: int, raw_h: int, board_w_mm: float, board_h_mm: float) -> np.ndarray:
    """Return 3x3 affine matrix mapping uncropped (x_raw, y_raw) -> center-cropped board (x_mm, y_mm)."""
    if abs(board_h_mm - board_w_mm * raw_h / raw_w) <= 0.005:
        # A board height rounded to a hundredth of a millimetre still uses the full image.
        return np.diag([board_w_mm / raw_w, board_h_mm / raw_h, 1.0])
    s = max(board_w_mm / float(max(1, raw_w)), board_h_mm / float(max(1, raw_h)))
    ox = (s * raw_w - board_w_mm) / 2.0
    oy = (s * raw_h - board_h_mm) / 2.0
    return np.array([
        [s, 0.0, -ox],
        [0.0, s, -oy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _mirror_board_mm_for_upright_bottom(board: BoardGeometry) -> BoardGeometry:
    """Mirror outline, cutouts, and holes horizontally so mm space matches upright back viewer."""
    w = board.width_mm
    return BoardGeometry(
        width_mm=board.width_mm,
        height_mm=board.height_mm,
        corner_radius_mm=board.corner_radius_mm,
        px_per_mm=board.px_per_mm,
        width_px=board.width_px,
        height_px=board.height_px,
        holes=[type(h)(w - h.x_mm, h.y_mm, h.diameter_mm, h.plated_gold_ring, h.ring_outer_diameter_mm)
               for h in board.holes],
        outline_mm=(np.column_stack((w - board.outline_mm[:, 0], board.outline_mm[:, 1]))
                    if board.outline_mm is not None else None),
        cutouts_mm=[np.column_stack((w - loop[:, 0], loop[:, 1])) for loop in board.cutouts_mm],
        shape_mode=board.shape_mode,
    )


def board_safe_region(board: BoardGeometry, margin_mm: float) -> BaseGeometry:
    """Upright board interior with routing, slots and drill keepouts in millimetres."""
    w_mm, h_mm = board.width_mm, board.height_mm
    if board.outline_mm is not None:
        safe = Polygon(board.outline_mm)
        if not safe.is_valid:
            safe = safe.buffer(0)
        safe = safe.buffer(-margin_mm, 12)
    else:
        r = min(board.corner_radius_mm, 0.45 * min(w_mm, h_mm))
        rect = Polygon([(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)])
        if r > 0:
            rect = rect.buffer(-r, 16).buffer(r, 16)
        safe = rect.buffer(-margin_mm, 16)

    for hole_loop in board.cutouts_mm:
        hp = Polygon(hole_loop)
        if not hp.is_valid:
            hp = hp.buffer(0)
        safe = safe.difference(hp.buffer(margin_mm, 12))
    for drill in board.holes:
        ring_r = max(drill.diameter_mm / 2.0 + 0.55, drill.ring_outer_diameter_mm / 2.0 + 0.45 if drill.plated_gold_ring else 0.0)
        from shapely.geometry import Point
        safe = safe.difference(Point(drill.x_mm, drill.y_mm).buffer(ring_r, 16))
    return safe


def build_board_safe_mask_in_src_px(
    src_h: int,
    src_w: int,
    M_src_to_mm: np.ndarray,
    board: BoardGeometry,
    margin_mm: float = 0.45,
) -> np.ndarray:
    """Rasterize safe board interior (minus cutouts and drill holes) in source pixel coords."""
    safe = board_safe_region(board, margin_mm)

    M3 = np.vstack([M_src_to_mm[:2, :], [0.0, 0.0, 1.0]])
    M_mm_to_src = np.linalg.inv(M3)[:2, :]

    def ring_to_px(coords) -> np.ndarray:
        arr = np.asarray(coords, dtype=np.float64)
        hom = np.column_stack([arr[:, 0], arr[:, 1], np.ones(len(arr))])
        px = (M_mm_to_src @ hom.T).T
        return np.rint(px).astype(np.int32)

    mask = np.zeros((src_h, src_w), dtype=np.uint8)
    parts = (safe,) if safe.geom_type == "Polygon" else getattr(safe, "geoms", ())
    for part in parts:
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        tmp = np.zeros((src_h, src_w), dtype=np.uint8)
        cv2.fillPoly(tmp, [ring_to_px(part.exterior.coords)], 255)
        for hr in part.interiors:
            cv2.fillPoly(tmp, [ring_to_px(hr.coords)], 0)
        mask |= tmp
    return mask


def _parse_svg_subpaths(svg_text: str, map_pt_fn: Callable[[float, float], tuple[float, float]]) -> list[list[dict]]:
    root = ET.fromstring(svg_text)
    parsed_paths: list[list[dict]] = []

    for elem in root.iter():
        if not elem.tag.endswith("path"):
            continue
        fill = (elem.attrib.get("fill") or "").lower()
        if fill in ("#ffffff", "white", "none", "#fefefe", "#fdfdfd"):
            continue
        d = elem.attrib.get("d", "")
        if not d:
            continue
        tx = ty = 0.0
        m_tr = re.search(r"translate\(\s*([-\d.]+)[,\s]+([-\d.]+)\s*\)", elem.attrib.get("transform", ""))
        if m_tr:
            tx, ty = float(m_tr.group(1)), float(m_tr.group(2))

        tokens = _TOK_RE.findall(d)
        subpaths: list[dict] = []
        start_pt: Optional[tuple[float, float]] = None
        segs: list[tuple] = []
        cx = cy = sx = sy = 0.0
        i, cmd = 0, None

        def flush_subpath() -> None:
            nonlocal start_pt, segs
            if start_pt is not None and len(segs) >= 2:
                last_end = segs[-1][-1]
                if math.hypot(last_end[0] - start_pt[0], last_end[1] - start_pt[1]) > 1e-4:
                    segs.append(("L", start_pt))
                subpaths.append({"start": start_pt, "segs": segs})
            start_pt = None
            segs = []

        while i < len(tokens):
            t = tokens[i]
            if t.isalpha():
                cmd = t
                i += 1
                if cmd in ("Z", "z"):
                    flush_subpath()
                    cx, cy = sx, sy
                continue
            if cmd in ("M", "m"):
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "m":
                    nx += cx
                    ny += cy
                flush_subpath()
                cx, cy = sx, sy = nx, ny
                start_pt = map_pt_fn(cx + tx, cy + ty)
                cmd = "L" if cmd == "M" else "l"
            elif cmd in ("L", "l"):
                nx, ny = float(tokens[i]), float(tokens[i + 1])
                i += 2
                if cmd == "l":
                    nx += cx
                    ny += cy
                cx, cy = nx, ny
                segs.append(("L", map_pt_fn(cx + tx, cy + ty)))
            elif cmd in ("H", "h"):
                nx = float(tokens[i])
                i += 1
                cx = cx + nx if cmd == "h" else nx
                segs.append(("L", map_pt_fn(cx + tx, cy + ty)))
            elif cmd in ("V", "v"):
                ny = float(tokens[i])
                i += 1
                cy = cy + ny if cmd == "v" else ny
                segs.append(("L", map_pt_fn(cx + tx, cy + ty)))
            elif cmd in ("C", "c"):
                x1c, y1c, x2c, y2c, x3c, y3c = map(float, tokens[i:i + 6])
                i += 6
                if cmd == "c":
                    x1c += cx; y1c += cy; x2c += cx; y2c += cy; x3c += cx; y3c += cy
                segs.append((
                    "C",
                    map_pt_fn(x1c + tx, y1c + ty),
                    map_pt_fn(x2c + tx, y2c + ty),
                    map_pt_fn(x3c + tx, y3c + ty),
                ))
                cx, cy = x3c, y3c
            elif cmd in ("Q", "q"):
                x1q, y1q, x2q, y2q = map(float, tokens[i:i + 4])
                i += 4
                if cmd == "q":
                    x1q += cx; y1q += cy; x2q += cx; y2q += cy
                p0 = map_pt_fn(cx + tx, cy + ty)
                q1 = map_pt_fn(x1q + tx, y1q + ty)
                p2 = map_pt_fn(x2q + tx, y2q + ty)
                c1 = (p0[0] + (2.0 / 3.0) * (q1[0] - p0[0]), p0[1] + (2.0 / 3.0) * (q1[1] - p0[1]))
                c2 = (p2[0] + (2.0 / 3.0) * (q1[0] - p2[0]), p2[1] + (2.0 / 3.0) * (q1[1] - p2[1]))
                segs.append(("C", c1, c2, p2))
                cx, cy = x2q, y2q
            else:
                i += 1
        flush_subpath()
        if subpaths:
            parsed_paths.append(subpaths)
    return parsed_paths


@lru_cache(maxsize=4)
def _cubic_weights(steps: int) -> list[tuple[float, float, float, float]]:
    """Reuse the same polynomial weights for all cubic segments at a given resolution."""
    weights = []
    for step in range(1, steps + 1):
        u = step / steps
        mu = 1.0 - u
        weights.append((mu**3, 3 * mu**2 * u, 3 * mu * u**2, u**3))
    return weights


def _sample_subpath_points(sp: dict, bezier_steps: int = 8) -> list[tuple[float, float]]:
    pts = [sp["start"]]
    curr = sp["start"]
    weights = _cubic_weights(bezier_steps)
    for seg in sp["segs"]:
        if seg[0] == "L":
            curr = seg[1]
            pts.append(curr)
        else:
            _, c1, c2, end = seg
            for a, b, c, d in weights:
                pts.append((
                    a * curr[0] + b * c1[0] + c * c2[0] + d * end[0],
                    a * curr[1] + b * c1[1] + c * c2[1] + d * end[1],
                ))
            curr = end
    return pts


def _reverse_subpath(sp: dict) -> dict:
    curr = sp["start"]
    pairs = []
    for seg in sp["segs"]:
        if seg[0] == "L":
            pairs.append((curr, "L", seg[1]))
            curr = seg[1]
        else:
            _, c1, c2, end = seg
            pairs.append((curr, "C", c1, c2, end))
            curr = end
    rev_segs = []
    for item in reversed(pairs):
        if item[1] == "L":
            rev_segs.append(("L", item[0]))
        else:
            p0, _, c1, c2, _ = item
            rev_segs.append(("C", c2, c1, p0))
    return {"start": curr, "segs": rev_segs}


def _enforce_nonzero_winding(
    parsed_paths: list[list[dict]], component_sizes: Optional[list[int]] = None,
) -> list[dict]:
    all_subpaths: list[dict] = []
    for group in parsed_paths:
        polys = []
        valid_sps = []
        for sp in group:
            pts = _sample_subpath_points(sp, bezier_steps=8)
            if len(pts) < 4:
                continue
            arr = np.asarray(pts, dtype=np.float64)
            area2 = float(np.sum(arr[:-1, 0] * arr[1:, 1] - arr[1:, 0] * arr[:-1, 1]))
            if abs(area2) < 1e-4:
                continue
            poly = Polygon(arr)
            if not poly.is_valid:
                poly = poly.buffer(0)
            area = poly.area
            if poly.is_empty or area < 1e-4:
                continue
            polys.append((poly, poly.representative_point(), area2, area))
            valid_sps.append(sp)

        if valid_sps and component_sizes is not None:
            component_sizes.append(len(valid_sps))
        # One continuous contour can contain hundreds of counters. Only check enclosing
        # candidates, keeping the same point-in-polygon and area rules for nesting.
        index = None
        if len(polys) > 12:
            shapes = [entry[0] for entry in polys]
            prepare(shapes)
            index = STRtree(shapes)
        for sp, (_, rep, area2, area) in zip(valid_sps, polys):
            depth = 0
            candidates = range(len(polys)) if index is None else index.query(rep)
            for candidate in candidates:
                other_poly, _, _, other_area = polys[candidate]
                if other_area > area and other_poly.contains(rep):
                    depth += 1
            want_positive = (depth % 2 == 0)
            if (area2 > 0.0) != want_positive:
                sp = _reverse_subpath(sp)
            all_subpaths.append(sp)
    return all_subpaths


def _mirror_subpath_x(sp: dict, w_mil: float) -> dict:
    def mx(pt: tuple[float, float]) -> tuple[float, float]:
        return (w_mil - pt[0], pt[1])

    new_segs = []
    for seg in sp["segs"]:
        if seg[0] == "L":
            new_segs.append(("L", mx(seg[1])))
        else:
            new_segs.append(("C", mx(seg[1]), mx(seg[2]), mx(seg[3])))
    return _reverse_subpath({"start": mx(sp["start"]), "segs": new_segs})


def _clamp_subpath(sp: dict, w_mil: float, h_mil: float) -> dict:
    def cl(pt: tuple[float, float]) -> tuple[float, float]:
        return (max(0.0, min(w_mil, pt[0])), max(-h_mil, min(0.0, pt[1])))

    new_segs = []
    for seg in sp["segs"]:
        if seg[0] == "L":
            new_segs.append(("L", cl(seg[1])))
        else:
            new_segs.append(("C", cl(seg[1]), cl(seg[2]), cl(seg[3])))
    return {"start": cl(sp["start"]), "segs": new_segs}


def _serialize_subpaths(subpaths: list[dict]) -> Optional[EasyEDAImageSpec]:
    if not subpaths:
        return None
    points = []
    for sp in subpaths:
        points.append(sp["start"])
        for seg in sp["segs"]:
            points.extend(seg[1:])
    coordinates = np.asarray(points, dtype=np.float64)
    min_x, min_y = coordinates.min(axis=0)
    max_x, max_y = coordinates.max(axis=0)
    width = round(max_x - min_x, 3)
    height = round(max_y - min_y, 3)
    if width <= 0 or height <= 0:
        return None
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0

    # Keep the original order of start points, endpoints and cubic controls.
    # Vectorized rounding avoids two Python/Numpy scalar calls per point.
    centered = iter(np.round(coordinates - (cx, cy), 3).tolist())
    encoded_paths: list[list[Any]] = []
    for sp in subpaths:
        arr: list[Any] = next(centered)
        in_l = False
        for seg in sp["segs"]:
            if seg[0] == "L":
                if not in_l:
                    arr.append("L")
                    in_l = True
                arr.extend(next(centered))
            else:
                in_l = False
                arr.append("C")
                for _ in seg[1:]:
                    arr.extend(next(centered))
        sx0, sy0 = arr[0], arr[1]
        if arr[-2] != sx0 or arr[-1] != sy0:
            if in_l:
                arr.extend([sx0, sy0])
            else:
                arr.extend(["L", sx0, sy0])
        encoded_paths.append(arr)

    return EasyEDAImageSpec(
        start_x=round(min_x, 3),
        start_y=round(max_y, 3),
        width=width,
        height=height,
        paths=encoded_paths,
    )


def _smooth_ink_boundary(points: np.ndarray, radius: float) -> np.ndarray:
    """Smooth long sweeps along the boundary without rounding off pen tips."""
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    count = max(12, round(distance[-1]))
    steps = np.arange(count) * distance[-1] / count
    samples = np.column_stack([np.interp(steps, distance, axis) for axis in points.T])
    # Long runs benefit from a wider filter. At a corner or a pen tip, bound
    # the extra motion relative to a lightly smoothed version of the outline.
    sigma = min(radius, count / 18.)
    fine = gaussian_filter1d(samples, min(1.45, sigma), axis=0, mode="wrap")
    broad = gaussian_filter1d(samples, sigma, axis=0, mode="wrap")
    motion = broad - fine
    local = fine + motion / np.sqrt(1 + np.sum(motion**2, axis=1, keepdims=True) / .85**2)
    if sigma < 2.:
        return local

    # Compensate for shrinkage on arcs. Combining Gaussians with variances
    # in a 1:3 ratio cancels their second-order shift along the normal.
    sweep = gaussian_filter1d(samples, sigma * 1.8, axis=0, mode="wrap")
    wide = gaussian_filter1d(samples, sigma * 1.8 * np.sqrt(3), axis=0, mode="wrap")
    bend = sweep - wide
    correction = sweep + .5 * bend - local
    # At hairpins keep the local fit. Elsewhere limit additional movement
    # to just over one pixel in the original line map, even at a junction.
    turn = np.sum(bend**2, axis=1, keepdims=True) / (.56 * sigma)**2
    weight = 1 / (1 + turn**2)
    sweep_fit = local + weight * correction / np.sqrt(1 + np.sum(correction**2, axis=1, keepdims=True) / 1.12**2)
    # Bound the two smoothing passes together. Otherwise opposite sides of a
    # fine stroke can move past each other and break a continuous hairline.
    delta = sweep_fit - fine
    return fine + delta / np.sqrt(1 + np.sum(delta**2, axis=1, keepdims=True) / .55**2)


def _fit_ink_cubics(points: np.ndarray) -> np.ndarray:
    """Fit a periodic Hermite curve, subdividing only where the outline needs it."""
    count = len(points)
    tangent = .5 * (np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0))
    knots = np.arange(0, count, max(1, count // 5))
    while True:
        length = np.diff(np.r_[knots, count])
        end = np.roll(knots, -1)
        first = points[knots] + tangent[knots] * length[:, None] / 3
        second = points[end] - tangent[end] * length[:, None] / 3
        # Test every sample, including the wrap-around interval. A long
        # near-straight segment must not overshoot into a neighboring stroke.
        segment = np.repeat(np.arange(len(knots)), length)
        t = ((np.arange(count) - knots[segment]) / length[segment])[:, None]
        u = 1 - t
        fitted = (u**3 * points[knots[segment]] + 3*u*u*t * first[segment]
                  + 3*u*t*t * second[segment] + t**3 * points[end[segment]])
        squared_error = np.sum((fitted - points)**2, axis=1)
        split = np.maximum.reduceat(squared_error, knots) > .10**2
        if not split.any():
            return np.stack((first, second, points[end]), axis=1)
        knots = np.sort(np.r_[knots, knots[split] + length[split] // 2])


def _trace_local_ink(
    ink: np.ndarray, transform: np.ndarray, edge_gray: np.ndarray | None = None,
    plan: InkPlan | None = None,
) -> tuple[list[dict], list[int]]:
    """Trace each foreground island with its counters and optional grey edge samples."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=4)
    pitch = math.sqrt(abs(np.linalg.det(transform[:, :2])))
    radius = min(4.6, max(2., .21 / max(pitch, 1e-6)))
    field = spacing_field(ink, transform, plan) if plan else None
    paths = []
    sizes = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < 2:
            continue
        selected = labels[y:y + height, x:x + width] == label
        if edge_gray is not None:
            # Respect the binary decision at every sample (including brush
            # edits). Interpolate the boundary *inside* that half-pixel band
            # instead of flattening a rounded nib to a staircase.
            values = edge_gray[y:y + height, x:x + width].astype(np.float32)
            fraction = np.maximum(0., 1. - values / 218.)
            weight = .53 + .33 * fraction**1.25
            weight[values >= 218] = 1.
            region = np.pad(selected * weight, 1)
        else:
            region = np.pad(selected, 1)
        # High-valued ink is 4-connected. Its outer loop has positive
        # winding after Y inversion, and every hole has the opposite sign.
        loops = find_contours(region, .5, fully_connected="low", positive_orientation="high")
        if edge_gray is not None and len(loops) > 1:
            # Ignore only enclosed pinholes below print resolution. A long
            # narrow counter separating two locks of hair is still meaningful.
            loops = [loop for index, loop in enumerate(loops) if index == 0
                     or np.ptp(loop, axis=0).max() * pitch >= .215
                     or cv2.contourArea(loop.astype(np.float32)) * pitch**2 >= .014]
        for loop in loops:
            # Convert (row, column) centers to the unpadded pixel-edge frame.
            points = loop[:, ::-1] + (x - .5, y - .5)
            boundary = _smooth_ink_boundary(points, radius)
            if field is not None:
                boundary = ease_boundary(boundary, field)
            curves = _fit_ink_cubics(boundary)
            mil = (curves @ transform[:, :2].T + transform[:, 2]) * (MM_TO_MIL, -MM_TO_MIL)
            controls = mil.tolist()
            paths.append({"start": controls[-1][-1],
                          "segs": [("C", a, b, end) for a, b, end in controls]})
        sizes.append(len(loops))
    return paths, sizes


def vectorize_binary_mask_to_easyeda_image(
    ink_bool: np.ndarray,
    M_src_to_mm: np.ndarray,
    board: BoardGeometry,
    mirror_x: bool = False,
    filter_speckle: int = 2,
    refine_grid: bool = False,
    ink_warp: InkWarp | None = None,
    edge_gray: np.ndarray | None = None,
    plan: InkPlan | None = None,
) -> Optional[EasyEDAImageSpec]:
    """Trace predicted ink or an imported master into native EasyEDA IMAGE curves."""
    if not np.any(ink_bool):
        return None
    w_mil = board.width_mm * MM_TO_MIL
    h_mil = board.height_mm * MM_TO_MIL
    if refine_grid or edge_gray is not None:
        subpaths, component_sizes = _trace_local_ink(ink_bool, M_src_to_mm, edge_gray, plan)
    else:
        subpaths, component_sizes = _trace_imported_ink(ink_bool, M_src_to_mm, filter_speckle)
    if ink_warp is not None:
        subpaths = ink_warp.transform_paths(subpaths, MM_TO_MIL)
    subpaths = [_clamp_subpath(sp, w_mil, h_mil) for sp in subpaths]
    spec = _serialize_subpaths(subpaths)
    if spec is not None:
        if mirror_x:
            # Bottom IMAGEs run leftward from their right-hand anchor in EasyEDA Pro.
            spec.start_x = round(w_mil - spec.start_x, 3)
        spec.component_sizes = tuple(component_sizes)
    return spec


def _trace_imported_ink(
    ink_bool: np.ndarray, M_src_to_mm: np.ndarray, filter_speckle: int,
) -> tuple[list[dict], list[int]]:
    import vtracer

    bw = np.where(ink_bool, 0, 255).astype(np.uint8)
    png = BytesIO()
    Image.fromarray(bw).save(png, format="PNG", compress_level=1)
    vcfg = vtracer.Config.bw()
    vcfg.filter_speckle = filter_speckle
    vcfg.corner_threshold = 55
    vcfg.length_threshold = 3.0
    vcfg.path_precision = 3
    vcfg.binary_threshold = 128
    svg = vcfg.convert_bytes(png.getvalue())

    M = M_src_to_mm

    def map_src_to_ymil(x_p: float, y_p: float) -> tuple[float, float]:
        xmm = M[0, 0] * x_p + M[0, 1] * y_p + M[0, 2]
        ymm = M[1, 0] * x_p + M[1, 1] * y_p + M[1, 2]
        return (xmm * MM_TO_MIL, -ymm * MM_TO_MIL)

    parsed = _parse_svg_subpaths(svg, map_src_to_ymil)

    component_sizes: list[int] = []
    subpaths = _enforce_nonzero_winding(parsed, component_sizes)
    return subpaths, component_sizes


def rasterize_easyeda_image_aa(
    spec: Optional[EasyEDAImageSpec],
    board: BoardGeometry,
    is_bottom: bool = False,
    ssaa: int = 3,
    *,
    contour_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize upright-stored EasyEDAImageSpec at 3x SSAA -> (bin_mask_u8, aa_alpha_f32)."""
    h, w = board.height_px, board.width_px
    if spec is None or not spec.paths:
        return np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.float32)
    w_mil = board.width_mm * MM_TO_MIL
    h_mil = board.height_mm * MM_TO_MIL
    # Recover upright viewer center X: Top uses start_x + width/2; Bottom mirrors back from start_x
    cx_up = ((w_mil - spec.start_x) + spec.width / 2.0) if is_bottom else (spec.start_x + spec.width / 2.0)
    cy_up = spec.start_y - spec.height / 2.0
    sw, sh = w * ssaa, h * ssaa
    sx = float(sw) / max(w_mil, 1e-6)
    sy = float(sh) / max(h_mil, 1e-6)

    accum = np.zeros((sh, sw), dtype=np.int32)
    weights = _cubic_weights(10)
    for sp in spec.paths:
        pts = []
        curr = (float(sp[0]) + cx_up, float(sp[1]) + cy_up)
        pts.append(curr)
        k = 2
        cmd = None
        while k < len(sp):
            tok = sp[k]
            if isinstance(tok, str):
                cmd = tok
                k += 1
                continue
            if cmd == "L":
                curr = (float(sp[k]) + cx_up, float(sp[k + 1]) + cy_up)
                k += 2
                pts.append(curr)
            elif cmd == "C":
                x1, y1, x2, y2, x3, y3 = [float(v) for v in sp[k:k + 6]]
                k += 6
                p1 = (x1 + cx_up, y1 + cy_up)
                p2 = (x2 + cx_up, y2 + cy_up)
                p3 = (x3 + cx_up, y3 + cy_up)
                for a, b, c, d in weights:
                    pts.append((
                        a * curr[0] + b * p1[0] + c * p2[0] + d * p3[0],
                        a * curr[1] + b * p1[1] + c * p2[1] + d * p3[1],
                    ))
                curr = p3
            else:
                k += 1
        if len(pts) < 4:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        area2 = float(np.sum(arr[:-1, 0] * arr[1:, 1] - arr[1:, 0] * arr[:-1, 1]))
        px = np.rint(arr[:, 0] * sx).astype(np.int32)
        py = np.rint((-arr[:, 1]) * sy).astype(np.int32)
        # Preserve nonzero winding without clearing and adding the entire board per path.
        contour = np.column_stack((px, py))
        if contour_mask is not None:
            # Thin strokes with nested cutouts can cancel on a coarse proof
            # grid. Retain both edges as guard rails for ordinary screen ink.
            cv2.polylines(contour_mask, [contour // ssaa], True, 255, 1)
        x, y, width, height = cv2.boundingRect(contour)
        right, bottom = min(sw, x + width), min(sh, y + height)
        left, top = max(0, x), max(0, y)
        if left >= right or top >= bottom:
            continue
        region = accum[top:bottom, left:right]
        single = np.zeros(region.shape, dtype=np.uint8)
        cv2.fillPoly(single, [contour], 1, offset=(-left, -top))
        if area2 > 0:
            region += single
        else:
            region -= single

    cov = cv2.resize((accum > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    bin_mask = np.where(cov >= 0.12, np.uint8(255), np.uint8(0))
    return bin_mask, cov


def rasterize_easyeda_image_to_board_mask(
    spec: Optional[EasyEDAImageSpec],
    board: BoardGeometry,
    mirrored_cam: bool = False,
) -> np.ndarray:
    """Rasterize an EasyEDAImageSpec back onto (board.height_px, board.width_px) uint8 (0/255)."""
    return rasterize_easyeda_image_aa(spec, board, is_bottom=mirrored_cam, ssaa=3)[0]


def _line_cutoff(default: int, line_threshold: float) -> int:
    """Keep the original cutoff at the slider midpoint for each source."""
    change = (line_threshold - 0.5) * 1.6
    extent = (255 - default) if change >= 0 else default
    return max(1, min(255, round(default + change * extent)))


def _prepare_imported_lineart(
    lineart_rgb: np.ndarray,
    raw_art_rgb: np.ndarray,
    board: BoardGeometry,
    threshold: int,
    use_esrgan: bool,
    polarity: str,
    use_hybrid_anilines: bool,
    line_threshold: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Register an external mask, optionally refining its edges with local AniLines."""
    raw_gray = cv2.cvtColor(_ensure_rgb_u8(lineart_rgb), cv2.COLOR_RGB2GRAY)
    if polarity == "auto":
        is_light_on_dark = float(np.median(raw_gray)) < 128.0
    else:
        is_light_on_dark = polarity == "light_on_dark"

    if (not use_hybrid_anilines and raw_gray.shape == raw_art_rgb.shape[:2]
            and np.array_equal(raw_gray, cv2.cvtColor(_ensure_rgb_u8(raw_art_rgb), cv2.COLOR_RGB2GRAY))):
        # The supplied artwork is the black and white drawing itself.
        height, width = raw_gray.shape
        cutoff = 128
        # A hairline in a compressed ink drawing can be represented by two
        # gray half-pixels. Interpolate before thresholding to keep it joined.
        if (not is_light_on_dark and max(width, height) < 1600
                and np.mean(raw_gray >= 232) > .78
                and np.mean((raw_gray > 16) & (raw_gray < 224)) > .035):
            factor = min(4, 2400 // max(width, height))
            if factor > 1:
                width, height = width * factor, height * factor
                raw_gray = cv2.resize(raw_gray, (width, height), interpolation=cv2.INTER_LANCZOS4)
            cutoff = 185
        mapping = compose_aspect_fill_to_mm(width, height, board.width_mm, board.height_mm)
        limit = _line_cutoff(cutoff, line_threshold)
        ink = raw_gray > 255 - limit if is_light_on_dark else raw_gray < limit
        return ink, mapping[:2], "light_on_dark" if is_light_on_dark else "dark_on_light"
    sharp_4x = sharpen_4x_anime(lineart_rgb) if use_esrgan else _ensure_rgb_u8(lineart_rgb)
    g4 = cv2.cvtColor(sharp_4x, cv2.COLOR_RGB2GRAY)

    # Compose exact M_mask_to_raw -> M_raw_to_mm (matches _fit_back_rgb / aspect-fill crop!)
    M_mask_to_raw = compute_ecc_matrix_mask_to_art(sharp_4x, raw_art_rgb, light_on_dark=is_light_on_dark)
    ah, aw = raw_art_rgb.shape[:2]

    ani_2x = extract_anilines_2x(raw_art_rgb) if use_hybrid_anilines else None
    if ani_2x is not None:
        ah2, aw2 = ani_2x.shape[:2]
        M_to_2x = M_mask_to_raw.copy()
        M_to_2x[0, :] *= float(aw2) / float(max(1, aw))
        M_to_2x[1, :] *= float(ah2) / float(max(1, ah))
        g_nano_2x = cv2.warpAffine(
            g4,
            M_to_2x,
            (aw2, ah2),
            flags=cv2.INTER_AREA if aw2 < g4.shape[1] else cv2.INTER_CUBIC,
            borderValue=0 if is_light_on_dark else 255,
        )
        ink_ani = ani_2x < _line_cutoff(145, line_threshold)
        nano_cutoff = _line_cutoff(165, line_threshold)
        ink_nano = (g_nano_2x > (255 - nano_cutoff)) if is_light_on_dark else (g_nano_2x < nano_cutoff)
        k_gate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        ani_gated = ink_ani & (cv2.dilate(ink_nano.astype(np.uint8), k_gate) > 0)
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(ani_gated.astype(np.uint8), connectivity=8)
        if n_c > 1:
            areas = st_c[1:, cv2.CC_STAT_AREA]
            diags = np.hypot(st_c[1:, cv2.CC_STAT_WIDTH], st_c[1:, cv2.CC_STAT_HEIGHT])
            keep_ids = np.where((areas >= 28) | (diags >= 18.0))[0] + 1
            ani_clean = np.isin(lbl_c, keep_ids) if len(keep_ids) else np.zeros_like(ani_gated)
        else:
            ani_clean = np.zeros_like(ani_gated)
        k_rep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        ani_zone = cv2.dilate(ani_clean.astype(np.uint8), k_rep) > 0
        fused = ani_clean | (ink_nano & (~ani_zone))
        n_lbl, lbl, st, _ = cv2.connectedComponentsWithStats(fused.astype(np.uint8), connectivity=8)
        if n_lbl > 1:
            small_ids = np.where(st[1:, cv2.CC_STAT_AREA] < 14)[0] + 1
            if len(small_ids):
                fused = fused & (~np.isin(lbl, small_ids))
        ink_bool = fused
        M_src_to_mm = compose_aspect_fill_to_mm(aw2, ah2, board.width_mm, board.height_mm)[:2, :]
    else:
        threshold = _line_cutoff(threshold, line_threshold)
        ink_bool = (g4 > (255 - threshold)) if is_light_on_dark else (g4 < threshold)
        M3_m2r = np.vstack([M_mask_to_raw, [0.0, 0.0, 1.0]])
        M3_r2mm = compose_aspect_fill_to_mm(aw, ah, board.width_mm, board.height_mm)
        M_src_to_mm = (M3_r2mm @ M3_m2r)[:2, :]
    return ink_bool, M_src_to_mm, "light_on_dark" if is_light_on_dark else "dark_on_light"


def _prediction_subject(art: np.ndarray, prediction: np.ndarray) -> Optional[np.ndarray]:
    """Estimate the figure once in source space, before any artwork is cropped."""
    from .semantic_select import subject_mask

    height, width = art.shape[:2]
    scale = min(1., 1024 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    original = cv2.resize(art, size, interpolation=cv2.INTER_AREA) if scale < 1 else art
    gray = prediction if prediction.ndim == 2 else cv2.cvtColor(prediction, cv2.COLOR_RGB2GRAY)
    return subject_mask(original, cv2.resize(gray, size, interpolation=cv2.INTER_AREA) < 175)


def _rounded_image_keepout(
    ink: np.ndarray, matrix: np.ndarray, board: BoardGeometry, margin: float, warp: InkWarp | None,
) -> None:
    """Keep traced/warped ink strictly inside the true rounded board contour (never clip straight edges)."""
    radius = board.corner_radius_mm
    if board.outline_mm is not None or radius <= 0 or not ink.any():
        return
    dims = np.array((board.width_mm, board.height_mm), dtype=np.float64)
    step = float(np.max(np.sum(np.abs(matrix[:, :2]), axis=1)))
    safety = margin + max(0.02, 0.5 * step)
    if radius <= safety:
        return
    inner_r = radius - safety
    y, x = np.nonzero(ink)
    points = np.column_stack((x + 0.5, y + 0.5)) @ matrix[:, :2].T + matrix[:, 2]
    if warp is not None:
        points = warp.adjust(points)
    # Distance inside straight edges and true quarter-circle corner arcs only.
    closest = np.minimum(points, dims - points)
    dx_c = np.maximum(0.0, radius - closest[:, 0])
    dy_c = np.maximum(0.0, radius - closest[:, 1])
    corner_dist = np.hypot(dx_c, dy_c)
    outside = (closest[:, 0] < safety) | (closest[:, 1] < safety) | (corner_dist > inner_r)
    if np.any(outside):
        ink[y[outside], x[outside]] = False


def build_ultrafine_lineart_native_image(
    lineart_rgb: Optional[np.ndarray],
    raw_art_rgb: np.ndarray,
    board: BoardGeometry,
    mirror_x: bool = False,
    threshold: int = 218,
    margin_mm: float = 0.45,
    use_esrgan: bool = True,
    polarity: str = "auto",
    use_hybrid_anilines: bool = False,
    *,
    local_lineart: bool = False,
    line_threshold: float = 0.5,
    declutter: float = 0.0,
    edit_mask: Optional[np.ndarray] = None,
    registration: Registration | None = None,
    plan: InkPlan | None = None,
) -> tuple[Optional[EasyEDAImageSpec], np.ndarray, np.ndarray, str]:
    """Trace local full-frame contours directly, registering only externally supplied masks."""
    key = None
    if lineart_rgb is not None and max(lineart_rgb.shape[:2]) >= 768:
        options = (mirror_x, threshold, margin_mm, use_esrgan, polarity, use_hybrid_anilines,
                   local_lineart, line_threshold, declutter, registration, plan)
        key = _master_key(board, lineart_rgb, raw_art_rgb, edit_mask, options)
        with _MASTER_LOCK:
            cached = _LINE_MASTERS.get(key)
            if cached:
                _LINE_MASTERS.move_to_end(key)
        if cached:
            master, polarity_name = cached
            raster, aa = rasterize_easyeda_image_aa(master, board, is_bottom=mirror_x, ssaa=3)
            return master, raster, aa, polarity_name
    if lineart_rgb is None:
        if edit_mask is None or edit_mask.ndim != 2 or not edit_mask.size:
            raise ValueError("请先导入线稿或绘制线条。")
        height, width = edit_mask.shape
        M_src_to_mm = np.diag([board.width_mm / width, board.height_mm / height, 1.0])[:2, :]
        ink_bool = np.zeros((height, width), dtype=bool)
        det_pol = "dark_on_light"
    elif local_lineart:
        gray = lineart_rgb if lineart_rgb.ndim == 2 else cv2.cvtColor(lineart_rgb, cv2.COLOR_RGB2GRAY)
        height, width = gray.shape
        raw_h, raw_w = raw_art_rgb.shape[:2]
        # Undo integer rounding from inference resizing before applying the artwork crop.
        source_to_raw = np.diag([raw_w / width, raw_h / height, 1.0])
        raw_to_mm = compose_aspect_fill_to_mm(raw_w, raw_h, board.width_mm, board.height_mm)
        M_src_to_mm = (raw_to_mm @ source_to_raw)[:2, :]
        det_pol = "dark_on_light"
    else:
        ink_bool, M_src_to_mm, det_pol = _prepare_imported_lineart(
            lineart_rgb, raw_art_rgb, board, threshold, use_esrgan, polarity,
            use_hybrid_anilines, line_threshold,
        )
        height, width = ink_bool.shape

    eff_board = _mirror_board_mm_for_upright_bottom(board) if mirror_x else board
    safe_mask = build_board_safe_mask_in_src_px(height, width, M_src_to_mm, eff_board, margin_mm=margin_mm)
    if lineart_rgb is not None and local_lineart:
        pitch = math.sqrt(M_src_to_mm[0, 0] * M_src_to_mm[1, 1])
        subject = _prediction_subject(raw_art_rgb, gray) if declutter > 0 else None
        ink_bool = clean_local_lineart(
            gray, safe_mask, _line_cutoff(145, line_threshold), pitch, subject=subject, declutter=declutter,
        )
    elif declutter > 0 and lineart_rgb is not None:
        pitch = math.sqrt(abs(np.linalg.det(M_src_to_mm[:, :2])))
        ink_bool = simplify_ink(ink_bool & (safe_mask > 0), pitch, declutter)
    warp = None
    if registration is not None and lineart_rgb is not None and ink_bool.any():
        raw_h, raw_w = raw_art_rgb.shape[:2]
        art_to_mm = compose_aspect_fill_to_mm(raw_w, raw_h, board.width_mm, board.height_mm)
        warp = make_warp(ink_bool, _ensure_rgb_u8(raw_art_rgb), M_src_to_mm, art_to_mm, safe_mask,
                         board, registration, edit_mask)
    if edit_mask is not None:
        if warp is None:
            apply_board_edits(ink_bool, edit_mask, M_src_to_mm, board.width_mm, board.height_mm)
        else:
            warp.apply_edits(ink_bool, edit_mask, M_src_to_mm, board)
    ink_bool &= safe_mask > 0
    _rounded_image_keepout(ink_bool, M_src_to_mm, board, margin_mm, warp)

    edge_gray = None
    if (plan and not local_lineart and lineart_rgb is not None and lineart_rgb.shape == ink_bool.shape
            and det_pol == "dark_on_light" and max(ink_bool.shape) >= 768):
        edge_gray = lineart_rgb
    spec = vectorize_binary_mask_to_easyeda_image(
        ink_bool, M_src_to_mm, board, mirror_x=mirror_x, filter_speckle=2,
        # Model predictions start at 2 × 384. Keep low-resolution direct
        # masks on the precise master path, including rectangular openings.
        refine_grid=local_lineart and lineart_rgb is not None and max(height, width) >= 768,
        ink_warp=warp, edge_gray=edge_gray, plan=plan,
    )
    if local_lineart and spec is None and edit_mask is None:
        raise ValueError("当前阈值与板框范围内没有可用线条，请提高提线阈值或检查原图裁切。")
    if key is not None and spec is not None:
        with _MASTER_LOCK:
            _LINE_MASTERS[key] = spec, det_pol
            if len(_LINE_MASTERS) > 4:
                _LINE_MASTERS.popitem(last=False)
    raster, aa_alpha = rasterize_easyeda_image_aa(spec, board, is_bottom=mirror_x, ssaa=3)
    return spec, raster, aa_alpha, det_pol


def _classify_4tone_lab(rgb_4x: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb_4x, (min(256, rgb_4x.shape[1]), min(340, rgb_4x.shape[0])), interpolation=cv2.INTER_AREA)
    lab_s = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    _, _, centers = cv2.kmeans(lab_s, 4, None, crit, 8, cv2.KMEANS_PP_CENTERS)

    rem = [0, 1, 2, 3]
    idx_dark = min(rem, key=lambda i: centers[i, 0])
    rem.remove(idx_dark)
    idx_gold = max(rem, key=lambda i: centers[i, 2] - 0.3 * max(0.0, 128.0 - centers[i, 1]))
    rem.remove(idx_gold)
    idx_white = max(rem, key=lambda i: centers[i, 0] - abs(centers[i, 2] - 128.0) - abs(centers[i, 1] - 128.0))
    rem.remove(idx_white)
    idx_blue = rem[0]

    reordered = np.stack([centers[idx_dark], centers[idx_blue], centers[idx_gold], centers[idx_white]], axis=0)
    h, w = rgb_4x.shape[:2]
    cls_map = np.empty((h, w), dtype=np.uint8)
    c0 = reordered[None, :, :]
    for y0 in range(0, h, 256):
        y1 = min(h, y0 + 256)
        lab_row = cv2.cvtColor(rgb_4x[y0:y1], cv2.COLOR_RGB2LAB).reshape(-1, 1, 3).astype(np.float32)
        cls_map[y0:y1] = np.argmin(np.sum((lab_row - c0) ** 2, axis=2), axis=1).astype(np.uint8).reshape(y1 - y0, w)
    return cls_map


def _clean_micro_speckles(cls_map: np.ndarray, min_area_px: int = 16) -> np.ndarray:
    out = cls_map.copy()
    k = np.ones((5, 5), dtype=np.float32)
    for cls_id, thr in ((0, max(4, min_area_px * 3 // 4)), (1, min_area_px), (2, min_area_px), (3, min_area_px)):
        bw = (out == cls_id).astype(np.uint8)
        _, lbls, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        small_ids = np.where(stats[:, cv2.CC_STAT_AREA] < thr)[0]
        small_ids = small_ids[small_ids != 0]
        if len(small_ids) == 0:
            continue
        tiny = np.isin(lbls, small_ids)
        best_c = np.zeros_like(out)
        best_sc = np.full(out.shape, -1.0, dtype=np.float32)
        for cand in (0, 1, 2, 3):
            if cand == cls_id:
                continue
            sc = cv2.filter2D(((out == cand) & (~tiny)).astype(np.float32), -1, k)
            better = sc > best_sc
            best_sc[better] = sc[better]
            best_c[better] = cand
        out[tiny] = best_c[tiny]
    return out


def decompose_4tone_native_images(
    four_tone_rgb: np.ndarray,
    board: BoardGeometry,
    mirror_x: bool = False,
    margin_mm: float = 0.45,
    use_esrgan: bool = True,
) -> tuple[dict[int, EasyEDAImageSpec], dict[str, np.ndarray]]:
    """Decompose 4-tone cel art -> native cubic-Bezier IMAGE specs for Copper, SolderMask, Silk."""
    rgb_4x = sharpen_4x_anime(four_tone_rgb) if use_esrgan else _ensure_rgb_u8(four_tone_rgb)
    mh, mw = rgb_4x.shape[:2]

    # Isotropic centered placement inside board (zero aspect distortion!)
    scale_mm = min(board.width_mm / float(mw), board.height_mm / float(mh))
    x_off_mm = (board.width_mm - mw * scale_mm) / 2.0
    y_off_mm = (board.height_mm - mh * scale_mm) / 2.0
    M_src_to_mm = np.array([
        [scale_mm, 0.0, x_off_mm],
        [0.0, scale_mm, y_off_mm],
    ], dtype=np.float64)

    cls_map = _classify_4tone_lab(rgb_4x)
    min_px = 16 if max(mh, mw) >= 1000 else 4
    cls_map = _clean_micro_speckles(cls_map, min_area_px=min_px)

    eff_board = _mirror_board_mm_for_upright_bottom(board) if mirror_x else board
    safe_mask = build_board_safe_mask_in_src_px(mh, mw, M_src_to_mm, eff_board, margin_mm=margin_mm)
    cls_map[safe_mask == 0] = 0

    mask_metal = cls_map == 2
    mask_copper = (cls_map == 1) | mask_metal
    guard_r = max(1, int(round(0.08 / scale_mm)))
    metal_guard = cv2.dilate(mask_metal.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * guard_r + 1, 2 * guard_r + 1))) > 0
    mask_silk = (cls_map == 3) & (~metal_guard)

    layer_ids = (2, 6, 4) if mirror_x else (1, 5, 3)
    specs: dict[int, EasyEDAImageSpec] = {}
    rasters: dict[str, np.ndarray] = {}
    aa_map: dict[str, np.ndarray] = {}
    for key, lid, bmask in zip(("copper", "mask_open", "silk"), layer_ids, (mask_copper, mask_metal, mask_silk)):
        spec = vectorize_binary_mask_to_easyeda_image(bmask, M_src_to_mm, board, mirror_x=mirror_x, filter_speckle=3 if max(mh, mw) >= 1000 else 1)
        if spec is not None:
            specs[lid] = spec
        rasters[key], aa_map[key] = rasterize_easyeda_image_aa(spec, board, is_bottom=mirror_x, ssaa=3)
    rasters["gold"] = rasters["copper"] & rasters["mask_open"]
    rasters["gold_aa"] = np.minimum(aa_map["copper"], aa_map["mask_open"]).astype(np.float32)
    return specs, rasters


def _drop_small_islands_and_fill_holes(
    mask_u8: np.ndarray,
    min_island_px: int,
    max_hole_px: int,
) -> np.ndarray:
    """Remove isolated noise specks < min_island_px and fill pinholes < max_hole_px."""
    out = (mask_u8 > 0).astype(np.uint8)
    if min_island_px > 1 and np.any(out):
        _, lbl, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_island_px
        keep[0] = False
        out = keep[lbl].astype(np.uint8)
    if max_hole_px > 1 and np.any(out):
        inv = (out == 0).astype(np.uint8)
        _, h_lbl, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        border = set(np.unique(np.concatenate([h_lbl[0, :], h_lbl[-1, :], h_lbl[:, 0], h_lbl[:, -1]])))
        fill = h_stats[:, cv2.CC_STAT_AREA] < max_hole_px
        for bid in border:
            if bid < len(fill):
                fill[bid] = False
        fill[0] = False
        out[fill[h_lbl]] = 1
    return out


def _morph_ellipse(mask_bool: np.ndarray, radius_px: int, op: int) -> np.ndarray:
    if radius_px <= 0 or not np.any(mask_bool):
        return mask_bool
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))
    return cv2.morphologyEx(mask_bool.astype(np.uint8) * 255, op, k) > 0


def _edge_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Safe Pearson correlation between two float32 edge maps."""
    af = a.ravel().astype(np.float64) - float(np.mean(a))
    bf = b.ravel().astype(np.float64) - float(np.mean(b))
    denom = float(np.sqrt(np.sum(af * af) * np.sum(bf * bf)))
    return float(np.sum(af * bf) / denom) if denom > 1e-9 else 0.0


def _align_binary_region_to_canvas(
    mask_rgb: np.ndarray,
    ref_edge_bool: np.ndarray,
    w_m: int,
    h_m: int,
) -> np.ndarray:
    """Aspect-fill resize a semantic B&W mask and lock alignment to lineart edges via bounded ECC."""
    mh, mw = mask_rgb.shape[:2]
    g_raw = cv2.cvtColor(_ensure_rgb_u8(mask_rgb), cv2.COLOR_RGB2GRAY)
    s_fit = max(float(w_m) / float(max(1, mw)), float(h_m) / float(max(1, mh)))
    nw, nh = max(w_m, int(round(mw * s_fit))), max(h_m, int(round(mh * s_fit)))
    g_fit = cv2.resize(g_raw, (nw, nh), interpolation=cv2.INTER_AREA if s_fit < 1.0 else cv2.INTER_LINEAR)
    ox, oy = (nw - w_m) // 2, (nh - h_m) // 2
    g_canvas = np.ascontiguousarray(g_fit[oy:oy + h_m, ox:ox + w_m])

    if not np.any(ref_edge_bool):
        return g_canvas > 128

    scale = min(1.0, 512.0 / float(max(w_m, h_m)))
    sw, sh = max(32, int(round(w_m * scale))), max(32, int(round(h_m * scale)))
    g_s = cv2.resize(g_canvas, (sw, sh), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)
    e_msk = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.4)
    e_msk = np.clip(e_msk / max(float(np.percentile(e_msk, 99.0)), 1e-3), 0.0, 1.0).astype(np.float32)

    ref_s = cv2.resize(ref_edge_bool.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    e_ref = cv2.GaussianBlur(ref_s, (0, 0), 2.4).astype(np.float32)
    e_ref = np.clip(e_ref / max(float(np.percentile(e_ref, 99.0)), 1e-3), 0.0, 1.0).astype(np.float32)

    corr_id = _edge_corr(e_ref, e_msk)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        _, warp = cv2.findTransformECC(e_ref, e_msk, warp, cv2.MOTION_AFFINE, crit)
    except cv2.error:
        return g_canvas > 128

    a00, a01, dx_a = float(warp[0, 0]), float(warp[0, 1]), float(warp[0, 2])
    a10, a11, dy_a = float(warp[1, 0]), float(warp[1, 1]), float(warp[1, 2])
    det = a00 * a11 - a01 * a10
    if (not (0.94 <= a00 <= 1.06 and 0.94 <= a11 <= 1.06)
            or abs(a01) > 0.015 or abs(a10) > 0.015
            or not (0.88 <= det <= 1.14)
            or abs(dx_a) > 0.08 * sw or abs(dy_a) > 0.08 * sh):
        return g_canvas > 128

    w_msk = cv2.warpAffine(e_msk, warp, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if _edge_corr(e_ref, w_msk) <= corr_id + 0.010:
        return g_canvas > 128

    s_to_full = np.array([[w_m / float(sw), 0.0, 0.0], [0.0, h_m / float(sh), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    full_to_s = np.array([[float(sw) / w_m, 0.0, 0.0], [0.0, float(sh) / h_m, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w3 = np.vstack([warp.astype(np.float64), [0.0, 0.0, 1.0]])
    w_full = (s_to_full @ w3 @ full_to_s)[:2, :]
    aligned = cv2.warpAffine(
        g_canvas,
        w_full,
        (w_m, h_m),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return aligned > 128


def build_subtractive_noncolor_layers(
    raw_art_rgb: np.ndarray,
    board: BoardGeometry,
    lineart_rgb: Optional[np.ndarray] = None,
    *,
    with_enig: bool = True,
    unified: bool = False,
    regions: bool = False,
    white_mask: bool = False,
    lineart_specs: Optional[dict[str, Optional[EasyEDAImageSpec]]] = None,
    fill_level: float = 0.34,
    enable_copper_silhouette: bool = True,
    mirror_x: bool = False,
    polarity: str = "auto",
    margin_mm: float = 0.45,
    invert_silk_tone: bool = False,
    silk_fill_mask: Optional[np.ndarray] = None,
    local_lineart: bool = False,
    line_threshold: float = 0.5,
    declutter: float = 0.0,
    edit_mask: Optional[np.ndarray] = None,
    material_edits: Optional[np.ndarray] = None,
    plan: InkPlan | None = None,
    preview_fast: bool = False,
) -> tuple[dict[int, list[EasyEDAImageSpec]], dict[str, np.ndarray], Optional[str]]:
    """Map tonal shapes to covered copper, one screen ink and optional exposed metal.

    Board edits use 0 for untouched, 10 for plain mask, 20 for covered copper,
    30 for screen ink and 40 for exposed metal (screen ink in OSP mode).
    Codes 11, 21 and 31 retain the underlying vector drawing.
    """
    raw_u8 = _ensure_rgb_u8(raw_art_rgb)
    ah, aw = raw_u8.shape[:2]

    # Keep the tone analysis independent of preview/export DPI. Material edits
    # are applied later at the original edit resolution, in upright board space.
    white_drawing = regions and white_mask
    metal_lines = with_enig and not white_drawing
    cuts = line_cutouts(edit_mask, material_edits, with_enig, board.width_mm, white_drawing=white_drawing)
    if material_edits is not None and not material_edits.any():
        material_edits = None
    w_m = min(640 if preview_fast else 1000, max(1, round((960 if preview_fast else 1500) * board.width_mm / board.height_mm)))
    h_m = max(1, round(w_m * board.height_mm / board.width_mm))
    px_per_mm_m = float(w_m) / board.width_mm
    m_board = BoardGeometry(
        width_mm=board.width_mm,
        height_mm=board.height_mm,
        corner_radius_mm=board.corner_radius_mm,
        px_per_mm=px_per_mm_m,
        width_px=w_m,
        height_px=h_m,
        holes=board.holes,
        outline_mm=board.outline_mm,
        cutouts_mm=board.cutouts_mm,
        shape_mode=board.shape_mode,
    )
    M_m_to_mm = np.array([
        [1.0 / px_per_mm_m, 0.0, 0.0],
        [0.0, board.height_mm / h_m, 0.0],
    ], dtype=np.float64)

    s_crop = max(float(w_m) / float(aw), float(h_m) / float(ah))
    nw, nh = max(w_m, int(round(aw * s_crop))), max(h_m, int(round(ah * s_crop)))
    art_fit = cv2.resize(raw_u8, (nw, nh), interpolation=cv2.INTER_AREA if s_crop < 1.0 else cv2.INTER_LANCZOS4)
    ox, oy = (nw - w_m) // 2, (nh - h_m) // 2
    art_m = np.ascontiguousarray(art_fit[oy:oy + h_m, ox:ox + w_m])

    det_pol: Optional[str] = None
    line_spec: Optional[EasyEDAImageSpec] = None
    if lineart_rgb is not None or edit_mask is not None:
        line_spec, line_bin, line_aa, det_pol = build_ultrafine_lineart_native_image(
            lineart_rgb, raw_u8, board, mirror_x=mirror_x, polarity=polarity, margin_mm=margin_mm,
            use_esrgan=True,
            local_lineart=local_lineart, line_threshold=line_threshold, edit_mask=cuts, declutter=declutter,
            plan=plan,
        )

    eff_board = _mirror_board_mm_for_upright_bottom(board) if mirror_x else board
    safe_m = build_board_safe_mask_in_src_px(h_m, w_m, M_m_to_mm, eff_board, margin_mm=margin_mm) > 0

    sm = cv2.bilateralFilter(art_m, 9, 55, 55)
    sm = cv2.bilateralFilter(sm, 9, 55, 55)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    l_star = lab[:, :, 0].astype(np.float32)

    line_contours = np.zeros_like(safe_m, dtype=np.uint8)
    if lineart_rgb is not None or edit_mask is not None:
        line_m_bin, _ = rasterize_easyeda_image_aa(
            line_spec, m_board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 2), contour_mask=line_contours,
        )
        line_m = line_m_bin > 0
        dil = _morph_ellipse(line_m, max(2, round(.85 * px_per_mm_m)), cv2.MORPH_DILATE)
        closed = _morph_ellipse(dil, max(3, round(1.65 * px_per_mm_m)), cv2.MORPH_CLOSE)
        ext_mask = np.zeros((h_m, w_m), dtype=np.uint8)
        cnts, _ = cv2.findContours(closed.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_comp_area = 0.025 * (h_m * w_m)
        kept = [c for c in cnts if cv2.contourArea(c) >= min_comp_area]
        if not kept and cnts:
            kept = [max(cnts, key=cv2.contourArea)]
        if kept:
            cv2.drawContours(ext_mask, kept, -1, 1, thickness=-1)
        subject_env = _morph_ellipse(ext_mask > 0, max(1, round(.8 * px_per_mm_m)), cv2.MORPH_ERODE)
        subject_env = (subject_env | line_m) & safe_m
    else:
        gx = cv2.Sobel(l_star, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(l_star, cv2.CV_32F, 0, 1, ksize=3)
        edge = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), max(1.0, 1.8 * px_per_mm_m))
        thr_e = float(np.percentile(edge[safe_m], 55.0)) if np.any(safe_m) else 0.0
        sal = (edge >= max(thr_e, 1.0)) & safe_m
        closed = _morph_ellipse(sal, max(3, int(round(3.2 * px_per_mm_m))), cv2.MORPH_CLOSE)
        subject_env = _drop_small_islands_and_fill_holes(closed.astype(np.uint8), int(0.03 * h_m * w_m), int(0.02 * h_m * w_m)) > 0
        can = cv2.Canny(cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY), 55, 135)
        edge_bool = (cv2.dilate(can, np.ones((2, 2), np.uint8)) > 0) & subject_env & safe_m
        if cuts is not None:
            apply_board_edits(edge_bool, cuts, M_m_to_mm, board.width_mm, board.height_mm)
            edge_bool &= safe_m
        line_spec = vectorize_binary_mask_to_easyeda_image(edge_bool, M_m_to_mm, board, mirror_x=mirror_x, filter_speckle=2)
        line_bin, line_aa = rasterize_easyeda_image_aa(line_spec, board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 3))
        line_m_bin, _ = rasterize_easyeda_image_aa(line_spec, m_board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 2))
        line_m = line_m_bin > 0
        det_pol = "auto_edges"

    eff_fill = float(np.clip(fill_level, 0.0, 1.0))
    accent = None
    walls = line_m | (line_contours > 0)
    if regions or unified:
        if not regions:
            # Uniform fill reserves ink for OSP strokes and manual artwork.
            eff_fill = 0.0
        if enable_copper_silhouette or eff_fill > 0:
            source_hint = None
            if local_lineart and lineart_rgb is not None:
                estimate = _prediction_subject(raw_u8, lineart_rgb)
                if estimate is not None:
                    full = cv2.resize(estimate.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST_EXACT)
                    source_hint = full[oy:oy + h_m, ox:ox + w_m] > 0
            # A local prediction has already tried the unscaled source.
            # Interpolation can introduce false colors into a flat logo.
            cu_region = unified_subject(
                art_m, walls, safe_m, px_per_mm_m, source_hint,
                infer_subject=not (regions and local_lineart and lineart_rgb is not None),
            )
            if regions:
                cu_region, hi_region, accent = color_regions(
                    art_m, l_star, cu_region, walls, px_per_mm_m,
                    eff_fill if silk_fill_mask is None else 0., invert_silk_tone, with_enig,
                    white_mask=white_drawing,
                )
                if edit_mask is not None:
                    erased = cv2.resize(edit_mask, (w_m, h_m), interpolation=cv2.INTER_NEAREST_EXACT)
                    accent[erased == 255] = False
                if not accent.any():
                    accent = None
    else:
        cu_region, hi_region = tonal_regions(
            l_star, subject_env, line_m, px_per_mm_m, eff_fill, invert_silk_tone,
        )
        if eff_fill == 0 or silk_fill_mask is not None:
            cu_region = subject_env
    cu_clean = np.zeros_like(safe_m)
    hi_clean = np.zeros_like(safe_m)
    if enable_copper_silhouette and (regions or unified):
        cu_clean = _morph_ellipse(cu_region, max(1, round(.36 * px_per_mm_m)), cv2.MORPH_CLOSE)
        cu_clean = _morph_ellipse(cu_clean, max(1, round(.22 * px_per_mm_m)), cv2.MORPH_OPEN)
        min_area = max(10, round(2.0 * px_per_mm_m ** 2))
        if source_hint is not None and not regions:
            # Do not give stray highlights their own piece of blue substrate.
            # Only automatic underpainting is filtered. Strokes and any edits
            # applied below keep their original sizes.
            min_area = max(min_area, round(.003 * np.count_nonzero(cu_clean)))
        cu_clean = _drop_small_islands_and_fill_holes(
            cu_clean, min_area, max(10, round(1.5 * px_per_mm_m ** 2)),
        ) > 0
        cu_clean &= safe_m
    elif enable_copper_silhouette and np.any(subject_env):
        cu_clean = _morph_ellipse(cu_region, max(1, round(.45 * px_per_mm_m)), cv2.MORPH_CLOSE)
        cu_clean = _morph_ellipse(cu_clean, max(1, round(.31 * px_per_mm_m)), cv2.MORPH_OPEN)
        min_cu_px = max(24, int(round(10.0 * (px_per_mm_m ** 2))))
        max_hole_px = max(20, int(round(8.0 * (px_per_mm_m ** 2))))
        cu_clean = (_drop_small_islands_and_fill_holes(cu_clean.astype(np.uint8), min_cu_px, max_hole_px) > 0) & safe_m
        if with_enig and np.any(line_m):
            moat = _morph_ellipse(line_m, max(1, int(round(0.24 * px_per_mm_m))), cv2.MORPH_DILATE)
            cu_clean = cu_clean & (~moat)

    # Explicit semantic highlights take precedence over tonal selection.
    if silk_fill_mask is not None:
        aligned_sem = _align_binary_region_to_canvas(silk_fill_mask, line_m, w_m, h_m) & safe_m
        hi_raw = aligned_sem.copy()
        if np.any(line_m):
            barrier = _morph_ellipse(line_m, max(1, int(round(0.16 * px_per_mm_m))), cv2.MORPH_DILATE)
            cel_canvas = (~barrier) & safe_m
            outer_rim = safe_m & (~_morph_ellipse(safe_m, max(2, int(round(1.0 * px_per_mm_m))), cv2.MORPH_ERODE))
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cel_canvas.astype(np.uint8), connectivity=8)
            min_cell_px = max(14, int(round(2.0 * (px_per_mm_m ** 2))))
            max_cell_px = int(round(0.28 * (h_m * w_m)))
            for cid in range(1, num_labels):
                c_area = int(stats[cid, cv2.CC_STAT_AREA])
                if c_area < min_cell_px or c_area > max_cell_px:
                    continue
                x0, y0 = int(stats[cid, cv2.CC_STAT_LEFT]), int(stats[cid, cv2.CC_STAT_TOP])
                bw_c, bh_c = int(stats[cid, cv2.CC_STAT_WIDTH]), int(stats[cid, cv2.CC_STAT_HEIGHT])
                sub_lbl = labels[y0:y0 + bh_c, x0:x0 + bw_c] == cid
                if np.any(sub_lbl & outer_rim[y0:y0 + bh_c, x0:x0 + bw_c]):
                    continue
                cov = float(np.mean(aligned_sem[y0:y0 + bh_c, x0:x0 + bw_c][sub_lbl]))
                if cov >= 0.48:
                    hi_raw[y0:y0 + bh_c, x0:x0 + bw_c][sub_lbl] = True
                elif cov < 0.20:
                    hi_raw[y0:y0 + bh_c, x0:x0 + bw_c][sub_lbl] = False
        if np.any(hi_raw):
            hi_clean = _morph_ellipse(hi_raw, max(1, int(round(0.30 * px_per_mm_m))), cv2.MORPH_CLOSE)
            hi_clean = _morph_ellipse(hi_clean, max(1, int(round(0.28 * px_per_mm_m))), cv2.MORPH_OPEN)
            min_silk_px = max(12, int(round(1.8 * (px_per_mm_m ** 2))))
            max_silk_hole = max(10, int(round(1.2 * (px_per_mm_m ** 2))))
            hi_clean = (_drop_small_islands_and_fill_holes(hi_clean.astype(np.uint8), min_silk_px, max_silk_hole) > 0) & safe_m
    elif regions and eff_fill > 0:
        hi_clean = hi_region
    elif eff_fill > 0:
        hi_clean = _morph_ellipse(hi_region, max(1, round(.16 * px_per_mm_m)), cv2.MORPH_CLOSE)
        hi_clean = _morph_ellipse(hi_clean, max(1, round(.12 * px_per_mm_m)), cv2.MORPH_OPEN)
    if hi_clean.any():
        clear_mm = .26 if with_enig else .25
        if regions and silk_fill_mask is None:
            clear_mm = .13 if metal_lines else .24
        guard = _morph_ellipse(walls, max(1, round(clear_mm * px_per_mm_m)), cv2.MORPH_DILATE)
        hi_clean &= ~guard & safe_m
        if silk_fill_mask is None:
            # A thin gap keeps OSP linework legible even though the line and
            # the bright plane use exactly the same physical screen ink.
            hi_clean = _morph_ellipse(hi_clean, max(1, round(.10 * px_per_mm_m)), cv2.MORPH_OPEN)
            hi_clean = _drop_small_islands_and_fill_holes(
                hi_clean, max(8, round(.45 * px_per_mm_m**2)), 0,
            ) > 0
            hi_clean &= ~guard & safe_m
            if regions:
                # Fair only the automatic print boundaries. Keep tiny spikes
                # from broken prediction contours out of the fitted curves.
                smooth = cv2.GaussianBlur(hi_clean.astype(np.float32), (0, 0), max(.8, .12 * px_per_mm_m))
                hi_clean = (smooth > .5) & ~guard & safe_m

    trace_map = M_m_to_mm
    extra_line = None
    if material_edits is not None:
        # Do not change the unaffected original line geometry just to draw text.
        # Masks in this branch are already in outside view on *both* faces.
        eh, ew = material_edits.shape
        if max(eh, ew) < max(h_m, w_m):
            material_edits = cv2.resize(material_edits, (w_m, h_m), interpolation=cv2.INTER_NEAREST_EXACT)
            eh, ew = material_edits.shape
            safe_edit = safe_m
        else:
            trace_map = np.diag([board.width_mm / ew, board.height_mm / eh, 1.0])[:2]
            safe_edit = build_board_safe_mask_in_src_px(eh, ew, trace_map, eff_board, margin_mm=margin_mm) > 0
            cu_clean = cv2.resize(cu_clean.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            hi_clean = cv2.resize(hi_clean.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        cu_clean[material_edits != 0] = False
        hi_clean[material_edits != 0] = False
        cu_clean |= (material_edits == 20) | (material_edits == 21)
        hi_clean |= material_edits == 30
        if np.any(material_edits == 31):
            guard = _morph_ellipse(
                walls, max(1, round(.25 * px_per_mm_m)), cv2.MORPH_DILATE,
            )
            guard = cv2.resize(guard.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST_EXACT)
            hi_clean |= (material_edits == 31) & (guard == 0)
        special = (material_edits == 40) & safe_edit
        if not with_enig:
            hi_clean |= special
        elif accent is not None:
            existing = cv2.resize(accent.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST_EXACT)
            accent = special | ((existing > 0) & (material_edits == 0) & safe_edit)
        else:
            accent = special
        hi_clean &= safe_edit
        cu_clean &= safe_edit

    if accent is not None and accent.any():
        if white_drawing:
            # White boards keep the original curves on the character layer,
            # including the fine lines inside larger metallic regions.
            guard = _morph_ellipse(walls, max(2, round(.23 * px_per_mm_m)), cv2.MORPH_DILATE)
            guard = cv2.resize(guard.astype(np.uint8), accent.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
            accent &= guard == 0
        keepout = _morph_ellipse(accent, max(1, round(.18 * accent.shape[1] / board.width_mm)), cv2.MORPH_DILATE)
        hi_clean &= ~keepout
        extra_line = vectorize_binary_mask_to_easyeda_image(
            accent, trace_map, board, mirror_x=mirror_x, filter_speckle=1,
        )
        if white_drawing and extra_line is not None:
            traced, _ = rasterize_easyeda_image_aa(extra_line, m_board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 2))
            conflicts = (traced != 0) & cv2.dilate(walls.astype(np.uint8), None).astype(bool)
            if conflicts.any():
                correction = _morph_ellipse(conflicts, max(2, round(.32 * px_per_mm_m)), cv2.MORPH_DILATE)
                accent &= cv2.resize(
                    correction.astype(np.uint8), accent.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT,
                ) == 0
                extra_line = vectorize_binary_mask_to_easyeda_image(
                    accent, trace_map, board, mirror_x=mirror_x, filter_speckle=1,
                )

    speckle = 1 if material_edits is not None else 6
    cu_spec = vectorize_binary_mask_to_easyeda_image(
        cu_clean, trace_map, board, mirror_x=mirror_x, filter_speckle=speckle,
    )
    silk_hi_spec = vectorize_binary_mask_to_easyeda_image(
        hi_clean, trace_map, board, mirror_x=mirror_x, filter_speckle=speckle,
    )
    # Cubic fitting can overshoot a sharp corner. Repair collisions on the
    # fixed working grid, before export, not only in the preview's bitmap.
    if (metal_lines or extra_line is not None) and silk_hi_spec is not None:
        opened = line_m_bin | line_contours if metal_lines else np.zeros_like(line_m_bin)
        if extra_line is not None:
            added, _ = rasterize_easyeda_image_aa(extra_line, m_board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 2))
            opened = opened | added
        traced, _ = rasterize_easyeda_image_aa(silk_hi_spec, m_board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 2))
        conflicts = traced & cv2.dilate(opened, None)
        if conflicts.any():
            if regions and material_edits is None and silk_fill_mask is None:
                # Widen the guard along the original stroke near a conflict.
                # Punching a circle at each hit scallops long diagonal strands.
                nearby = _morph_ellipse(conflicts > 0, max(4, round(.55 * px_per_mm_m)), cv2.MORPH_DILATE)
                clearance = cv2.dilate(opened, None, iterations=max(3, round(.18 * px_per_mm_m)))
                hi_clean &= ~(nearby & (clearance != 0))
                smooth = cv2.GaussianBlur(hi_clean.astype(np.float32), (0, 0), max(.8, .12 * px_per_mm_m))
                hi_clean = (smooth > .55) & hi_clean
            else:
                correction = _morph_ellipse(conflicts > 0, max(2, round(.32 * px_per_mm_m)), cv2.MORPH_DILATE)
                hi_clean &= cv2.resize(
                    correction.astype(np.uint8), hi_clean.shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT,
                ) == 0
            silk_hi_spec = vectorize_binary_mask_to_easyeda_image(
                hi_clean, trace_map, board, mirror_x=mirror_x, filter_speckle=speckle,
            )

    lid_cu, lid_silk, lid_open = (2, 4, 6) if mirror_x else (1, 3, 5)
    if lineart_specs is not None and (lineart_rgb is not None or edit_mask is not None):
        lineart_specs["bottom" if mirror_x else "top"] = line_spec
    specs_by_layer: dict[int, list[EasyEDAImageSpec]] = {}
    op_list = [s for s in (line_spec if metal_lines else None, extra_line) if s is not None]
    cu_list = op_list + ([cu_spec] if cu_spec is not None else [])
    sk_list = [s for s in (None if metal_lines else line_spec, silk_hi_spec) if s is not None]

    if cu_list:
        specs_by_layer[lid_cu] = cu_list
    if op_list:
        specs_by_layer[lid_open] = op_list
    if sk_list:
        specs_by_layer[lid_silk] = sk_list

    # The same native linework is used by both copper and mask, or by silk alone.
    # Reuse its full-resolution raster instead of re-tracing thousands of curves per layer.
    cu_bin, _ = rasterize_easyeda_image_aa(cu_spec, board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 3))
    sk_bin, sk_aa = rasterize_easyeda_image_aa(silk_hi_spec, board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 3))
    if metal_lines:
        op_bin, op_aa = line_bin, line_aa
    else:
        op_bin, op_aa = np.zeros_like(line_bin), np.zeros_like(line_aa)
        sk_bin |= line_bin
        np.maximum(sk_aa, line_aa, out=sk_aa)
    if extra_line is not None:
        added_bin, added_aa = rasterize_easyeda_image_aa(extra_line, board, is_bottom=mirror_x, ssaa=(1 if preview_fast else 3))
        op_bin |= added_bin
        np.maximum(op_aa, added_aa, out=op_aa)
    if with_enig:
        cu_bin |= op_bin
        sk_bin &= ~op_bin
        sk_aa[op_bin != 0] = 0
    rasters = {
        "copper": cu_bin,
        "mask_open": op_bin,
        "silk": sk_bin,
        "gold": cu_bin & op_bin,
        "gold_aa": op_aa,
        "silk_aa": sk_aa,
    }
    return specs_by_layer, rasters, det_pol
