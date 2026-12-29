"""High-precision offline anime & character foreground matting (ISNet-Anime ONNX).

Uses skytnt/anime-seg's `isnetis.onnx` (auto-downloaded once into the user's GoldTrace
app-data directory). Runs cleanly on CPU with bounded memory and LRU result caching.
Falls back gracefully by returning None whenever onnxruntime or the model is unavailable.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_FILENAME = "isnetis.onnx"
_MODEL_URLS = (
    "https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx",
    "https://hf-mirror.com/skytnt/anime-seg/resolve/main/isnetis.onnx",
)
_MIN_MODEL_BYTES = 50_000_000

_SESSION_LOCK = threading.Lock()
_SESSION: Any = None
_SESSION_PATH: Optional[str] = None
_SESSION_FAILED_FOR: set[str] = set()

_CACHE_LOCK = threading.Lock()
_MATTE_CACHE: OrderedDict[tuple[int, int, bytes], np.ndarray] = OrderedDict()
_MAX_CACHE = 12


def _app_data_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library/Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
    return Path(base) / "GoldTrace"


def model_path() -> Path:
    override = os.environ.get("GOLDTRACE_MATTING_ONNX", "").strip()
    if override:
        return Path(override).expanduser()
    local = _app_data_dir() / "models" / _MODEL_FILENAME
    if local.is_file() and local.stat().st_size > _MIN_MODEL_BYTES:
        return local
    bundled = _REPO_ROOT / "models" / _MODEL_FILENAME
    if bundled.is_file() and bundled.stat().st_size > _MIN_MODEL_BYTES:
        return bundled
    return local


def _ensure_model(allow_download: bool) -> Optional[Path]:
    path = model_path()
    if path.is_file() and path.stat().st_size > _MIN_MODEL_BYTES:
        return path
    if not allow_download:
        return None
    override = os.environ.get("GOLDTRACE_MATTING_ONNX", "").strip()
    if override:
        return None
    dest = _app_data_dir() / "models" / _MODEL_FILENAME
    tmp = dest.with_suffix(".onnx.tmp")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _LOG.warning("无法创建模型目录 (%s)", exc)
        return None
    for url in _MODEL_URLS:
        try:
            _LOG.info("正在下载二次元抠图模型: %s", url)
            req = urllib.request.Request(url, headers={"User-Agent": "GoldTrace/1.0"})
            total = 0
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    total += len(chunk)
            if total > _MIN_MODEL_BYTES:
                os.replace(tmp, dest)
                return dest
            tmp.unlink(missing_ok=True)
        except Exception as exc:
            _LOG.warning("下载抠图模型失败 (%s: %s)", url, type(exc).__name__)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    return None


def _get_session(allow_download: bool = True) -> Any:
    global _SESSION, _SESSION_PATH
    with _SESSION_LOCK:
        path = _ensure_model(allow_download=allow_download)
        if path is None:
            return None
        path_str = str(path.resolve())
        if _SESSION is not None and _SESSION_PATH == path_str:
            return _SESSION
        if path_str in _SESSION_FAILED_FOR:
            return None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
            opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            sess = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
            _SESSION = sess
            _SESSION_PATH = path_str
            return sess
        except Exception as exc:
            _LOG.warning("无法初始化 ONNX 抠图会话 (%s: %s)", type(exc).__name__, exc)
            _SESSION_FAILED_FOR.add(path_str)
            return None


def _ensure_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        return np.ascontiguousarray(arr[:, :, :3])
    return np.ascontiguousarray(arr)


def _infer_isnetis(rgb: np.ndarray, allow_download: bool = True) -> Optional[np.ndarray]:
    sess = _get_session(allow_download=allow_download)
    if sess is None:
        return None
    h0, w0 = rgb.shape[:2]
    s = 1024
    if h0 > w0:
        h, w = s, max(1, int(round(s * w0 / h0)))
    else:
        h, w = max(1, int(round(s * h0 / w0))), s
    ph, pw = s - h, s - w
    interp = cv2.INTER_AREA if max(h0, w0) > s else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (w, h), interpolation=interp).astype(np.float32) * (1.0 / 255.0)
    canvas = np.zeros((s, s, 3), dtype=np.float32)
    y0, x0 = ph // 2, pw // 2
    canvas[y0:y0 + h, x0:x0 + w] = resized
    inp = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])
    input_name = sess.get_inputs()[0].name
    with _SESSION_LOCK:
        outputs = sess.run(None, {input_name: inp})
    raw = np.asarray(outputs[0], dtype=np.float32)
    pred = np.squeeze(raw)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.shape != (s, s):
        pred = cv2.resize(pred, (s, s), interpolation=cv2.INTER_LINEAR)
    cropped = pred[y0:y0 + h, x0:x0 + w]
    full = cv2.resize(cropped, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return np.clip(full, 0.0, 1.0).astype(np.float32)


def extract_character_matte(
    rgb: np.ndarray,
    alpha: Optional[np.ndarray] = None,
    *,
    allow_download: bool = True,
) -> Optional[np.ndarray]:
    """Return soft foreground alpha matte float32 in [0, 1], or None if unavailable/degenerate."""
    if rgb is None or rgb.size == 0:
        return None
    src = _ensure_rgb_u8(rgb)
    h0, w0 = src.shape[:2]
    if min(h0, w0) < 16:
        return None
    if alpha is not None and alpha.size > 0:
        a_u8 = alpha if alpha.ndim == 2 else alpha[..., -1]
        if a_u8.shape[:2] != (h0, w0):
            a_u8 = cv2.resize(a_u8, (w0, h0), interpolation=cv2.INTER_LINEAR)
        if float((a_u8 < 128).mean()) >= 0.04:
            return np.clip(a_u8.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)

    digest = hashlib.sha256(src).digest()
    key = (h0, w0, digest)
    with _CACHE_LOCK:
        cached = _MATTE_CACHE.get(key)
        if cached is not None:
            _MATTE_CACHE.move_to_end(key)
            return cached.copy()

    try:
        matte = _infer_isnetis(src, allow_download=allow_download)
    except Exception as exc:
        _LOG.warning("ISNet-Anime 抠图推理失败 (%s: %s)", type(exc).__name__, exc)
        return None
    if matte is None or float(matte.max()) < 0.60:
        return None
    fg_ratio = float((matte >= 0.45).mean())
    if not (0.02 <= fg_ratio <= 0.965):
        return None

    with _CACHE_LOCK:
        _MATTE_CACHE[key] = matte
        if len(_MATTE_CACHE) > _MAX_CACHE:
            _MATTE_CACHE.popitem(last=False)
    return matte.copy()


def refine_matte_with_lineart(matte: np.ndarray, lineart: Optional[np.ndarray]) -> np.ndarray:
    """Snap soft matte transition bleed cleanly to outer ink strokes without eating bright interiors."""
    if matte is None or matte.size == 0 or lineart is None or lineart.size == 0:
        return matte
    m = np.clip(matte.astype(np.float32, copy=False), 0.0, 1.0)
    h, w = m.shape[:2]
    gray = cv2.cvtColor(lineart, cv2.COLOR_RGB2GRAY) if lineart.ndim == 3 else lineart
    if gray.shape[:2] != (h, w):
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    wall = (gray < 175).astype(np.uint8)
    if not np.any(wall):
        return m
    # Close tiny gaps along the outer ink rim, then label pixels outside the transition band.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    barrier = cv2.morphologyEx(wall, cv2.MORPH_CLOSE, k, iterations=1)
    band = (m > 0.15) & (m < 0.85)
    if not np.any(band):
        return m
    # Inside the narrow edge band, pull soft background haze down across ink barriers
    # while keeping solid cores untouched.
    out = m.copy()
    outer_seed = (m <= 0.12).astype(np.uint8)
    dilated_outer = outer_seed.copy()
    open_band = (band & (barrier == 0)).astype(np.uint8)
    if np.any(open_band):
        num, labels = cv2.connectedComponents(open_band, connectivity=4)
        if num > 1:
            touch_outer = np.unique(labels[cv2.dilate(dilated_outer, k) > 0])
            touch_outer = touch_outer[touch_outer != 0]
            if touch_outer.size:
                bleed = np.isin(labels, touch_outer) & (m < 0.58)
                out[bleed] = np.minimum(out[bleed], 0.08)
    return out


def matte_to_silhouette_mask(matte: np.ndarray) -> np.ndarray:
    """Convert soft [0, 1] matte into a clean uint8 (0/255) character silhouette mask.

    Uses hysteresis thresholding (strong=0.55, weak=0.28) to preserve delicate hair strands
    while dropping dim smoke/flame haze, removes small stray floating sparks, fills small
    interior highlight pinholes, and applies mild edge cleanup for CNC routing.
    """
    h, w = matte.shape[:2]
    m = np.clip(matte.astype(np.float32, copy=False), 0.0, 1.0)
    strong = m >= 0.62
    if not np.any(strong):
        return np.zeros((h, w), dtype=np.uint8)
    weak = (m >= 0.38).astype(np.uint8)

    # Keep weak components connected to at least one strong core pixel.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    if num <= 1:
        return np.zeros((h, w), dtype=np.uint8)
    strong_ids = np.unique(labels[strong])
    strong_ids = strong_ids[strong_ids != 0]
    if strong_ids.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    areas = stats[:, cv2.CC_STAT_AREA]
    main_id = int(strong_ids[int(np.argmax(areas[strong_ids]))])
    main_area = int(areas[main_id])

    keep_ids: list[int] = [main_id]
    min_secondary = max(64, int(round(0.035 * main_area)))
    for cid in strong_ids:
        cid_i = int(cid)
        if cid_i == main_id:
            continue
        if int(areas[cid_i]) >= min_secondary and float(m[labels == cid_i].max()) >= 0.72:
            keep_ids.append(cid_i)

    mask = np.isin(labels, keep_ids).astype(np.uint8)

    # Fill enclosed interior pinholes smaller than 1.2% of main character area.
    inv = (mask == 0).astype(np.uint8)
    h_num, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if h_num > 1:
        border_ids = set(
            np.unique(np.concatenate([h_labels[0, :], h_labels[-1, :], h_labels[:, 0], h_labels[:, -1]])).tolist()
        )
        max_pinhole = max(64, int(round(0.012 * main_area)))
        fill = np.zeros(h_num, dtype=bool)
        fill[1:] = h_stats[1:, cv2.CC_STAT_AREA] < max_pinhole
        for bid in border_ids:
            if bid < h_num:
                fill[bid] = False
        mask[fill[h_labels]] = 1

    # Mild open/close to trim 1-2px unroutable hair fuzz without distorting silhouette.
    k_sz = max(3, int(round(0.003 * min(h, w))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return (mask > 0).astype(np.uint8) * 255


def composite_clean_background(
    rgb: np.ndarray,
    matte: np.ndarray,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Composite the matted subject cleanly onto a solid border background."""
    src = _ensure_rgb_u8(rgb)
    h, w = src.shape[:2]
    m = matte.astype(np.float32, copy=False)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip((m - 0.14) / 0.76, 0.0, 1.0).astype(np.float32)
    soft_a = cv2.GaussianBlur(a, (0, 0), 0.5)
    # Preserve crisp solid core and spotless exterior while feathering only the edge band.
    a = np.where(m >= 0.92, 1.0, np.where(m <= 0.12, 0.0, soft_a)).astype(np.float32)
    bg = np.asarray(bg_rgb, dtype=np.float32).reshape(1, 1, 3)
    out = np.rint(src.astype(np.float32) * a[..., None] + bg * (1.0 - a[..., None]))
    return np.clip(out, 0, 255).astype(np.uint8)
