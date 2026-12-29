"""Offline, point-guided selection. Only known, hash-checked ONNX graphs are run."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_HASHES = {
    "vision_encoder_quantized": "cce23c7b2e5d4f330932738fb67ba518e04b0d99ccdd1cccd22a7da4e01f2971",
    "prompt_encoder_mask_decoder_quantized": "cb90b279f549d2cab7fd6e20c38522438c65d84bdcca3d2a764cff7d857fdce2",
}
_LOCK = Lock()
_CACHE: OrderedDict[tuple, list[np.ndarray]] = OrderedDict()
_SUBJECTS: OrderedDict[tuple, np.ndarray | None] = OrderedDict()
_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _session(name: str):
    runtime = str(_ROOT / ".runtime")
    if runtime not in sys.path:
        sys.path.append(runtime)
    import onnxruntime as ort

    graph = (_ROOT / "models" / (name + ".onnx")).read_bytes()
    if hashlib.sha256(graph).hexdigest() != _HASHES[name]:
        raise ValueError("模型校验失败")
    options = ort.SessionOptions()
    # The image encoder uses large temporary attention matrices. Return those
    # buffers to the OS before tracing the opposite face or importing a new file.
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(graph, sess_options=options, providers=["CPUExecutionProvider"])


def _encode(rgb: np.ndarray, width: int, height: int) -> list[np.ndarray]:
    """Cache two feature maps in RAM. Never save the source image or its features to disk."""
    pixels = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    key = (width, height, hashlib.sha256(pixels).digest())
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    batch = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
    normalized = pixels.astype(np.float32) / 255
    normalized -= (.485, .456, .406)
    normalized /= (.229, .224, .225)
    batch[0, :, :height, :width] = normalized.transpose(2, 0, 1)
    result = _session("vision_encoder_quantized").run(None, {"pixel_values": batch})
    _CACHE[key] = result
    if len(_CACHE) > 2:
        _CACHE.popitem(last=False)
    return result


def _decode(features: list[np.ndarray], width: int, height: int,
            points: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """All prompts are positive, in normalized coordinates of the unpadded image."""
    inputs = {
        "image_embeddings": features[0],
        "image_positional_embeddings": features[1],
        "input_points": np.array([[points]], np.float32) * np.array([width, height], np.float32),
        "input_labels": np.ones((1, 1, len(points)), dtype=np.int64),
    }
    scores, masks = _session("prompt_encoder_mask_decoder_quantized").run(None, inputs)
    return scores[0, 0], masks[0, 0]


def _point_mask(rgb: np.ndarray, x: float, y: float, tolerance: float) -> np.ndarray | None:
    h, w = rgb.shape[:2]
    scale = 1024 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    scores, masks = _decode(_encode(rgb, width, height), width, height, [(x, y)])
    # SAM returns nested candidates (object, part and detail). At the midpoint,
    # prefer the part rather than painting a whole character from a single click.
    preference = np.interp(tolerance, [.4, 1, 1.8], [2, 1, 0])
    rank = scores - .20 * np.abs(np.arange(3) - preference)
    px, py = min(w - 1, int(x * w)), min(h - 1, int(y * h))
    for index in np.argsort(-rank):
        if scores[index] < .60:
            continue
        logits = cv2.resize(masks[index], (1024, 1024))[:height, :width]
        mask = cv2.resize(logits, (w, h)) > (1 - tolerance) * .85
        if mask[py, px] and .0003 <= mask.mean() <= .65:
            return mask
    return None


def semantic_mask(rgb: np.ndarray, x: float, y: float, tolerance: float = 1.) -> np.ndarray | None:
    """Select the pointed region in upright board coordinates, or defer to edge selection."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 8:
        return None
    if not (0 <= x <= 1 and 0 <= y <= 1 and np.isfinite(tolerance)):
        return None
    tolerance = float(np.clip(tolerance, .4, 1.8))
    try:
        with _LOCK:
            selected = _point_mask(rgb, x, y, tolerance)
    except Exception as exc:
        # Inference is optional. Native ORT errors vary by platform and driver.
        _LOG.warning("本机选区模型不可用，回退到边缘选择 (%s)", type(exc).__name__)
        return None
    if selected is None:
        return None
    h, w = selected.shape
    px, py = min(w - 1, int(x * w)), min(h - 1, int(y * h))
    # Restrict editing to the clicked component, allowing narrow breaks in linework.
    radius = max(1, round(min(w, h) * .004 * tolerance))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    expanded = cv2.dilate(selected.astype(np.uint8), kernel)
    _, labels = cv2.connectedComponents(expanded)
    component = labels[py, px]
    if not component or not selected[py, px]:
        return None
    region = selected & (labels == component)
    if region.mean() < .0003:
        return None
    return region.astype(np.uint8) * 255


def _silhouette(mask: np.ndarray, radius: int) -> np.ndarray:
    """Bridge small gaps and fill the largest outer contour, ignoring interior highlights."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    if contours:
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return filled.astype(bool)


def _infer_subject(rgb: np.ndarray, lines: np.ndarray) -> np.ndarray | None:
    h, w = lines.shape
    scale = 1024 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    features = _encode(rgb, width, height)

    # Require agreement between at least two independent object-level predictions.
    # A single center prompt often returns a prop rather than the entire figure.
    votes = np.zeros((height, width), np.uint8)
    for y in (.29, .48, .69, .82):
        for x in (.31, .52, .71):
            scores, masks = _decode(features, width, height, [(x, y)])
            if scores[0] < .52:
                continue
            region = cv2.resize(masks[0], (1024, 1024))[:height, :width] > 0
            border = region[:6].mean() + region[-6:].mean() + region[:, :6].mean() + region[:, -6:].mean()
            if .012 < region.mean() < .57 and border < .86:
                votes += region

    core = votes >= 2
    if core.mean() < .02:
        return None

    # A joint prompt from high line densities helps recover hair, shoulders and hems.
    density = cv2.resize(lines.astype(np.float32), (90, 90), interpolation=cv2.INTER_AREA)
    density = cv2.GaussianBlur(density, (0, 0), 3.)
    points = []
    for y in (.24, .5, .76):
        start = round((y - .105) * 90)
        patch = density[start:round((y + .105) * 90), 18:72]
        if patch.max() > .001:
            row, col = np.unravel_index(np.argmax(patch), patch.shape)
            points.append(((col + 18) / 90, (row + start) / 90))
    radius = max(2, round(.011 * min(width, height)))
    if len(points) >= 2:
        scores, masks = _decode(features, width, height, points)
        detail = _silhouette(cv2.resize(masks[0], (1024, 1024))[:height, :width] > -.5, radius)
        # A joint prompt can also pick an entire background. Keep the independent
        # vote if the joint proposal would flood most of the canvas.
        additional = detail & ~core
        if (scores[0] > .35 and detail.mean() < .52 and additional.mean() < .32
                and (core & detail).sum() > .1 * detail.sum()):
            core |= additional
    subject = _silhouette(core, radius)
    if subject.mean() > .68:
        subject = _silhouette(votes >= 3, radius)
    if not .055 <= subject.mean() <= .68:
        return None
    return cv2.resize(subject.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)


def subject_mask(rgb: np.ndarray, lines: np.ndarray) -> np.ndarray | None:
    """Return a continuous subject in board space, or None for geometric fallback."""
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or lines.shape != rgb.shape[:2] or min(lines.shape) < 32):
        return None
    try:
        # Skip flat logos and simple test charts. Use nearest sampling so that
        # resampling a hard edge cannot manufacture additional colors.
        sample = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_NEAREST)
        if len(np.unique(sample.reshape(-1, 3), axis=0)) < 32:
            return None
        key = (lines.shape, hashlib.sha256(np.ascontiguousarray(rgb)).digest(),
               hashlib.sha256(np.ascontiguousarray(lines, dtype=bool)).digest())
        with _LOCK:
            if key not in _SUBJECTS:
                _SUBJECTS[key] = _infer_subject(rgb, lines)
                if len(_SUBJECTS) > 2:
                    _SUBJECTS.popitem(last=False)
            _SUBJECTS.move_to_end(key)
            result = _SUBJECTS[key]
            return None if result is None else result.copy()
    except Exception as exc:
        _LOG.debug("本机 SAM 人物剪影不可用，尝试 ISNet-Anime 抠图 (%s)", type(exc).__name__)
        try:
            from .anime_matting import extract_character_matte, matte_to_silhouette_mask

            matte = extract_character_matte(rgb, alpha=None)
            if matte is not None:
                sil = matte_to_silhouette_mask(matte) > 0
                if 0.02 <= float(sil.mean()) <= 0.965:
                    return sil
        except Exception:
            pass
        return None
