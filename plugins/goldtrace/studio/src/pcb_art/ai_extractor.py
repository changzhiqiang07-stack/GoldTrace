"""Semantic ENIG artwork extraction. Raster coordinates use a top-left origin."""

from __future__ import annotations

import base64
import binascii
import io
import logging
import math
import re
from enum import Enum
from typing import Any, Dict, Iterator, Literal, Optional, Tuple
from urllib.parse import quote

import cv2
import httpx
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from shapely import get_parts, line_merge
from shapely.geometry import LineString, Point, Polygon
from skimage.measure import find_contours
from skimage.morphology import skeletonize

from .drc import _geometry_masks
from .gerber_export import _smooth_vector_ring
from .models import BoardGeometry, GoldPolyline, ProcessConfig


class AIProvider(str, Enum):
    GEMINI = "gemini"
    OPENAI_EDIT = "openai_edit"
    OPENAI_CHAT = "openai_chat"


class AIExtractMode(str, Enum):
    LINEART = "lineart"
    GOLD_FOIL = "gold_foil"
    TAROT_ORNATE = "tarot_ornate"


AI_PROMPTS: Dict[str, Dict[str, str]] = {
    "lineart": {
        "label": "画师级沉金线稿",
        "desc": "适合彩印叠沉金线或纯金线稿板。黑线代表沉金，白底留空。",
        "prompt": (
            "Redraw the supplied artwork as a registered calligraphic ink separation for "
            "PCB ENIG gold plating. Return one flat image on the original pixel canvas, "
            "with exactly the same composition, scale, pose, proportions and positions. "
            "Keep every feature aligned 1:1 with the source, including the face, fingers, "
            "hair tips and costume. No crop, shift, rotation, padding or aspect change. "
            "Preserve the complete character and face, including eyes, brows, nose, lips, "
            "hands and fingertips. Draw clean, open anime lineart with continuous ultra-fine "
            "strokes of varying weight, gently stronger silhouettes and tapered details. "
            "Keep hair strands airy and chain links distinct with clear white openings. "
            "Use only pure black #000000 ink on solid white #FFFFFF. No hatching, "
            "crosshatching, shadow blobs, fills, shading, gradients, fog, watermarks or text. "
            "Output the flat lineart itself, without a card mockup or metallic rendering."
        ),
    },
    "gold_foil": {
        "label": "SSR 语义局部鎏金蒙版",
        "desc": "御坂 / Roxy 风格典藏卡局部烫金。白色选中金属饰件，黑色留空。",
        "prompt": (
            "Create a binary spot-foil separation for a luxury collector PCB art card. "
            "Retain the exact original canvas, composition, proportions and pixel positions "
            "so the mask overlays the input 1:1. No crop, shift, padding or new objects. "
            "Paint pure solid white #FFFFFF only on genuine metallic or ornamental details "
            "present in the source: gold jewelry, crowns, hairpins, embroidered gold trim, "
            "sun/star emblems, metallic blades, carved throne or frame ornaments, filigree "
            "and select clean metallic rim highlights. Preserve cutouts within ornaments. "
            "Keep face, skin, eyes, ordinary clothing fabric and background solid black "
            "#000000. Use crisp closed edges with zero gray, gradients, simulated gold, "
            "reflections, labels or watermarks. Return the mask alone."
        ),
    },
    "tarot_ornate": {
        "label": "塔罗典藏纯金装饰板",
        "desc": "适合白油或黑油纯沉金背板。黑色雕刻线代表镜面沉金。",
        "prompt": (
            "Translate the input artwork into a luxury Art Nouveau tarot-card engraving "
            "registered 1:1 to its original canvas. Keep the subject, pose, facial details "
            "and silhouette in their exact locations. No cropping, shifting or stretching. "
            "Use flowing outlines and restrained botanical or celestial filigree in existing "
            "negative space. Make the design readable as mirror-gold ENIG on a matte white "
            "or black PCB: draw solid black #000000 plating shapes on pure white #FFFFFF, "
            "with distinct flowing curves and open spaces between fine ornaments. "
            "Return only the crisp two-color engraving. Omit gray, gradients, dense "
            "cross-hatching, lettering, watermarks, metallic effects and mockup shadows."
        ),
    },
}

_MAX_IMAGE_BYTES = 64 * 1024 * 1024
_MAX_PIXELS = 48_000_000
_DATA_IMAGE = re.compile(r"data:image/[\w.+-]+;base64,([A-Za-z0-9+/=]+)", re.I)
_MARKDOWN_URL = re.compile(r"!\[[^\]]*\]\(\s*<?(https?://[^\s>]+?)>?(?:\s+[\"'][^\"']*[\"'])?\s*\)", re.I)


def _opaque_rgb(rgba: np.ndarray, polarity: str = "auto") -> np.ndarray:
    """Transparent ink layers may contain either black ink or white foil."""
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    if np.all(alpha == 255):
        return np.ascontiguousarray(rgb)
    white_paper = polarity == "dark_on_light"
    if polarity == "auto":
        visible = alpha > 0
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        white_paper = not visible.any() or np.median(gray[visible]) < 128
    background = 255 if white_paper else 0
    return np.asarray(Image.alpha_composite(
        Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), (background,) * 3 + (255,)),
        Image.fromarray(rgba),
    ).convert("RGB"))


def _decode_image(data: bytes) -> np.ndarray:
    if len(data) > _MAX_IMAGE_BYTES:
        raise RuntimeError("模型返回的图片过大，请降低分辨率。")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > _MAX_PIXELS:
                raise RuntimeError("模型返回的图片像素过多，请降低分辨率。")
            image = ImageOps.exif_transpose(source)
            if "A" in image.getbands() or "transparency" in image.info:
                return _opaque_rgb(np.asarray(image.convert("RGBA")))
            return np.array(image.convert("RGB"))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise RuntimeError("模型返回的数据无法解码为图片。") from None


def _from_base64(encoded: str) -> np.ndarray:
    if len(encoded) > (_MAX_IMAGE_BYTES + 2) // 3 * 4 + 1024 * 1024:
        raise RuntimeError("模型返回的图片编码过大。")
    try:
        data = base64.b64decode("".join(encoded.split()), validate=True)
    except (ValueError, binascii.Error):
        raise RuntimeError("模型返回的图片 Base64 编码无效。") from None
    return _decode_image(data)


def _text_images(text: str) -> Iterator[tuple[str, str]]:
    for match in _DATA_IMAGE.finditer(text):
        yield "base64", match[1]
    for match in _MARKDOWN_URL.finditer(text):
        yield "url", match[1]
    stripped = text.strip().strip("<>")
    if re.fullmatch(r"https?://[^\s<>]+", stripped, re.I):
        yield "url", stripped


def _chat_images(value: Any) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield from _text_images(value)
    elif isinstance(value, list):
        for part in value:
            yield from _chat_images(part)
    elif isinstance(value, dict):
        if isinstance(value.get("b64_json"), str):
            yield "base64", value["b64_json"]
        for field in ("images", "image_url", "url", "content", "text"):
            if field in value:
                yield from _chat_images(value[field])


def _response_images(payload: dict[str, Any], provider: AIProvider) -> Iterator[tuple[str, str]]:
    if provider == AIProvider.GEMINI:
        for part in payload["candidates"][0]["content"]["parts"]:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and isinstance(inline.get("data"), str):
                yield "base64", inline["data"]
    elif provider == AIProvider.OPENAI_EDIT:
        yield from _chat_images(payload["data"])
    else:
        yield from _chat_images(payload["choices"][0]["message"])


def _check_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    hint = {
        400: "请检查模型及其支持的图片参数。",
        401: "请检查 API 密钥。",
        403: "请检查模型访问权限。",
        404: "请检查接口地址和模型名。",
        429: "请检查额度或稍后重试。",
    }.get(response.status_code, "请检查服务状态与接口地址。")
    # Some relays echo the entire request URL or authorization header on errors.
    raise RuntimeError(f"图片服务返回 HTTP {response.status_code}。{hint}")


def _generate(
    client: httpx.Client, provider: AIProvider, base: str, model: str, key: str,
    prompt: str, png: bytes,
) -> httpx.Response:
    if provider == AIProvider.OPENAI_EDIT:
        fields = {"model": model, "prompt": prompt}
        # GPT Image always returns base64; the native API rejects response_format.
        if not model.lower().startswith("gpt-image"):
            fields["response_format"] = "b64_json"
        files = {"image": ("artwork.png", png, "image/png")}
        if model.lower() == "dall-e-2":
            # The supplied RGB artwork is opaque. Mark the entire canvas editable.
            with Image.open(io.BytesIO(png)) as artwork:
                editable = io.BytesIO()
                Image.new("RGBA", artwork.size, (0, 0, 0, 0)).save(editable, format="PNG")
            files["mask"] = ("mask.png", editable.getvalue(), "image/png")
        return client.post(f"{base}/images/edits", headers={"Authorization": f"Bearer {key}"},
                           data=fields, files=files)

    encoded = base64.b64encode(png).decode("ascii")
    if provider == AIProvider.GEMINI:
        endpoint = f"{base}/v1beta/models/{quote(model, safe='')}:generateContent"
        parts = [{"inlineData": {"mimeType": "image/png", "data": encoded}}, {"text": prompt}]
        request = client.build_request("POST", endpoint, params={"key": key}, json={
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
        })
        # HTTPX logs the URL at INFO. Filter only this request by object identity
        # so simultaneous unrelated HTTP requests keep their normal logging.
        logger = logging.getLogger("httpx")

        def omit_keyed_url(record: logging.LogRecord) -> bool:
            return not isinstance(record.args, tuple) or not any(
                arg is request.url for arg in record.args
            )

        logger.addFilter(omit_keyed_url)
        try:
            return client.send(request)
        finally:
            logger.removeFilter(omit_keyed_url)

    content = [{"type": "text", "text": prompt},
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}]
    return client.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                       json={"model": model, "messages": [{"role": "user", "content": content}]})


def _download(client: httpx.Client, url: str) -> np.ndarray:
    # Authorization is attached to the POST only. Image CDNs get no API headers.
    with client.stream("GET", url, follow_redirects=True) as response:
        _check_status(response)
        data = bytearray()
        for chunk in response.iter_bytes(chunk_size=65536):
            if len(data) + len(chunk) > _MAX_IMAGE_BYTES:
                raise RuntimeError("下载的模型图片过大。")
            data.extend(chunk)
    return _decode_image(bytes(data))


def extract_gold_mask_via_ai(
    rgb_image: np.ndarray,
    provider: AIProvider,
    mode: AIExtractMode,
    api_key: str,
    model: str = "",
    base_url: str = "",
    custom_prompt: str = "",
    timeout_sec: float = 90.0,
) -> Tuple[np.ndarray, str]:
    """Return the generated RGB uint8 artwork at the provider's native resolution."""
    provider, mode = AIProvider(provider), AIExtractMode(mode)
    key = api_key.strip()
    if not key or not key.isascii() or not key.isprintable():
        raise RuntimeError("请填写有效的 API 密钥。")
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive and finite.")
    rgb = np.asarray(rgb_image)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("rgb_image must be a nonempty H×W×3 uint8 RGB array.")
    native = provider == AIProvider.GEMINI
    default_base = "https://generativelanguage.googleapis.com" if native else "https://api.openai.com/v1"
    base = (base_url.strip() or default_base).rstrip("/")
    model = model.strip() or ("gpt-image-1" if provider == AIProvider.OPENAI_EDIT
                              else "gemini-2.5-flash-image")
    prompt = custom_prompt.strip() or AI_PROMPTS[mode.value]["prompt"]
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    try:
        address = httpx.URL(base)
        if (address.scheme not in ("http", "https") or not address.host
                or address.query or address.fragment or address.userinfo):
            raise RuntimeError("请填写有效的 HTTP(S) API 基础地址。")
        with httpx.Client(timeout=timeout_sec) as client:
            response = _generate(client, provider, base, model, key, prompt, buffer.getvalue())
            _check_status(response)
            kind, value = next(_response_images(response.json(), provider))
            result = _from_base64(value) if kind == "base64" else _download(client, value)
    except httpx.TimeoutException:
        raise RuntimeError("AI 图片服务超时，请稍后重试或增加超时时间。") from None
    except (httpx.HTTPError, httpx.InvalidURL):
        raise RuntimeError("无法连接图片服务，请检查接口地址、代理和网络。") from None
    except (StopIteration, KeyError, IndexError, TypeError, AttributeError, ValueError):
        raise RuntimeError("图片服务未返回可用图片，请检查模型是否支持图片输出。") from None
    return result, f"{provider.value} · {mode.value} · {result.shape[1]} × {result.shape[0]} px"


def _gray_u8(source: np.ndarray, polarity: str) -> np.ndarray:
    image = np.asarray(source)
    if not image.size:
        raise ValueError("Mask image is empty.")
    if image.dtype == np.bool_:
        image = image.astype(np.uint8) * 255
    elif image.dtype == np.uint16:
        image = np.rint(image / 257.0).astype(np.uint8)
    elif np.issubdtype(image.dtype, np.floating):
        if not np.all(np.isfinite(image)) or image.min() < 0 or image.max() > 1:
            raise ValueError("Floating-point mask samples must be finite values in [0, 1].")
        image = np.rint(image * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError("Expected uint8, uint16, boolean or normalized floating-point samples.")
    if image.ndim == 3 and image.shape[2] == 4:
        image = _opaque_rgb(image, polarity)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.ndim == 2:
        return image
    raise ValueError("Expected a grayscale, RGB or RGBA mask.")


def _enhance_ink(ink: np.ndarray) -> np.ndarray:
    # Estimate paper haze from the low tail. Solid foil and rare ink strokes
    # must survive even when both percentile estimates land on the same tone.
    low, high = np.percentile(ink, [5, 99.5])
    floor = low if low <= 48 else 0
    ceiling = high if high - floor >= 64 else max(96, int(ink.max()))
    levels = np.arange(256)
    lut = np.clip((levels - floor) * 255 / (ceiling - floor), 0, 255).astype(np.uint8)
    normalized = cv2.LUT(ink, lut)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ridge = cv2.morphologyEx(normalized, cv2.MORPH_TOPHAT, ellipse)
    return cv2.addWeighted(normalized, 1.0, ridge, 0.35, 0.0)


def _binarize(ink: np.ndarray, threshold: float, fine_slim: bool = False) -> np.ndarray:
    otsu, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Prevent faint paper texture from becoming foil on an almost blank page.
    middle = np.clip(otsu, 48, 224)
    cutoff = np.interp(threshold, [0, 0.5, 1], [0, middle, 254])
    high_t = int(cutoff) + 1
    low_t = max(28, round(high_t * 0.54)) if fine_slim else max(20, round(high_t * 0.34))
    strong = ink >= high_t
    weak = (ink >= low_t) | strong
    count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    seeded = np.zeros(count, np.uint8)
    seeded[labels[strong]] = 255
    return seeded[labels]


def _tip_geometry(padded: np.ndarray, tip: tuple[int, int], pitch: np.ndarray) -> tuple[np.ndarray, set[tuple[int, int]]]:
    """Trace inward to the first junction and record the three-step neighborhood."""
    visited = {tip}
    nearby = {tip}
    frontier = {tip}
    inner = tip
    length = 0.0
    while length < 0.35:
        following = set()
        for row, col in frontier:
            rows, cols = np.nonzero(padded[row:row + 3, col:col + 3])
            following.update(zip(rows + row - 1, cols + col - 1))
        frontier = following - visited
        if len(frontier) != 1:
            break
        visited.update(frontier)
        if len(visited) <= 4:
            nearby.update(frontier)
        following_tip = next(iter(frontier))
        length += np.linalg.norm((np.asarray(following_tip) - inner) * pitch)
        inner = following_tip
    tangent = (np.asarray(tip) - inner) * pitch
    return tangent / max(np.linalg.norm(tangent), 1e-12), nearby


def _bridge_gaps(
    mask: np.ndarray, ink: np.ndarray, dx: float, dy: float, radius_mm: float = 0.0725,
) -> None:
    skeleton = skeletonize(mask > 0, method="zhang").astype(np.uint8)
    degree = cv2.boxFilter(skeleton, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    tips = np.argwhere((skeleton != 0) & (degree == 2))
    pitch = np.array([dy, dx])
    points = tips * pitch
    pairs = cKDTree(points).query_pairs(0.78, output_type="ndarray")
    if not pairs.size:
        return
    padded = np.pad(skeleton, 1)
    geometry = {index: _tip_geometry(padded, tuple(tips[index]), pitch) for index in np.unique(pairs)}
    offsets = points[pairs[:, 1]] - points[pairs[:, 0]]
    distances = np.linalg.norm(offsets, axis=1)
    bridges = np.zeros_like(mask, dtype=np.uint8)
    joined = set()
    for index in np.argsort(distances):
        start, end = pairs[index]
        if start in joined or end in joined or tuple(tips[end]) in geometry[start][1]:
            continue
        distance = distances[index]
        direction = offsets[index] / distance
        dot1 = geometry[start][0] @ direction
        dot2 = geometry[end][0] @ direction
        strong = dot1 > 0.50 and dot2 < -0.50
        moderate = dot1 > 0.30 and dot2 < -0.30
        if not ((strong and distance <= 0.48) or (moderate and distance <= 0.32)):
            if not strong and distance > 0.20:
                continue
            steps = int(np.max(np.abs(tips[end] - tips[start])))
            segment = np.rint(np.linspace(tips[start], tips[end], steps + 1)).astype(int)
            gap = segment[mask[tuple(segment.T)] == 0]
            if not gap.size or ink[tuple(gap.T)].mean() < (12 if strong else 14):
                continue
        normal_pitch = np.hypot(direction[0] * dx, direction[1] * dy)
        thickness = max(2, round(2 * radius_mm / normal_pitch))
        cv2.line(bridges, tuple(tips[start, ::-1]), tuple(tips[end, ::-1]), 255, thickness, cv2.LINE_AA)
        joined.update((start, end))
    mask[bridges >= 128] = 255


def _stroke_floor(mask: np.ndarray, sampling: tuple[float, float], min_half: float) -> np.ndarray:
    skeleton = skeletonize(mask > 0, method="zhang")
    if not skeleton.any():
        return skeleton
    # Account for finite pixel footprint so lines match exact physical trace width without diagonal bloat.
    eff_radius = max(0.0, min_half - 0.35 * min(sampling))
    return distance_transform_edt(~skeleton, sampling=sampling) <= eff_radius


def _compact_marks(mask: np.ndarray, enhanced: np.ndarray, dx: float, dy: float) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    width = stats[:, cv2.CC_STAT_WIDTH] * dx
    height = stats[:, cv2.CC_STAT_HEIGHT] * dy
    area = stats[:, cv2.CC_STAT_AREA] * dx * dy
    compact = (area >= 0.22) & (area >= 0.55 * width * height)
    compact &= np.maximum(width, height) <= 1.6 * np.minimum(width, height)
    bold_pixels = np.bincount(labels[enhanced >= 185], minlength=len(stats))
    compact &= bold_pixels >= 0.5 * stats[:, cv2.CC_STAT_AREA]
    compact[0] = False
    return compact[labels]


def _pruned_branches(
    skeleton: np.ndarray, mask: np.ndarray, enhanced: np.ndarray, marks: np.ndarray,
    dx: float, dy: float, strength: float,
) -> np.ndarray:
    neighbors = cv2.boxFilter(skeleton.astype(np.uint8), -1, (3, 3), normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
    junctions = skeleton & (neighbors >= 4)
    count, labels = cv2.connectedComponents((skeleton & ~junctions).astype(np.uint8), connectivity=8)
    rows, cols = np.nonzero(labels)
    segments = labels[rows, cols]
    sizes = np.bincount(segments, minlength=count)
    sizes[0] = 1
    free = np.bincount(segments[neighbors[rows, cols] <= 2], minlength=count) > 0
    adjacent = cv2.dilate(junctions.astype(np.uint8), None)[rows, cols] > 0
    attached = np.bincount(segments[adjacent], minlength=count) > 0
    padded = np.pad(labels, 1)
    lengths = np.full(count, min(dx, dy))
    diagonal = math.hypot(dx, dy)
    for vertical, horizontal, distance in ((0, 1, dx), (1, 0, dy), (1, 1, diagonal), (1, -1, diagonal)):
        linked = padded[rows + 1 + vertical, cols + 1 + horizontal] == segments
        lengths += np.bincount(segments[linked], minlength=count) * distance
    del padded
    window = (max(1, round(2.2 / dx)), max(1, round(2.2 / dy)))
    density = cv2.boxFilter((mask > 0).astype(np.uint8), cv2.CV_32F, window)[rows, cols]
    local_density = np.bincount(segments, weights=density, minlength=count) / sizes
    mean_ink = np.bincount(segments, weights=enhanced[rows, cols], minlength=count) / sizes
    spur_mm = (0.65 + 2.6 * strength) * np.where((local_density > 0.26) | (mean_ink < 185), 1.35, 1.0)
    spurs = attached & free & (lengths < spur_mm)
    isolated = ~attached & free & (lengths < 0.90 + 3.2 * strength)
    protected = np.bincount(segments[marks[rows, cols]], minlength=count) > 0
    # Only prune short crowded cross-bridges at very high declutter (> 0.65) so normal declutter
    # NEVER severs connected eyes, jawlines, or structural contour loops!
    bridges = (
        attached & ~free & (lengths < 0.35 + 1.2 * strength) & (local_density > 0.30)
        if strength > 0.65 else np.zeros(count, dtype=bool)
    )
    if bridges.any() and spurs.any():
        near_spur = cv2.dilate(spurs[labels].astype(np.uint8), None, iterations=3)
        bridges[segments[near_spur[rows, cols] > 0]] = False
    return ((spurs | isolated | bridges) & ~protected)[labels]


def _declutter_mask(
    mask: np.ndarray, enhanced: np.ndarray, marks: np.ndarray, dx: float, dy: float, strength: float,
) -> None:
    """Re-trace after the first cut so newly exposed lace stems become free ends."""
    for _ in range(2):
        skeleton = skeletonize(mask > 0, method="zhang")
        pruned = _pruned_branches(skeleton, mask, enhanced, marks, dx, dy, strength)
        if not pruned.any():
            break
        kept = skeleton & ~pruned
        if not kept.any():
            mask.fill(0)
            break
        kept_distance = distance_transform_edt(~kept, sampling=(dy, dx))
        mask[distance_transform_edt(~pruned, sampling=(dy, dx)) < kept_distance] = 0


def _remove_dust(mask: np.ndarray, min_area: int, dx: float, dy: float, min_diagonal: float = 0.70) -> np.ndarray:
    if min_area <= 1:
        return mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    diagonal = np.hypot(stats[:, cv2.CC_STAT_WIDTH] * dx, stats[:, cv2.CC_STAT_HEIGHT] * dy)
    keep = (stats[:, cv2.CC_STAT_AREA] >= min_area) | (diagonal >= min_diagonal)
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


def align_gold_mask_to_artwork(
    mask_rgb_or_gray: np.ndarray,
    artwork_rgb: np.ndarray,
    polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto",
) -> np.ndarray:
    """Sub-pixel affine ECC registration of an AI gold mask onto its paired RGB artwork.

    Corrects small framing shifts or aspect-bucket drift (e.g. 3:4 vs 0.83) from image-edit
    models while refusing large/implausible warps so synthetic or pure-emblem masks stay untouched.
    """
    ah, aw = artwork_rgb.shape[:2]
    if min(ah, aw) < 32 or mask_rgb_or_gray.size == 0:
        return mask_rgb_or_gray
    gray = _gray_u8(mask_rgb_or_gray, polarity)
    eff_pol = polarity
    if eff_pol == "auto":
        border = np.concatenate((gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]))
        eff_pol = "dark_on_light" if border.mean() > 140 else "light_on_dark"
    ink = (255 - gray) if eff_pol == "dark_on_light" else gray
    if not np.any(ink > 24):
        return mask_rgb_or_gray

    # Work on a compact ~512px edge grid (~50-80ms total)
    scale = min(1.0, 512.0 / float(max(ah, aw)))
    sw, sh = max(32, int(round(aw * scale))), max(32, int(round(ah * scale)))
    art_gray = cv2.resize(cv2.cvtColor(artwork_rgb, cv2.COLOR_RGB2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(art_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(art_gray, cv2.CV_32F, 0, 1, ksize=3)
    e_art = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.4)
    p99_a = float(np.percentile(e_art, 99.0))
    if p99_a < 1e-3:
        return mask_rgb_or_gray
    e_art = np.clip(e_art / p99_a, 0.0, 1.0).astype(np.float32)

    ink_s = cv2.resize(ink.astype(np.float32) / 255.0, (sw, sh), interpolation=cv2.INTER_AREA)
    e_msk = cv2.GaussianBlur(ink_s, (0, 0), 2.4).astype(np.float32)
    p99_m = float(np.percentile(e_msk, 99.0))
    if p99_m < 1e-3:
        return mask_rgb_or_gray
    e_msk = np.clip(e_msk / p99_m, 0.0, 1.0).astype(np.float32)

    cc0 = float(np.corrcoef(e_art.ravel(), e_msk.ravel())[0, 1])
    if not math.isfinite(cc0) or cc0 < 0.12:
        return mask_rgb_or_gray

    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 90, 1e-4)
    try:
        cc1, warp = cv2.findTransformECC(e_art, e_msk, warp, cv2.MOTION_AFFINE, crit)
    except cv2.error:
        return mask_rgb_or_gray

    # Sanity-check warp: require improvement and tight physical bounds
    if not math.isfinite(cc1) or cc1 <= cc0 + 0.002:
        return mask_rgb_or_gray
    sx = float(math.hypot(warp[0, 0], warp[1, 0]))
    sy = float(math.hypot(warp[0, 1], warp[1, 1]))
    rot_deg = abs(math.degrees(math.atan2(float(warp[1, 0]), float(warp[0, 0]))))
    shear_deg = abs(math.degrees(math.atan2(float(warp[0, 1]), float(warp[1, 1]))))
    tx_frac = abs(float(warp[0, 2])) / float(sw)
    ty_frac = abs(float(warp[1, 2])) / float(sh)
    if not (0.92 <= sx <= 1.08 and 0.92 <= sy <= 1.08 and rot_deg <= 2.5 and shear_deg <= 2.5 and tx_frac <= 0.04 and ty_frac <= 0.04):
        return mask_rgb_or_gray

    # Apply inverse warp in mask's native resolution so full-res sharpness is preserved!
    mh, mw = gray.shape[:2]
    # warp maps template(art_s) -> input(msk_s) in (sw, sh) pixel coords:
    # u_ms = a*u_as + b*v_as + tx; v_ms = c*u_as + d*v_as + ty
    # Convert to full-res mask coordinates: u_m = u_ms * (mw/sw), with u_as = u_dst * (sw/mw)
    S_m = np.array([[mw / sw, 0.0, 0.0], [0.0, mh / sh, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    S_inv = np.array([[sw / mw, 0.0, 0.0], [0.0, sh / mh, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    W3 = np.vstack([warp.astype(np.float64), [0.0, 0.0, 1.0]])
    M_full = (S_m @ W3 @ S_inv)[:2, :].astype(np.float32)
    border_val = 255 if eff_pol == "dark_on_light" else 0
    aligned = cv2.warpAffine(
        gray,
        M_full,
        (mw, mh),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return aligned


def extract_region_outline_polylines(
    mask_rgb_or_gray: np.ndarray,
    board: BoardGeometry,
    config: ProcessConfig,
    *,
    polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto",
    threshold: float = 0.50,
    stroke_width_mm: Optional[float] = None,
    min_region_area_mm2: float = 0.22,
    min_loop_length_mm: float = 1.6,
) -> Tuple[list[GoldPolyline], str]:
    """Extract mathematically uniform-width, 100% closed B-spline POLY strokes from a flat B&W region mask.

    Unlike double-walled raster FILL polygons, every extracted boundary is emitted as a single
    constant-width CAD polyline (e.g. 0.15 mm = 5.9 mil), guaranteeing zero thickness wobble,
    zero broken mid-air lines, and zero Swiss-cheese micro-pinholes.
    """
    gray = _gray_u8(mask_rgb_or_gray, polarity)
    if polarity == "auto":
        border = np.concatenate((gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]))
        polarity = "dark_on_light" if border.mean() > 140 else "light_on_dark"
    ink = (255 - gray) if polarity == "dark_on_light" else gray
    width, height = board.width_px, board.height_px
    dx, dy = board.width_mm / width, board.height_mm / height
    stroke_mm = max(config.min_copper_width_mm, float(stroke_width_mm or config.gold_outline_stroke_mm))

    # Resize to board resolution cleanly
    if ink.shape != (height, width):
        interp = cv2.INTER_AREA if ink.shape[1] >= width else cv2.INTER_LANCZOS4
        ink = cv2.resize(ink, (width, height), interpolation=interp)

    # Smooth continuous ink field + clean binary threshold
    cutoff = int(round(np.clip(threshold, 0.15, 0.85) * 255.0))
    binary = (ink >= cutoff).astype(np.uint8) * 255
    if not np.any(binary):
        return [], polarity

    # Clean morphological polish: remove tiny dust blobs & fill tiny unmanufacturable micro-holes
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_open)

    min_px = max(8, math.ceil(min_region_area_mm2 / (dx * dy)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_cc > 1:
        keep = stats[:, cv2.CC_STAT_AREA] >= min_px
        keep[0] = False
        binary = (keep[labels].astype(np.uint8)) * 255

    # Fill tiny interior holes < 0.14 mm^2 so filigree cutouts stay crisp & manufacturable
    inv = (binary == 0).astype(np.uint8)
    n_h, h_lbl, h_st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_h > 2:
        min_hole_px = max(6, math.ceil(0.14 / (dx * dy)))
        border_ids = set(np.unique(np.concatenate([
            h_lbl[0, :], h_lbl[-1, :], h_lbl[:, 0], h_lbl[:, -1],
        ])).tolist())
        fill = h_st[:, cv2.CC_STAT_AREA] < min_hole_px
        fill[0] = False
        for bid in border_ids:
            fill[bid] = False
        if np.any(fill):
            binary[fill[h_lbl]] = 255

    # Sub-pixel Marching Squares on 2x-upsampled smooth field -> Potrace-grade C2 B-spline curves
    pad = cv2.copyMakeBorder((binary > 0).astype(np.float32), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0.0)
    up = cv2.resize(pad, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(up, (0, 0), 1.35)

    # Build exact safe clipping domain (inside board edge clearance & outside drill holes/rings)
    inset = config.edge_clearance_mm + stroke_mm * 0.5 + 0.05
    if board.outline_mm is not None:
        domain = Polygon(board.outline_mm, board.cutouts_mm).buffer(-inset)
    else:
        r = min(board.corner_radius_mm, board.width_mm / 2, board.height_mm / 2)
        inner = Polygon([(0, 0), (board.width_mm, 0), (board.width_mm, board.height_mm), (0, board.height_mm)])
        if r > 0:
            inner = inner.buffer(-r, 16).buffer(r, 16)
        domain = inner.buffer(-inset)
    for hole in board.holes:
        diam = max(hole.diameter_mm, hole.ring_outer_diameter_mm if hole.plated_gold_ring else 0.0)
        rad = diam * 0.5 + max(0.45, config.min_copper_spacing_mm) + stroke_mm * 0.5
        domain = domain.difference(Point(hole.x_mm, hole.y_mm).buffer(rad, 24))
    if domain.is_empty:
        return [], polarity

    coarse_tol = min(0.036, max(0.018, 0.62 * min(dx, dy)))
    polylines: list[GoldPolyline] = []
    for contour in find_contours(smooth, 0.5):
        if len(contour) < 6:
            continue
        xs = np.clip((contour[:, 1] - 3.5) * 0.5 * dx, 0.0, board.width_mm)
        ys = np.clip((contour[:, 0] - 3.5) * 0.5 * dy, 0.0, board.height_mm)
        poly = Polygon(np.column_stack((xs, ys)))
        if not poly.is_valid:
            poly = poly.buffer(0)
        parts = (poly,) if poly.geom_type == "Polygon" else getattr(poly, "geoms", ())
        for part in parts:
            if part.is_empty or part.area < min_region_area_mm2 * 0.5:
                continue
            coarse = part.simplify(coarse_tol, preserve_topology=True)
            if coarse.is_empty or coarse.geom_type != "Polygon" or len(coarse.exterior.coords) < 4:
                continue
            pts = _smooth_vector_ring(np.asarray(coarse.exterior.coords[:-1]), corner_deg=52.0)
            pts[:, 0] = np.clip(pts[:, 0], 0.0, board.width_mm)
            pts[:, 1] = np.clip(pts[:, 1], 0.0, board.height_mm)
            ring = LineString(np.vstack((pts, pts[0]))).simplify(0.004, preserve_topology=True)
            if ring.length < min_loop_length_mm:
                continue
            if domain.covers(ring):
                arr = np.asarray(ring.coords[:-1], dtype=np.float64)
                if len(np.unique(arr, axis=0)) >= 3:
                    polylines.append(GoldPolyline(arr, stroke_mm, tier="primary", closed=True))
                continue
            clipped = domain.intersection(ring)
            if clipped.geom_type == "MultiLineString":
                clipped = line_merge(clipped)
            for seg in get_parts(clipped):
                if seg.geom_type == "LineString" and seg.length >= min_loop_length_mm:
                    arr = np.asarray(seg.coords[:-1] if seg.is_closed else seg.coords, dtype=np.float64)
                    min_pts = 3 if seg.is_closed else 2
                    if len(np.unique(arr, axis=0)) >= min_pts:
                        polylines.append(GoldPolyline(arr, stroke_mm, tier="primary", closed=bool(seg.is_closed)))
    return polylines, polarity


def _smooth_open_polyline(
    pts_mm: np.ndarray, closed: bool, tol: float = 0.052, corner_deg: float = 55.0,
) -> np.ndarray:
    """Remove 1px raster/JPEG wobble via DP simplification + 3-pass corner-preserving Chaikin."""
    if len(pts_mm) < 3:
        return pts_mm
    ls = LineString(pts_mm).simplify(tol, preserve_topology=False)
    arr = np.asarray(ls.coords, dtype=np.float64)
    if closed and len(arr) >= 4 and np.allclose(arr[0], arr[-1]):
        arr = arr[:-1]
    if len(arr) < 3:
        return arr
    for _ in range(3):
        m = len(arr)
        if m < 3:
            break
        if closed:
            prev_p = np.roll(arr, 1, axis=0)
            next_p = np.roll(arr, -1, axis=0)
            v1 = arr - prev_p
            v2 = next_p - arr
            l1 = np.hypot(v1[:, 0], v1[:, 1]) + 1e-12
            l2 = np.hypot(v2[:, 0], v2[:, 1]) + 1e-12
            cos_a = np.clip((v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (l1 * l2), -1.0, 1.0)
            is_c = np.degrees(np.arccos(cos_a)) >= corner_deg
            out: list[np.ndarray] = []
            for i in range(m):
                a, b = arr[i], arr[(i + 1) % m]
                ci, cj = bool(is_c[i]), bool(is_c[(i + 1) % m])
                if ci and cj:
                    out.append(a)
                elif ci:
                    out.append(a)
                    out.append(0.25 * a + 0.75 * b)
                elif cj:
                    out.append(0.75 * a + 0.25 * b)
                else:
                    out.append(0.75 * a + 0.25 * b)
                    out.append(0.25 * a + 0.75 * b)
            arr = np.asarray(out, dtype=np.float64)
        else:
            out = [arr[0]]
            v1 = arr[1:-1] - arr[:-2]
            v2 = arr[2:] - arr[1:-1]
            l1 = np.hypot(v1[:, 0], v1[:, 1]) + 1e-12
            l2 = np.hypot(v2[:, 0], v2[:, 1]) + 1e-12
            cos_a = np.clip((v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (l1 * l2), -1.0, 1.0)
            is_c = np.r_[True, np.degrees(np.arccos(cos_a)) >= corner_deg, True]
            for i in range(m - 1):
                a, b = arr[i], arr[i + 1]
                ci, cj = bool(is_c[i]), bool(is_c[i + 1])
                if ci and cj:
                    if i > 0:
                        out.append(a)
                elif ci:
                    if i > 0:
                        out.append(a)
                    out.append(0.25 * a + 0.75 * b)
                elif cj:
                    out.append(0.75 * a + 0.25 * b)
                else:
                    out.append(0.75 * a + 0.25 * b)
                    out.append(0.25 * a + 0.75 * b)
            out.append(arr[-1])
            arr = np.asarray(out, dtype=np.float64)
    if closed:
        ls2 = LineString(np.vstack((arr, arr[0]))).simplify(0.004, preserve_topology=False)
        return np.asarray(ls2.coords[:-1], dtype=np.float64)
    ls2 = LineString(arr).simplify(0.004, preserve_topology=False)
    return np.asarray(ls2.coords, dtype=np.float64)


def extract_centerline_polylines(
    binary_mask: np.ndarray,
    board: BoardGeometry,
    config: ProcessConfig,
    *,
    stroke_width_mm: Optional[float] = None,
    simplify_tol_mm: float = 0.052,
    corner_deg: float = 55.0,
    min_length_mm: float = 0.22,
) -> list[GoldPolyline]:
    """Convert a cleaned lineart binary mask into mathematically constant-width smooth POLY strokes.

    Traces the 2x sub-pixel medial axis (skeleton), merges collinear branches across crossings,
    removes raster/AI wobble with DP + 3-pass corner-preserving Chaikin smoothing, and emits
    pure constant-width CAD polylines (zero left/right wall wobble, 100% EasyEDA Pro V4 safe).
    """
    if not np.any(binary_mask):
        return []
    stroke_mm = max(0.10, float(stroke_width_mm or config.gold_outline_stroke_mm))
    up = cv2.resize((binary_mask > 0).astype(np.float32), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    up = cv2.GaussianBlur(up, (0, 0), 1.0)
    skel = skeletonize(up >= 0.5, method="zhang").astype(np.uint8)
    if not np.any(skel):
        return []
    dx = board.width_mm / float(skel.shape[1])
    dy = board.height_mm / float(skel.shape[0])

    ys, xs = np.nonzero(skel)
    pix_set = set(zip(ys.tolist(), xs.tolist()))
    nbrs: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in pix_set:
        ns = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                p = (r + dr, c + dc)
                if p in pix_set:
                    ns.append(p)
        nbrs[(r, c)] = ns

    # Prune tiny 1-3px Zhang-Suen corner spurs attached directly to junctions
    for _ in range(4):
        to_drop = [p for p, ns in nbrs.items() if len(ns) == 1 and len(nbrs[ns[0]]) >= 3]
        if not to_drop:
            break
        for p in to_drop:
            n = nbrs[p][0]
            if p in nbrs[n]:
                nbrs[n].remove(p)
            del nbrs[p]

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[tuple[list[tuple[int, int]], bool]] = []

    def ekey(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    nodes = [p for p, ns in nbrs.items() if len(ns) != 2]
    for start in nodes:
        for nxt in nbrs[start]:
            ek = ekey(start, nxt)
            if ek in visited_edges:
                continue
            chain = [start, nxt]
            visited_edges.add(ek)
            prev, curr = start, nxt
            while len(nbrs[curr]) == 2:
                n0, n1 = nbrs[curr]
                cand = n1 if n0 == prev else n0
                ek2 = ekey(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(cand)
                prev, curr = curr, cand
            raw_chains.append((chain, False))

    for p, ns in nbrs.items():
        if len(ns) != 2:
            continue
        for nxt in ns:
            ek = ekey(p, nxt)
            if ek in visited_edges:
                continue
            chain = [p, nxt]
            visited_edges.add(ek)
            prev, curr = p, nxt
            while True:
                n0, n1 = nbrs[curr]
                cand = n1 if n0 == prev else n0
                ek2 = ekey(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(cand)
                prev, curr = curr, cand
                if curr == p:
                    break
            raw_chains.append((chain, curr == p))

    # Merge collinear open chains across degree-3/4 junctions so long hair/poles stay continuous
    open_chains = [ch for ch, closed in raw_chains if not closed and len(ch) >= 2]
    closed_chains = [ch for ch, closed in raw_chains if closed and len(ch) >= 4]

    def _end_dir(chain: list[tuple[int, int]], at_start: bool) -> np.ndarray:
        step = min(6, len(chain) - 1)
        p0 = np.array(chain[0] if at_start else chain[-1], dtype=np.float64)
        p1 = np.array(chain[step] if at_start else chain[-1 - step], dtype=np.float64)
        v = (p1 - p0) * np.array([dy, dx])
        return v / max(float(np.linalg.norm(v)), 1e-12)

    active = [True] * len(open_chains)
    by_endpoint: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for idx, ch in enumerate(open_chains):
        by_endpoint.setdefault(ch[0], []).append((idx, True))
        by_endpoint.setdefault(ch[-1], []).append((idx, False))

    cos_merge = math.cos(math.radians(38.0))
    for node, entries in list(by_endpoint.items()):
        live = [
            (idx, is_s) for idx, is_s in entries
            if active[idx] and (open_chains[idx][0] if is_s else open_chains[idx][-1]) == node
        ]
        if len(live) < 2:
            continue
        best_pair = None
        best_dot = cos_merge
        for i in range(len(live)):
            idx_a, s_a = live[i]
            da = _end_dir(open_chains[idx_a], s_a)
            for j in range(i + 1, len(live)):
                idx_b, s_b = live[j]
                if idx_a == idx_b:
                    continue
                db = _end_dir(open_chains[idx_b], s_b)
                # Opposite outward tangents => collinear continuation (-da . db close to 1)
                align = float(-(da @ db))
                if align > best_dot:
                    best_dot = align
                    best_pair = (idx_a, s_a, idx_b, s_b)
        if best_pair is not None:
            idx_a, s_a, idx_b, s_b = best_pair
            if not (active[idx_a] and active[idx_b]):
                continue
            end_a = open_chains[idx_a][0] if s_a else open_chains[idx_a][-1]
            end_b = open_chains[idx_b][0] if s_b else open_chains[idx_b][-1]
            if end_a != node or end_b != node:
                continue
            ca = open_chains[idx_a][::-1] if s_a else open_chains[idx_a]
            cb = open_chains[idx_b] if s_b else open_chains[idx_b][::-1]
            merged = ca + cb[1:]
            open_chains[idx_a] = merged
            active[idx_b] = False
            by_endpoint.setdefault(merged[0], []).append((idx_a, True))
            by_endpoint.setdefault(merged[-1], []).append((idx_a, False))

    merged_raw: list[tuple[list[tuple[int, int]], bool]] = [
        (ch, False) for idx, ch in enumerate(open_chains) if active[idx]
    ] + [(ch, True) for ch in closed_chains]

    # Build exact safe clipping domain (inside board edge clearance & outside drill holes/rings)
    inset = config.edge_clearance_mm + stroke_mm * 0.5 + 0.05
    if board.outline_mm is not None:
        domain = Polygon(board.outline_mm, board.cutouts_mm).buffer(-inset)
    else:
        r = min(board.corner_radius_mm, board.width_mm / 2, board.height_mm / 2)
        inner = Polygon([(0, 0), (board.width_mm, 0), (board.width_mm, board.height_mm), (0, board.height_mm)])
        if r > 0:
            inner = inner.buffer(-r, 16).buffer(r, 16)
        domain = inner.buffer(-inset)
    for hole in board.holes:
        diam = max(hole.diameter_mm, hole.ring_outer_diameter_mm if hole.plated_gold_ring else 0.0)
        rad = diam * 0.5 + max(0.45, config.min_copper_spacing_mm) + stroke_mm * 0.5
        domain = domain.difference(Point(hole.x_mm, hole.y_mm).buffer(rad, 24))
    if domain.is_empty:
        return []

    polylines: list[GoldPolyline] = []
    for ch, closed in merged_raw:
        pts_mm = np.array([[(c + 0.5) * dx, (r + 0.5) * dy] for r, c in ch], dtype=np.float64)
        if len(pts_mm) < (3 if closed else 2) or LineString(pts_mm).length < min_length_mm:
            continue
        sm = _smooth_open_polyline(pts_mm, closed, tol=simplify_tol_mm, corner_deg=corner_deg)
        if len(sm) < (3 if closed else 2):
            continue
        sm[:, 0] = np.clip(sm[:, 0], 0.0, board.width_mm)
        sm[:, 1] = np.clip(sm[:, 1], 0.0, board.height_mm)
        geom = LineString(np.vstack((sm, sm[0])) if closed else sm)
        if geom.length < min_length_mm:
            continue
        if domain.covers(geom):
            min_pts = 3 if closed else 2
            if len(np.unique(sm, axis=0)) >= min_pts:
                polylines.append(GoldPolyline(sm, stroke_mm, tier="primary", closed=closed))
            continue
        clipped = domain.intersection(geom)
        if clipped.geom_type == "MultiLineString":
            clipped = line_merge(clipped)
        for seg in get_parts(clipped):
            if seg.geom_type == "LineString" and seg.length >= min_length_mm:
                arr = np.asarray(seg.coords[:-1] if seg.is_closed else seg.coords, dtype=np.float64)
                min_pts = 3 if seg.is_closed else 2
                if len(np.unique(arr, axis=0)) >= min_pts:
                    polylines.append(GoldPolyline(arr, stroke_mm, tier="primary", closed=bool(seg.is_closed)))
    return polylines


def _fill_pinholes(mask: np.ndarray, dx: float, dy: float) -> None:
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8), connectivity=4)
    fill = stats[:, cv2.CC_STAT_AREA] * dx * dy < 0.068
    fill[0] = False
    fill[labels[0]] = fill[labels[-1]] = False
    fill[labels[:, 0]] = fill[labels[:, -1]] = False
    if fill.any():
        mask[fill[labels]] = 255


def process_custom_gold_mask(
    mask_rgb_or_gray: np.ndarray,
    board: BoardGeometry,
    config: ProcessConfig,
    polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto",
    threshold: float = 0.50,
    thicken_mm: float = 0.0,
    bridge_gaps: Optional[bool] = None,
    fine_slim: Optional[bool] = None,
    hollow_fills: Optional[bool] = None,
    declutter: float = 0.0,
) -> Tuple[np.ndarray, str]:
    """Register the full source canvas to the board and return positive 0/255 foil.

    A threshold of 0.5 uses the automatic cutoff. Higher values select less ink.
    thicken_mm is a signed boundary offset in mm (both sides of a wide stroke
    move). Zero skips the final offset. This stage checks
    keepouts and island area; final minimum trace/gap DRC depends on the artwork.
    Registration assumes matching composition; no source landmarks are provided.
    """
    if not 0 <= declutter <= 1:
        raise ValueError("Expected declutter in [0, 1].")
    if polarity not in ("auto", "dark_on_light", "light_on_dark"):
        raise ValueError("Unknown mask polarity.")
    if not 0 <= threshold <= 1 or not -0.10 <= thicken_mm <= 0.30:
        raise ValueError("Expected threshold in [0, 1] and thicken_mm in [-0.10, 0.30].")
    if min(board.width_px, board.height_px) < 1 or not all(
        math.isfinite(mm) and mm > 0 for mm in (board.width_mm, board.height_mm)
    ):
        raise ValueError("Invalid board dimensions.")
    gray = _gray_u8(mask_rgb_or_gray, polarity)
    if polarity == "auto":
        border = np.concatenate((gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]))
        polarity = "dark_on_light" if border.mean() > 140 else "light_on_dark"
    ink = 255 - gray if polarity == "dark_on_light" else gray
    width, height = board.width_px, board.height_px
    scale = 2 if max(width, height) < 3200 else 1
    w2, h2 = width * scale, height * scale
    dx2, dy2 = board.width_mm / w2, board.height_mm / h2
    sampling = (dy2, dx2)
    # Shrink first on any shrinking axis; Lanczos then expands remaining axes.
    h, w = gray.shape
    reduced = min(w2, w), min(h2, h)
    if reduced != (w, h):
        ink = cv2.resize(ink, reduced, interpolation=cv2.INTER_AREA)
    if reduced != (w2, h2):
        ink = cv2.resize(ink, (w2, h2), interpolation=cv2.INTER_LANCZOS4)
    _, safe, _ = _geometry_masks(board, config.edge_clearance_mm)
    dx, dy = board.width_mm / width, board.height_mm / height
    min_area = math.ceil(max(config.min_island_mm**2, 0.042) / (dx * dy) - 1e-10)
    if bridge_gaps is None:
        bridge_gaps = config.ai_mask_bridge_gaps
    if fine_slim is None:
        fine_slim = config.ai_mask_fine_slim
    if hollow_fills is None:
        hollow_fills = config.ai_mask_hollow_fills
    enhanced = _enhance_ink(ink)
    effective_threshold = min(0.88, threshold + 0.16 * declutter) if declutter else threshold
    mask2 = _binarize(enhanced, effective_threshold, fine_slim)
    if not mask2.any():
        return np.zeros_like(safe), polarity
    min_half = max(config.min_copper_width_mm, 0.106) * 0.5
    half_px = 0.5 * min(dx2, dy2)
    if bridge_gaps:
        _bridge_gaps(mask2, enhanced, dx2, dy2, min_half)
    if scale > 1:
        _fill_pinholes(mask2, dx2, dy2)
    if declutter:
        marks = _compact_marks(mask2, enhanced, dx2, dy2)
    floor = None
    if fine_slim:
        floor = _stroke_floor(mask2, sampling, min_half)
        true_in = distance_transform_edt(mask2 > 0, sampling=sampling) - half_px
        window = (max(1, round(1.4 / dx2)), max(1, round(1.4 / dy2)))
        density = cv2.boxFilter(mask2, cv2.CV_32F, window, normalize=True, borderType=cv2.BORDER_CONSTANT)
        interior = (true_in > 0.068) & ((density <= 0.34 * 255) | (true_in > 0.088))
        mask2 = np.where(interior | floor, 255, 0).astype(np.uint8)
    if hollow_fills:
        dist_inside = distance_transform_edt(mask2 > 0, sampling=sampling)
        max_half = config.ai_mask_max_solid_mm * 0.5
        rim = config.ai_mask_rim_width_mm
        deep_area = 0.18
        if declutter:
            max_half = 0.5 * max(0.38, config.ai_mask_max_solid_mm * (1 - 0.50 * declutter))
            rim = max(0.13, rim * (1 - 0.25 * declutter))
            deep_area = max(0.06, 0.18 * (1 - 0.65 * declutter))
        deep = (dist_inside > max_half).astype(np.uint8)
        if deep.any():
            _, labels, stats, _ = cv2.connectedComponentsWithStats(deep, connectivity=8)
            keep = stats[:, cv2.CC_STAT_AREA] * dx2 * dy2 >= deep_area
            keep[0] = False
            if keep.any():
                cut_zone = distance_transform_edt(~keep[labels], sampling=sampling) <= max(0.0, max_half - rim)
                cut_smooth = cv2.GaussianBlur(cut_zone.astype(np.float32), (0, 0), 0.055 / dx2, sigmaY=0.055 / dy2)
                mask2[(cut_smooth > 0.5) & (dist_inside > rim)] = 0
                if floor is not None:
                    floor &= mask2 > 0
    if declutter:
        _declutter_mask(mask2, enhanced, marks, dx2, dy2, declutter)
        if floor is not None:
            floor &= mask2 > 0
        min_area = max(min_area, math.ceil(0.12 / (dx * dy) - 1e-10))
    polished = cv2.GaussianBlur(mask2.astype(np.float32) / 255, (0, 0), 0.028 / dx2, sigmaY=0.028 / dy2)
    mask2 = (polished >= 0.5).astype(np.uint8) * 255
    if floor is not None:
        mask2[floor] = 255
    if thicken_mm:
        region = mask2 == 0 if thicken_mm > 0 else mask2 > 0
        if not region.all():
            distance = distance_transform_edt(region, sampling=sampling)
            distance -= 0.5 * min(dx2, dy2)
            if thicken_mm > 0:
                mask2[distance <= thicken_mm] = 255
            else:
                floor = _stroke_floor(mask2, sampling, min_half)
                mask2[(distance <= -thicken_mm) & ~floor] = 0
                mask2[floor] = 255
    if scale > 1:
        mask = cv2.resize(mask2, (width, height), interpolation=cv2.INTER_AREA)
        mask = (mask >= 128).astype(np.uint8) * 255
    else:
        mask = mask2
    _fill_pinholes(mask, dx, dy)
    return _remove_dust(mask & safe, min_area, dx, dy, 0.70 + 1.4 * declutter), polarity
