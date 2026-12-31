from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from threading import Lock, RLock
from typing import Any, BinaryIO, Callable, Dict, Literal, Optional
import binascii
import hashlib
import json
import logging
import os
import re
import uuid

import cv2
import numpy as np
from fastapi import Body, Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image
from pydantic import BaseModel, Field, TypeAdapter

logger = logging.getLogger("pcb_art.server")

from . import bridge
from .ink_reuse import router as reuse_router
from .studio_project import dump_project, load_project, validate_artwork
from .outline_import import parse_outline, outline_size
from .selection import select_region
from .shape_fit import EditFrame, artwork_frame, fit_artwork, project_line_edits, should_fit_shape
from .ai_extractor import AI_PROMPTS
from .proof import render_materials, render_specs
from .print_ink import proof_underlay
from .vector_image import EasyEDAImageSpec, generate_local_lineart
from .region_polish import (
    CombineOp,
    HotReloadWatch,
    RegionAction,
    RegionOverride,
    SelectMode,
    apply_brush_strokes,
    apply_region_overrides_and_polish,
    combine_selection_masks,
    new_region_id,
    poll_external_lineart,
    prepare_external_lineart,
    render_selection_overlay_png,
    select_region_mask,
)
from .standalone_lineart import (
    ALL_LINEART_ENGINES,
    LineartEngine,
    extract_builtin_local_lineart,
    extract_standalone_lineart,
    load_engine_pref,
    load_hf_token,
    save_engine_pref,
    save_hf_token,
    standalone_status,
    import_external_lineart_and_align,
    load_selected_provider,
    normalize_provider,
    provider_status,
    save_provider_config,
)
from .epro_export import export_epro_bytes, validate_epro_bytes
from .gerber_export import export_gerber_zip, export_svg_and_png_zip, validate_gerber_zip
from .models import (
    BackSideMode,
    BoardShapeMode,
    CraftMode,
    FrameStyle,
    HalftoneMode,
    HolePreset,
    InkZones,
    MaskColor,
    PRESET_OVERRIDES,
    ProcessConfig,
    SilkColor,
    StylePreset,
    SurfaceFinish,
)
from .pipeline import (
    FINISH_PALETTES,
    MASK_PALETTES,
    SILK_PALETTES,
    PipelineOutput,
    _back_source,
    _fit_back_rgb,
    _position_back_layers,
    analyze_and_recommend,
    apply_preset_to_config,
    decode_image_bytes,
    decode_rgba_bytes,
    decode_shape_mask,
    encode_png_bytes,
    ink_guard_args,
    process_artwork,
    render_layer_view,
    render_pcb_preview,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT_DIR / "web"

app = FastAPI(title="GoldTrace Studio — PCB Art Generator", version="4.14.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])
app.include_router(bridge.router)
app.include_router(reuse_router)


def _plugin_mode() -> str:
    return os.environ.get("GOLDTRACE_PLUGIN_MODE", "").strip().lower()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"service": "goldtrace-local", "version": app.version}


@dataclass
class SessionState:
    session_id: str
    filename: str
    rgb: np.ndarray
    config: ProcessConfig
    output: PipelineOutput
    revision: int = 1
    back_rgb: Optional[np.ndarray] = None
    back_filename: Optional[str] = None
    top_gold_mask_raw: Optional[np.ndarray] = None
    top_gold_mask_name: Optional[str] = None
    bottom_gold_mask_raw: Optional[np.ndarray] = None
    bottom_gold_mask_name: Optional[str] = None
    top_local_lineart: bool = False
    bottom_local_lineart: bool = False
    top_edits: Optional[np.ndarray] = None
    bottom_edits: Optional[np.ndarray] = None
    top_edit_frame: Optional[EditFrame] = None
    bottom_edit_frame: Optional[EditFrame] = None
    top_region_overrides: tuple[RegionOverride, ...] = ()
    bottom_region_overrides: tuple[RegionOverride, ...] = ()
    top_selection_mask: Optional[np.ndarray] = None
    bottom_selection_mask: Optional[np.ndarray] = None
    top_selection_undo: list[Optional[np.ndarray]] = field(default_factory=list)
    bottom_selection_undo: list[Optional[np.ndarray]] = field(default_factory=list)
    top_hotreload: Optional[HotReloadWatch] = None
    bottom_hotreload: Optional[HotReloadWatch] = None
    top_color_art: Optional[np.ndarray] = None
    bottom_color_art: Optional[np.ndarray] = None
    top_material_art: Optional[np.ndarray] = None
    bottom_material_art: Optional[np.ndarray] = None
    source_alpha: Optional[np.ndarray] = None
    custom_shape_mask: Optional[np.ndarray] = None
    custom_shape_name: Optional[str] = None
    top_silk_fill_mask_raw: Optional[np.ndarray] = None
    bottom_silk_fill_mask_raw: Optional[np.ndarray] = None
    top_spot_gold_mask_raw: Optional[np.ndarray] = None
    bottom_spot_gold_mask_raw: Optional[np.ndarray] = None
    codex_source: bool = False

    def __post_init__(self) -> None:
        # Dataclass fields are the portable project schema. These frames are
        # derived per preview, so copies and restored projects start uncached.
        self._pin_frames: dict[str, Optional[EditFrame]] = {}
        # Like the pin frames, derived bytes belong to this exact snapshot.
        # A dataclasses.replace edit gets fresh caches, even for the same ID.
        self._artifacts: OrderedDict[tuple, bytes] = OrderedDict()
        self._building: dict[tuple, Future[bytes]] = {}
        self._artifact_lock = Lock()
        self._selection_lock = Lock()
        self._export_lock = Lock()
        self._export_cache: dict[tuple, PipelineOutput] = {}
        self._export_inflight: dict[tuple, Future[PipelineOutput]] = {}


MAX_SESSIONS = 6  # Keep one independent editing session for each of the six demo views.
_MAX_UPLOAD_BYTES = 48 * 1024 * 1024
_MAX_B64_CHARS = 64 * 1024 * 1024
_MAX_IMAGE_DIM = 16_384
_MAX_IMAGE_PIXELS = 32_000_000
_MAX_REGIONS = 64
SESSIONS: "OrderedDict[str, SessionState]" = OrderedDict()
_SESSIONS_LOCK = RLock()
_CACHE_LOCK = Lock()
_LINK_LOCK = Lock()
_ARTIFACT_BYTES = 32 * 1024 * 1024
_ARTIFACT_LIMIT = 12
_SESSION_POLISH_CACHE: "OrderedDict[tuple, Optional[np.ndarray]]" = OrderedDict()
_SESSION_PREVIEW_CACHE: "OrderedDict[str, tuple[tuple, PipelineOutput]]" = OrderedDict()
_STATELESS_CLOUD_PROVIDERS = frozenset({"modelscope", "nvidia_nim", "gemini", "openai_compat"})


def _arr_sig(arr: Optional[np.ndarray]) -> Optional[tuple]:
    """Content digest for numpy arrays (safe against recycled memory addresses)."""
    if arr is None:
        return None
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(arr).view(np.uint8))
    return (arr.shape, str(arr.dtype), h.hexdigest())


_THUMBNAIL_NAME_RE = re.compile(
    r"(?:^|[_\-.])(square\d+|thumb(?:nail)?|small|preview|c_\d+x\d+)(?:[_\-.]|$)",
    re.IGNORECASE,
)
_LOW_RES_SHORT_SIDE = 500
_LOW_RES_LONG_SIDE = 720


def _upload_resolution_warning(items: list[tuple[str, np.ndarray, str]]) -> str:
    msgs: list[str] = []
    for label, rgb, filename in items:
        h, w = rgb.shape[:2]
        short_side, long_side = min(h, w), max(h, w)
        is_thumb = bool(_THUMBNAIL_NAME_RE.search(Path(filename).stem))
        if short_side < _LOW_RES_SHORT_SIDE or long_side < _LOW_RES_LONG_SIDE or (is_thumb and long_side <= 600):
            if is_thumb or (w == h and long_side <= 400):
                msgs.append(
                    f"{label}「{filename}」仅 {w}×{h} px，疑似网站裁切缩略图（如 Pixiv 的 _square1200），"
                    "请点开原图保存后重新上传以获得完整画幅与高清画质。"
                )
            else:
                msgs.append(
                    f"{label}「{filename}」分辨率偏低（{w}×{h} px），建议上传短边 ≥ 600 px 的高清原图以获得清晰彩印与精细金线。"
                )
    return " ".join(msgs)


def _safe_filename(name: Optional[str], fallback: str = "artwork.png") -> str:
    base = (name or "").replace("\\", "/").split("/")[-1]
    base = re.sub(r"[\x00-\x1f:*?\"<>|]+", "_", base).strip(" .")
    return base[:180] or fallback


def _read_bounded_upload(upload: UploadFile, max_bytes: int = _MAX_UPLOAD_BYTES) -> tuple[bytes, str]:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = upload.file.read(min(1024 * 1024, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(413, f"文件不能超过 {max_bytes // (1024 * 1024)} MiB。")
        chunks.append(chunk)
    return b"".join(chunks), _safe_filename(upload.filename)


def _decode_image_bounded(raw: bytes, *, keep_alpha: bool = False) -> tuple[np.ndarray, Optional[np.ndarray]]:
    if not raw:
        raise HTTPException(400, "图片文件为空。")
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(413, "单张图片不能超过 48 MiB。")
    try:
        with Image.open(BytesIO(raw)) as im:
            if max(im.size) > _MAX_IMAGE_DIM or im.width * im.height > _MAX_IMAGE_PIXELS:
                raise HTTPException(413, "请将图片缩至长边不超过 16384 像素、总像素不超过 3200 万。")
            if min(im.size) < 1:
                raise HTTPException(422, "图片尺寸无效。")
        if keep_alpha:
            return _decode_front(raw)
        return decode_rgba_bytes(raw)
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "图片解码体积过大，请缩小分辨率后重试。") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "无法读取图片，请上传有效的 PNG、JPEG、WebP 或 BMP。") from exc


def _validate_local_file_path(raw_path: str, label: str = "文件") -> Path:
    text = (raw_path or "").strip()
    if not text:
        raise HTTPException(400, f"{label}路径为空。")
    if text.startswith("\\\\") or text.startswith("//"):
        raise HTTPException(403, f"安全限制：不允许读取网络共享（UNC）{label}路径。")
    path = Path(text)
    if not path.is_absolute():
        raise HTTPException(400, f"{label}必须使用绝对路径。")
    if path.is_symlink():
        raise HTTPException(403, f"安全限制：不允许读取符号链接{label}。")
    resolved = path.resolve()
    if str(resolved).startswith("\\\\") or str(resolved).startswith("//"):
        raise HTTPException(403, f"安全限制：不允许读取网络共享（UNC）{label}路径。")
    if not resolved.is_file():
        raise HTTPException(400, f"找不到{label}：{resolved}")
    if resolved.stat().st_size > _MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{label}不能超过 48 MiB。")
    return resolved


def _overrides_sig(overrides: tuple[RegionOverride, ...] | list[RegionOverride]) -> tuple:
    return tuple((ov.id, ov.enabled, ov.action, _arr_sig(ov.mask)) for ov in overrides)


def _cached_polish(
    raw_mask: Optional[np.ndarray],
    rgb: Optional[np.ndarray],
    overrides: tuple[RegionOverride, ...] | list[RegionOverride],
    *,
    speckle_cleanup_px: int,
    edge_smooth: int,
) -> Optional[np.ndarray]:
    if raw_mask is None and not any(ov.enabled for ov in overrides):
        return None
    key = (_arr_sig(raw_mask), _arr_sig(rgb), speckle_cleanup_px, edge_smooth, _overrides_sig(overrides))
    with _CACHE_LOCK:
        if key in _SESSION_POLISH_CACHE:
            _SESSION_POLISH_CACHE.move_to_end(key)
            return _SESSION_POLISH_CACHE[key]
    res = apply_region_overrides_and_polish(
        raw_mask, rgb, list(overrides),
        speckle_cleanup_px=speckle_cleanup_px, edge_smooth=edge_smooth,
    )
    with _CACHE_LOCK:
        _SESSION_POLISH_CACHE[key] = res
        while len(_SESSION_POLISH_CACHE) > 24:
            _SESSION_POLISH_CACHE.popitem(last=False)
    return res


def _preview_geometry_key(state: SessionState, cfg: ProcessConfig) -> tuple:
    """Key covering everything that changes layer geometry/masks.
    Pure appearance changes (mask/silk colors preserving polarity) reuse cached layers;
    surface_finish is included so ENIG<->HASL<->OSP always invalidates preview cache."""
    from .pipeline import _should_invert_silk_tone
    dump = cfg.model_dump(exclude={"mask_color", "silk_color", "back_mask_color", "back_silk_color", "surface_finish"})
    eff_back = cfg.craft_mode if cfg.back_craft_mode == "same" else CraftMode(cfg.back_craft_mode)
    back_mask = cfg.back_mask_color if cfg.back_craft_mode != "same" else cfg.mask_color
    back_silk = cfg.back_silk_color if cfg.back_craft_mode != "same" else cfg.silk_color
    return (
        _arr_sig(state.rgb), _arr_sig(state.back_rgb), _arr_sig(state.source_alpha),
        _arr_sig(state.custom_shape_mask),
        _arr_sig(state.top_gold_mask_raw), _arr_sig(state.bottom_gold_mask_raw),
        _arr_sig(state.top_silk_fill_mask_raw), _arr_sig(state.bottom_silk_fill_mask_raw),
        _arr_sig(state.top_spot_gold_mask_raw), _arr_sig(state.bottom_spot_gold_mask_raw),
        state.top_local_lineart, state.bottom_local_lineart,
        _arr_sig(state.top_edits), _arr_sig(state.bottom_edits),
        _arr_sig(state.top_color_art), _arr_sig(state.bottom_color_art),
        _arr_sig(state.top_material_art), _arr_sig(state.bottom_material_art),
        _overrides_sig(state.top_region_overrides), _overrides_sig(state.bottom_region_overrides),
        cfg.mask_color == MaskColor.WHITE,
        back_mask == MaskColor.WHITE,
        _should_invert_silk_tone(cfg.mask_color, cfg.silk_color),
        _should_invert_silk_tone(back_mask, back_silk),
        cfg.color_print_only(bottom=False),
        cfg.color_print_only(bottom=True),
        cfg.surface_finish.value,
        eff_back.value,
        repr(sorted(dump.items())),
    )


def _artifact(state: SessionState, options: tuple, build: Callable[[], bytes]) -> bytes:
    """Coalesce identical requests, while allowing the two faces to render independently."""
    revision = state.revision
    key = (revision, *options)

    def require_current() -> None:
        with _SESSIONS_LOCK:
            if SESSIONS.get(state.session_id) is not state or state.revision != revision:
                raise HTTPException(409, "工程已变更，请刷新后重试。")

    with state._artifact_lock:
        require_current()
        ready = state._artifacts.get(key)
        if ready is not None:
            state._artifacts.move_to_end(key)
            return ready
        if key in state._building:
            task = state._building[key]
            owner = False
        else:
            task = Future()
            state._building[key] = task
            owner = True
    if not owner:
        result = task.result()
        require_current()
        return result

    try:
        data = build()
        with state._artifact_lock:
            require_current()
            if len(data) <= _ARTIFACT_BYTES:
                state._artifacts[key] = data
                while (len(state._artifacts) > _ARTIFACT_LIMIT
                       or sum(map(len, state._artifacts.values())) > _ARTIFACT_BYTES):
                    state._artifacts.popitem(last=False)
        task.set_result(data)
        return data
    except BaseException as exc:
        # Wake any callers waiting for this job. A failed job is never cached.
        task.set_exception(exc)
        raise
    finally:
        with state._artifact_lock:
            state._building.pop(key, None)


def _get_export_output(state: SessionState, cfg: ProcessConfig) -> PipelineOutput:
    """Coalesce and cache full-resolution export pipeline output per session snapshot."""
    cfg_sig = hashlib.blake2b(cfg.model_dump_json().encode("utf-8"), digest_size=16).hexdigest()
    key = (state.revision, cfg_sig)
    with state._export_lock:
        cached = state._export_cache.get(key)
        if cached is not None:
            return cached
        inflight = state._export_inflight.get(key)
        if inflight is None:
            inflight = Future()
            state._export_inflight[key] = inflight
            owner = True
        else:
            owner = False
    if not owner:
        return inflight.result()
    try:
        out = _run_session(state, cfg, mode="export")
        with state._export_lock:
            state._export_cache[key] = out
            if len(state._export_cache) > 4:
                oldest = next(iter(state._export_cache))
                state._export_cache.pop(oldest, None)
        inflight.set_result(out)
        return out
    except BaseException as exc:
        inflight.set_exception(exc)
        raise
    finally:
        with state._export_lock:
            state._export_inflight.pop(key, None)


def _etag_response(data: bytes, media_type: str, request: Request, *, extra_headers: Optional[dict[str, str]] = None) -> Response:
    etag = f'"{hashlib.blake2b(data, digest_size=12).hexdigest()}"'
    headers = {"ETag": etag, "Cache-Control": "no-cache"}
    if extra_headers:
        headers.update(extra_headers)
    inm = request.headers.get("if-none-match", "")
    if inm and any(tok.strip() in (etag, "*") for tok in inm.split(",")):
        return Response(status_code=304, headers=headers)
    return Response(content=data, media_type=media_type, headers=headers)


def _restore_link(session_id: str) -> bool:
    """Reopen an explicit local snapshot. Ordinary uploads stay in memory only."""
    with _SESSIONS_LOCK:
        if session_id in SESSIONS:
            return False
    if not re.fullmatch(r"[a-f0-9]{16}", session_id):
        return False
    root = os.environ.get("GOLDTRACE_LINKS_DIR")
    if not root:
        if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
            root = str(Path(os.environ["LOCALAPPDATA"]) / "GoldTrace" / "links")
        elif os.uname().sysname == "Darwin" if hasattr(os, "uname") else False:
            root = str(Path.home() / "Library/Application Support/GoldTrace/links")
        else:
            xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local/share")
            root = str(Path(xdg) / "GoldTrace" / "links")
    if not root:
        return False
    snapshot = Path(root) / f"{session_id}.gtpcb"
    if not snapshot.is_file() or snapshot.is_symlink():
        return False
    with _LINK_LOCK:
        with _SESSIONS_LOCK:
            if session_id in SESSIONS:
                return False
        try:
            with snapshot.open("rb") as source:
                data = source.read(128 * 1024 * 1024 + 1)
        except OSError as exc:
            raise HTTPException(422, "无法读取本机链接存档，请打开保存的工程。") from exc
        _open_project_bytes(data, linked_session=session_id)
        return True


class LocalLoadRequest(BaseModel):
    front_path: str
    single_image: bool = False
    front_gold_path: Optional[str] = None
    back_path: Optional[str] = None
    back_gold_path: Optional[str] = None
    top_local_lineart: bool = False
    bottom_local_lineart: bool = False
    front_silk_mask_path: Optional[str] = None
    back_silk_mask_path: Optional[str] = None
    config: Optional[ProcessConfig] = None
    shape_mask_path: Optional[str] = None
    config_overrides: Optional[dict[str, object]] = None


def _safe_project_name(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned[:40] or "GoldTrace_Art"


def _put_session(state: SessionState) -> None:
    evicted: list[str] = []
    with _SESSIONS_LOCK:
        SESSIONS[state.session_id] = state
        SESSIONS.move_to_end(state.session_id)
        while len(SESSIONS) > MAX_SESSIONS:
            old_sid, _ = SESSIONS.popitem(last=False)
            evicted.append(old_sid)
    if evicted:
        with _CACHE_LOCK:
            for old_sid in evicted:
                _SESSION_PREVIEW_CACHE.pop(old_sid, None)


def _get_session(session_id: str) -> SessionState:
    with _SESSIONS_LOCK:
        state = SESSIONS.get(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found. Please re-upload the image.")
        SESSIONS.move_to_end(session_id)
        return state


def _editable_face(session_id: str, side: str) -> SessionState:
    state = _get_session(session_id)
    if side == "bottom" and state.config.back_mode == BackSideMode.SINGLE_IMAGE:
        raise HTTPException(422, "单图模式的背面跟随正面。请编辑正面，或先切换到双图模式。")
    return state


def _decode_front(data: bytes) -> tuple[np.ndarray, Optional[np.ndarray]]:
    try:
        return decode_rgba_bytes(data)
    except (OSError, ValueError):
        return decode_image_bytes(data), None


def _art_key(cfg: ProcessConfig, side: str) -> str:
    craft = cfg.craft_mode
    if side == "bottom" and cfg.back_craft_mode != "same":
        craft = CraftMode(cfg.back_craft_mode)
    return side + ("_color_art" if craft == CraftMode.COLOR_SILK_ENIG else "_material_art")


def _run_session(state: SessionState, cfg: ProcessConfig, mode: Literal["preview", "export"] = "preview") -> PipelineOutput:
    # A stale export request must never re-enable a parked rear image.
    if mode == "export" and state.config.back_mode == BackSideMode.SINGLE_IMAGE:
        cfg = cfg.model_copy(update={"back_mode": BackSideMode.SINGLE_IMAGE})
    if mode == "preview":
        pkey = _preview_geometry_key(state, cfg)
        with _CACHE_LOCK:
            cached = _SESSION_PREVIEW_CACHE.get(state.session_id)
            if cached is not None and cached[0] == pkey:
                _SESSION_PREVIEW_CACHE.move_to_end(state.session_id)
                prev_out = cached[1]
                return replace(prev_out, config=cfg, elapsed_ms=2.0)

    eff_top_mask = _cached_polish(
        state.top_gold_mask_raw, state.rgb, state.top_region_overrides,
        speckle_cleanup_px=cfg.speckle_cleanup_px, edge_smooth=cfg.edge_smooth,
    )
    eff_bot_mask = _cached_polish(
        state.bottom_gold_mask_raw, state.back_rgb, state.bottom_region_overrides,
        speckle_cleanup_px=cfg.speckle_cleanup_px, edge_smooth=cfg.edge_smooth,
    )
    out = process_artwork(
        state.rgb,
        cfg,
        mode=mode,
        back_rgb=state.back_rgb,
        top_gold_mask_raw=eff_top_mask,
        bottom_gold_mask_raw=eff_bot_mask,
        source_alpha=state.source_alpha,
        custom_shape_mask=state.custom_shape_mask,
        top_silk_fill_mask=state.top_silk_fill_mask_raw,
        bottom_silk_fill_mask=state.bottom_silk_fill_mask_raw,
        top_spot_gold_mask=state.top_spot_gold_mask_raw,
        bottom_spot_gold_mask=state.bottom_spot_gold_mask_raw,
        top_local_lineart=state.top_local_lineart,
        bottom_local_lineart=state.bottom_local_lineart,
        top_edits=state.top_edits,
        bottom_edits=state.bottom_edits,
        top_edit_frame=state.top_edit_frame,
        bottom_edit_frame=state.bottom_edit_frame,
        top_artwork=getattr(state, _art_key(cfg, "top")),
        bottom_artwork=getattr(state, _art_key(cfg, "bottom")),
    )
    if mode == "preview":
        with _CACHE_LOCK:
            _SESSION_PREVIEW_CACHE[state.session_id] = (_preview_geometry_key(state, cfg), out)
            while len(_SESSION_PREVIEW_CACHE) > MAX_SESSIONS + 2:
                _SESSION_PREVIEW_CACHE.popitem(last=False)
    return out


def _silk_lineart(state: SessionState, side: str) -> bool:
    config = state.output.config
    independent = side == "bottom" and config.back_craft_mode != "same"
    craft = CraftMode(config.back_craft_mode) if independent else config.craft_mode
    mask = config.back_mask_color if independent else config.mask_color
    return craft == CraftMode.MASK_SILK_ONLY or (
        craft == CraftMode.MASK_SILK_ENIG and config.subtractive_style == "regions"
        and mask == MaskColor.WHITE and bool(state.output.layers.native_images.get(4 if side == "bottom" else 3))
    )


def _proof_specs(state: SessionState, side: str) -> list[EasyEDAImageSpec]:
    layers = state.output.layers.native_images
    primary = state.output.layers.lineart_specs
    if side in primary:
        return [primary[side]] if primary[side] is not None else []
    order = (5, 3) if side == "top" else (6, 4)
    if _silk_lineart(state, side):
        order = order[::-1]
    for layer_id in order:
        specs = layers.get(layer_id)
        if specs:
            return specs if isinstance(specs, list) else [specs]
    return []


def _pin_frame(state: SessionState, side: str) -> Optional[EditFrame]:
    """Expose only faces with independently adjustable gold lines over color."""
    out = state.output
    cfg = out.config
    if (cfg.vector_engine != "native_image" or cfg.surface_finish != SurfaceFinish.ENIG
            or getattr(cfg, f"{side}_color_line_mode") != "registered"
            or getattr(state, f"{side}_gold_mask_raw") is None
            or getattr(out.layers, f"{side}_color_silk_rgba") is None):
        return None
    if side == "bottom" and (out.mirrored_back or state.back_rgb is None):
        return None
    if side not in state._pin_frames:
        state._pin_frames[side] = _edit_frame(state, side)
    return state._pin_frames[side]


def _session_summary(state: SessionState) -> Dict[str, object]:
    summary = _session_summary_payload(state)
    notice = getattr(state, "lineart_notice", "")
    if notice:
        # Non-fatal: automatic ZeroGPU extraction failed and the standard preview was used.
        summary["lineart_notice"] = notice
        state.lineart_notice = ""
    upload_warning = getattr(state, "upload_warning", "")
    if upload_warning:
        summary["upload_warning"] = upload_warning
        state.upload_warning = ""
    return summary


def _session_summary_payload(state: SessionState) -> Dict[str, object]:
    out = state.output
    board = out.layers.board
    top_lines = out.layers.gold_polylines
    back_lines = out.layers.bottom_gold_polylines
    top_proof = _proof_specs(state, "top")
    bottom_proof = _proof_specs(state, "bottom")
    top_available = _ink_available(state, "top")
    vector = state.custom_shape_mask is not None and state.custom_shape_mask.dtype == np.float64
    digits = 5 if vector and state.config.board_shape == BoardShapeMode.CUSTOM_MASK else 2
    return {
        "session_id": state.session_id,
        "supports_ink_guard": True,
        "top_ink_available": top_available,
        "bottom_ink_available": top_available if out.mirrored_back else _ink_available(state, "bottom"),
        "top_ink_report": out.top_ink_report,
        "bottom_ink_report": out.bottom_ink_report,
        "codex_source": state.codex_source,
        "filename": state.filename,
        "top_local_lineart": state.top_local_lineart,
        "bottom_local_lineart": state.bottom_local_lineart,
        "has_top_edits": state.top_edits is not None,
        "has_bottom_edits": state.bottom_edits is not None,
        "has_top_artwork": state.top_color_art is not None or state.top_material_art is not None,
        "has_bottom_artwork": state.bottom_color_art is not None or state.bottom_material_art is not None,
        "top_artwork_frame": _pin_frame(state, "top") if top_proof else None,
        "bottom_artwork_frame": _pin_frame(state, "bottom") if bottom_proof else None,
        "has_top_proof": bool(top_proof),
        "has_bottom_proof": bool(bottom_proof),
        "top_silk_lineart": _silk_lineart(state, "top"),
        "bottom_silk_lineart": _silk_lineart(state, "bottom"),
        "top_curve_count": sum(len(spec.paths) for spec in top_proof),
        "bottom_curve_count": sum(len(spec.paths) for spec in bottom_proof),
        "has_top_color": out.layers.top_color_silk_rgba is not None,
        "has_bottom_color": out.layers.bottom_color_silk_rgba is not None,
        "back_filename": state.back_filename,
        "has_custom_back": state.back_rgb is not None,
        "mirrored_back": out.mirrored_back,
        "single_image": state.config.back_mode == BackSideMode.SINGLE_IMAGE,
        "has_top_gold_mask": state.top_gold_mask_raw is not None,
        "top_gold_mask_name": state.top_gold_mask_name,
        "top_mask_polarity": out.top_mask_polarity,
        "has_bottom_gold_mask": state.bottom_gold_mask_raw is not None,
        "bottom_gold_mask_name": state.bottom_gold_mask_name,
        "bottom_mask_polarity": out.bottom_mask_polarity,
        "has_custom_shape_mask": state.custom_shape_mask is not None,
        "has_vector_outline": vector,
        "custom_shape_name": state.custom_shape_name,
        "revision": state.revision,
        "top_region_overrides": [ov.to_summary() for ov in state.top_region_overrides],
        "bottom_region_overrides": [ov.to_summary() for ov in state.bottom_region_overrides],
        "has_top_selection": state.top_selection_mask is not None and bool(np.any(state.top_selection_mask > 127)),
        "has_bottom_selection": state.bottom_selection_mask is not None and bool(np.any(state.bottom_selection_mask > 127)),
        "top_selection_undo_count": len(state.top_selection_undo),
        "bottom_selection_undo_count": len(state.bottom_selection_undo),
        "top_hotreload_path": state.top_hotreload.path if state.top_hotreload else None,
        "bottom_hotreload_path": state.bottom_hotreload.path if state.bottom_hotreload else None,
        "image_width": int(state.rgb.shape[1]),
        "image_height": int(state.rgb.shape[0]),
        "work_width": int(board.width_px),
        "work_height": int(board.height_px),
        "board": {
            "width_mm": round(board.width_mm, digits),
            "height_mm": round(board.height_mm, digits),
            "thickness_mm": round(state.config.board_thickness_mm, 2),
            "corner_radius_mm": round(board.corner_radius_mm, 2),
            "px_per_mm": round(board.px_per_mm, 2),
            "hole_count": len(board.holes),
            "shape_mode": board.shape_mode,
            "outline_mm": np.round(board.outline_mm, 3).tolist() if board.outline_mm is not None else None,
            "cutouts_mm": [np.round(cutout, 3).tolist() for cutout in board.cutouts_mm],
            "holes": [
                {"x_mm": round(hole.x_mm, 3), "y_mm": round(hole.y_mm, 3),
                 "diameter_mm": round(hole.diameter_mm, 3), "plated_gold_ring": hole.plated_gold_ring}
                for hole in board.holes
            ],
        },
        "config": state.config.model_dump(),
        "detected_style": out.segmentation.detected_style,
        "auto_metrics": out.segmentation.auto_metrics,
        "gold_stats": {
            "stroke_count": len(top_lines),
            "primary_count": sum(1 for p in top_lines if p.tier == "primary"),
            "secondary_count": sum(1 for p in top_lines if p.tier != "primary"),
            "back_stroke_count": len(back_lines),
            "total_length_mm": round(out.layers.drc_report.gold_total_length_mm, 1),
            "pruned_spurs": out.gold_lines.pruned_spurs,
            "suppressed_crowded": out.gold_lines.suppressed_crowded,
        },
        "drc_report": out.layers.drc_report.model_dump(),
        "elapsed_ms": round(out.elapsed_ms, 1),
    }


def _generate_demo_artwork() -> np.ndarray:
    """Create a rich, gallery-grade multi-color & gilded emblem illustration for instant demo."""
    w, h = 900, 1100
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_bg = np.clip(18 + 30 * (1.0 - yy / h), 0, 255)
    g_bg = np.clip(22 + 38 * (1.0 - yy / h), 0, 255)
    b_bg = np.clip(46 + 72 * (1.0 - yy / h), 0, 255)
    img[:, :, 0] = r_bg.astype(np.uint8)
    img[:, :, 1] = g_bg.astype(np.uint8)
    img[:, :, 2] = b_bg.astype(np.uint8)

    cx, cy = w // 2, int(h * 0.46)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    cv2.circle(bgr, (cx, cy), 330, (68, 192, 240), 7, cv2.LINE_AA)
    cv2.circle(bgr, (cx, cy), 305, (205, 195, 185), 3, cv2.LINE_AA)
    cv2.circle(bgr, (cx, cy), 255, (124, 98, 152), -1, cv2.LINE_AA)
    cv2.circle(bgr, (cx, cy), 255, (30, 25, 32), 6, cv2.LINE_AA)

    cv2.circle(bgr, (cx, cy - 25), 175, (238, 242, 248), -1, cv2.LINE_AA)
    cv2.circle(bgr, (cx + 55, cy - 55), 145, (42, 52, 92), -1, cv2.LINE_AA)
    cv2.circle(bgr, (cx, cy - 25), 175, (20, 20, 26), 5, cv2.LINE_AA)

    pts_outer = np.array([
        [cx, cy - 170],
        [cx + 68, cy - 45],
        [cx + 150, cy + 45],
        [cx + 52, cy + 75],
        [cx, cy + 195],
        [cx - 52, cy + 75],
        [cx - 150, cy + 45],
        [cx - 68, cy - 45],
    ], dtype=np.int32)
    cv2.fillPoly(bgr, [pts_outer], (242, 244, 248), cv2.LINE_AA)
    cv2.polylines(bgr, [pts_outer], True, (22, 22, 28), 6, cv2.LINE_AA)

    pts_gold = np.array([
        [cx, cy - 88],
        [cx + 54, cy + 12],
        [cx, cy + 112],
        [cx - 54, cy + 12],
    ], dtype=np.int32)
    cv2.fillPoly(bgr, [pts_gold], (58, 198, 245), cv2.LINE_AA)
    cv2.polylines(bgr, [pts_gold], True, (24, 20, 18), 5, cv2.LINE_AA)

    for sign in (-1, 1):
        arc_pts = []
        for t in np.linspace(0, 1, 40):
            x = int(cx + sign * (70 + 185 * np.sin(t * np.pi * 0.9)))
            y = int(cy + 140 - 240 * t + 35 * np.sin(t * np.pi * 2))
            arc_pts.append([x, y])
        cv2.polylines(bgr, [np.array(arc_pts, dtype=np.int32)], False, (20, 20, 24), 5, cv2.LINE_AA)

    cv2.putText(bgr, "GOLDTRACE", (cx - 210, h - 138), cv2.FONT_HERSHEY_DUPLEX, 2.1, (242, 244, 248), 5, cv2.LINE_AA)
    cv2.putText(bgr, "ARTISTIC PCB EDITION", (cx - 188, h - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (74, 202, 246), 2, cv2.LINE_AA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class StandaloneTokenRequest(BaseModel):
    token: str = ""


@app.get("/api/standalone/status")
def get_standalone_status() -> JSONResponse:
    return JSONResponse({**standalone_status(), "plugin_mode": _plugin_mode()})


@app.post("/api/standalone/token", dependencies=[Depends(bridge.require_studio_origin)])
def set_standalone_token(payload: StandaloneTokenRequest) -> JSONResponse:
    save_hf_token(payload.token)
    return JSONResponse(standalone_status())


class StandaloneEngineRequest(BaseModel):
    engine: LineartEngine


@app.post("/api/standalone/engine", dependencies=[Depends(bridge.require_studio_origin)])
def set_standalone_engine(payload: StandaloneEngineRequest) -> JSONResponse:
    save_engine_pref(payload.engine)
    return JSONResponse(standalone_status())


@app.get("/api/presets")
def get_presets() -> JSONResponse:
    return JSONResponse({
        "craft_modes": [
            {"id": CraftMode.COLOR_SILK_ENIG.value, "label": "彩印 + 沉金", "desc": "嘉立创白油全彩丝印 + 局部沉金"},
            {"id": CraftMode.MASK_SILK_ENIG.value, "label": "阻焊字符 + 沉金", "desc": "7色阻焊留白 + 5色字符高光 + 超细沉金线稿"},
            {"id": CraftMode.MASK_SILK_ONLY.value, "label": "阻焊字符(无沉金)", "desc": "7色阻焊留白 + 5色字符超细线稿 + 覆铜剪影（无沉金）"},
        ],
        "presets": [
            {"id": StylePreset.ANIME_FINE.value, "label": "二次元精绘", "desc": "保面部光洁，突出鎏金饰物与发丝细线"},
            {"id": StylePreset.INK_GOLD.value, "label": "国风金线", "desc": "强化华丽烫金线条、金饰与典藏双金框"},
            {"id": StylePreset.BADGE_CLEAN.value, "label": "极简徽章", "desc": "大色块利落分割，外轮廓精准沉金"},
            {"id": StylePreset.PORTRAIT_TONE.value, "label": "人像层次", "desc": "柔和保护五官光影，点睛高光鎏金"},
        ],
        "ai_prompts": AI_PROMPTS,
        "preset_overrides": {k.value: {pk: (pv.value if hasattr(pv, "value") else pv) for pk, pv in v.items()} for k, v in PRESET_OVERRIDES.items()},
        "mask_colors": [m.value for m in MaskColor],
        "silk_colors": [s.value for s in SilkColor],
        "surface_finishes": [f.value for f in SurfaceFinish],
        "frame_styles": [f.value for f in FrameStyle],
        "back_modes": [b.value for b in BackSideMode],
        "hole_presets": [h.value for h in HolePreset],
        "halftone_modes": [h.value for h in HalftoneMode],
        "plugin_mode": _plugin_mode(),
        "default_config": ProcessConfig().model_dump(),
    })


@app.get("/api/session/{session_id}")
def get_session_endpoint(session_id: str) -> JSONResponse:
    reopened = _restore_link(session_id)
    state = _get_session(session_id)
    summary = _session_summary(state)
    if reopened:
        summary["reopened_snapshot"] = True
    return JSONResponse(summary, headers={"Cache-Control": "no-store"})


def _read_shape(stream: BinaryIO, name: str) -> tuple[np.ndarray, dict]:
    settings = {"board_shape": BoardShapeMode.CUSTOM_MASK}
    if Path(name).suffix.lower() in {".zip", ".gko"}:
        profile = parse_outline(stream.read(32 * 1024 * 1024 + 1))
        width, height = outline_size(profile)
        if not 20 <= width <= 300 or not 5 <= height <= 300:
            raise ValueError("原板框须宽 20–300 mm、高 5–300 mm。请检查 GKO 单位。")
        settings.update(board_width_mm=width, shape_allow_cutouts=True,
                        shape_lanyard_ear=False, hole_preset=HolePreset.NONE)
        return profile, settings
    try:
        raw_shape = stream.read(32 * 1024 * 1024 + 1)
        if len(raw_shape) > 32 * 1024 * 1024:
            raise ValueError("板型图片不能超过 32 MiB。")
        with Image.open(BytesIO(raw_shape)) as im:
            if max(im.size) > _MAX_IMAGE_DIM or im.width * im.height > _MAX_IMAGE_PIXELS:
                raise ValueError("板型图片尺寸过大，请缩小后重试。")
        return decode_shape_mask(raw_shape), settings
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("请选择透明 PNG、白形黑底图片、Gerber ZIP 或 GKO 板框。") from exc


@app.post("/api/load-local", dependencies=[Depends(bridge.require_studio_origin)])
@app.post("/api/session/load-local", dependencies=[Depends(bridge.require_studio_origin)])
def load_local_session(req: LocalLoadRequest, single_image: bool = False) -> JSONResponse:
    """Load local front/back artwork + optional Nano Banana AI gold masks into the live Studio."""
    mode = (req.config_overrides or {}).get("back_mode", req.config.back_mode if req.config else BackSideMode.AUTO)
    single_image = single_image or req.single_image or mode == BackSideMode.SINGLE_IMAGE
    if single_image and (req.back_path or req.back_gold_path or req.back_silk_mask_path or req.bottom_local_lineart):
        raise HTTPException(422, "单图模式只需正面素材。若要导入独立背图、背稿或背面填色，请选择双图模式。")
    fp = _validate_local_file_path(req.front_path, "正面图稿")
    shape_path = _validate_local_file_path(req.shape_mask_path, "板型文件") if req.shape_mask_path else None
    try:
        rgb, source_alpha = _decode_image_bounded(fp.read_bytes(), keep_alpha=True)
        shape_mask, shape_settings = None, {}
        if shape_path:
            with shape_path.open("rb") as stream:
                shape_mask, shape_settings = _read_shape(stream, shape_path.name)
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    back_rgb = None
    back_name = None
    if req.back_path:
        bp = _validate_local_file_path(req.back_path, "背面图稿")
        back_rgb, _ = _decode_image_bounded(bp.read_bytes())
        back_name = _safe_filename(bp.name)

    top_gold = None
    top_gold_name = None
    if req.front_gold_path:
        gp = _validate_local_file_path(req.front_gold_path, "正面线稿")
        top_gold, _ = _decode_image_bounded(gp.read_bytes())
        top_gold_name = _safe_filename(gp.name)

    bot_gold = None
    bot_gold_name = None
    if req.back_gold_path:
        bgp = _validate_local_file_path(req.back_gold_path, "背面线稿")
        bot_gold, _ = _decode_image_bounded(bgp.read_bytes())
        bot_gold_name = _safe_filename(bgp.name)

    top_silk_fill = None
    if req.front_silk_mask_path:
        fsp = _validate_local_file_path(req.front_silk_mask_path, "正面丝印蒙版")
        top_silk_fill, _ = _decode_image_bounded(fsp.read_bytes())

    bot_silk_fill = None
    if req.back_silk_mask_path:
        bsp = _validate_local_file_path(req.back_silk_mask_path, "背面丝印蒙版")
        bot_silk_fill, _ = _decode_image_bounded(bsp.read_bytes())

    if req.config is not None:
        cfg = req.config
    else:
        cfg, _ = analyze_and_recommend(rgb)
        if back_rgb is not None:
            cfg = cfg.model_copy(update={"back_mode": BackSideMode.CUSTOM_IMAGE})

    overrides = {**shape_settings, **(req.config_overrides or {})}
    if single_image:
        overrides["back_mode"] = BackSideMode.SINGLE_IMAGE
    if overrides:
        try:
            cfg = ProcessConfig.model_validate({**cfg.model_dump(), **overrides})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    if (req.top_local_lineart and top_gold is None) or (req.bottom_local_lineart and (bot_gold is None or back_rgb is None)):
        raise HTTPException(status_code=422, detail="本地线稿必须同时指定对应的原图和线稿。")
    if req.top_local_lineart or req.bottom_local_lineart:
        cfg = cfg.model_copy(update={"vector_engine": "native_image"})
    output = process_artwork(
        rgb,
        cfg,
        source_alpha=source_alpha,
        custom_shape_mask=shape_mask,
        mode="preview",
        back_rgb=back_rgb,
        top_gold_mask_raw=top_gold,
        bottom_gold_mask_raw=bot_gold,
        top_silk_fill_mask=top_silk_fill,
        bottom_silk_fill_mask=bot_silk_fill,
        top_local_lineart=req.top_local_lineart,
        bottom_local_lineart=req.bottom_local_lineart,
    )
    sid = uuid.uuid4().hex[:16]
    state = SessionState(
        session_id=sid,
        filename=fp.name,
        source_alpha=source_alpha,
        custom_shape_mask=shape_mask,
        custom_shape_name=shape_path.name if shape_path else None,
        rgb=rgb,
        config=cfg,
        output=output,
        revision=1,
        back_rgb=back_rgb,
        back_filename=back_name,
        top_gold_mask_raw=top_gold,
        top_gold_mask_name=top_gold_name,
        bottom_gold_mask_raw=bot_gold,
        bottom_gold_mask_name=bot_gold_name,
        top_silk_fill_mask_raw=top_silk_fill,
        bottom_silk_fill_mask_raw=bot_silk_fill,
        top_local_lineart=req.top_local_lineart,
        bottom_local_lineart=req.bottom_local_lineart,
    )
    _put_session(state)
    return JSONResponse(_session_summary(state))


async def _require_one_artwork(request: Request) -> None:
    # A scalar UploadFile only exposes the last part with the same field name.
    form = await request.form()
    fields = [key for key, value in form.multi_items() if isinstance(value, StarletteUploadFile)]
    if fields != ["file"]:
        raise HTTPException(422, "每次只可上传一张原图。双图模式请分别导入正面图和背面图。")


CodexMode = Literal["keep", "osp", "enig", "color"]
_CODEX_LINE_NAME = "Codex_Illustration.png"
_INK_ZONES = TypeAdapter(InkZones)


def _ink_available(state: SessionState, side: str) -> bool:
    """Only offer master correction for a Codex redraw of a non-ink original."""
    if (getattr(state, f"{side}_gold_mask_name") != _CODEX_LINE_NAME
            or getattr(state, f"{side}_gold_mask_raw") is None
            or getattr(state, f"{side}_local_lineart")):
        return False
    if side == "bottom" and state.config.back_mode not in (BackSideMode.AUTO, BackSideMode.CUSTOM_IMAGE):
        return False
    rgb = state.rgb if side == "top" else state.back_rgb
    return rgb is not None and _original_ink(rgb) is None


def _reset_drawing(side: str) -> dict[str, object]:
    """Discard only controls that referred to the previous drawing."""
    return {
        f"{side}_color_line_mode": "master", f"{side}_color_line_pins": (),
        f"{side}_ink_guard": "off", f"{side}_ink_zones": [],
    }


def _codex_config(base: ProcessConfig, mode: CodexMode) -> ProcessConfig:
    """Apply a requested material preset without moving either face of the board."""
    if mode == "keep":
        return base.model_copy(update={"vector_engine": "native_image"})
    craft = {"osp": CraftMode.MASK_SILK_ONLY, "enig": CraftMode.MASK_SILK_ENIG,
             "color": CraftMode.COLOR_SILK_ENIG}[mode]
    return base.model_copy(update={
        "craft_mode": craft, "back_craft_mode": "same", "vector_engine": "native_image",
        "surface_finish": SurfaceFinish.OSP if mode == "osp" else SurfaceFinish.ENIG,
        "mask_color": MaskColor.WHITE, "back_mask_color": MaskColor.WHITE,
        "silk_color": SilkColor.BLACK, "back_silk_color": SilkColor.BLACK,
        "subtractive_style": "unified", "subtractive_fill_level": 0.,
        "enable_copper_silhouette": False, "template_accents": False,
    })


def _codex_bytes(file: UploadFile | bytes) -> bytes:
    limit = 48 * 1024 * 1024
    raw = file if isinstance(file, bytes) else file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "单张图片不能超过 48 MiB。")
    return raw


def _read_codex_image(file: UploadFile | bytes) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Reject oversized rasters before decoding, using the portable project's limits."""
    raw = _codex_bytes(file)
    try:
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP", "BMP"]) as image:
            if max(image.size) > 16384 or image.width * image.height > 32_000_000:
                raise HTTPException(413, "请将图片缩至长边不超过 16384 像素、总像素不超过 3200 万。")
            if getattr(image, "is_animated", False) or min(image.size) < 8:
                raise HTTPException(422, "请选择尺寸有效的单帧图片。")
            image.verify()
        return decode_rgba_bytes(raw)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "无法读取图片，请上传有效的 PNG、JPEG、WebP 或 BMP。") from exc


def _new_codex_config(rgb: np.ndarray, *, dual: bool) -> ProcessConfig:
    """Same size and placement whether both masters arrive together or one at a time."""
    height, width = rgb.shape[:2]
    width_mm = 98. * width / max(height, width)
    if width_mm < 20:
        raise HTTPException(422, "按长边 98 mm 制板时板宽不足 20 mm，请先补边或调整原图比例。")
    config = _codex_config(ProcessConfig(
        board_width_mm=width_mm, hole_preset=HolePreset.NONE, hole_gold_ring=False,
        frame_style=FrameStyle.NONE, back_mode=BackSideMode.SINGLE_IMAGE,
    ), "osp")
    if dual:
        config.shape_fit = "contain"
        config.shape_margin_mm = .8
    return config


@app.post("/api/upload", dependencies=[Depends(bridge.require_studio_origin), Depends(_require_one_artwork)])
def upload_image(
    request: Request,
    file: UploadFile = File(...),
    auto_optimize: bool = Query(default=True),
    single_image: Optional[bool] = Query(default=None),
    prepare_lines: bool = False,
    codex_source: bool = False,
) -> JSONResponse:
    if codex_source:
        rgb, source_alpha = _read_codex_image(file)
        cfg = _new_codex_config(rgb, dual=single_image is False)
        # The pending preview must never start a second lineart generator.
        prepare_lines = False
        safe_name = _safe_filename(file.filename)
    else:
        raw, safe_name = _read_bounded_upload(file)
        rgb, source_alpha = _decode_image_bounded(raw, keep_alpha=True)
        cfg = analyze_and_recommend(rgb)[0] if auto_optimize else ProcessConfig()
    if single_image is not None:
        cfg.back_mode = BackSideMode.SINGLE_IMAGE if single_image else BackSideMode.AUTO_CARD_BACK

    sid = uuid.uuid4().hex[:16]
    state = SessionState(
        session_id=sid,
        filename=safe_name,
        codex_source=codex_source,
        source_alpha=source_alpha,
        rgb=rgb,
        config=cfg,
        output=None,
        revision=1,
    )
    _prepare_preview(state, prepare_lines)
    _put_session(state)
    state.upload_warning = _upload_resolution_warning([("正面图", rgb, safe_name)])
    return JSONResponse(_session_summary(state))


@app.post("/api/upload-pair", dependencies=[Depends(bridge.require_studio_origin)])
def upload_image_pair(
    front: UploadFile = File(...),
    back: UploadFile = File(...),
    auto_optimize: bool = Query(default=True),
    prepare_lines: bool = False,
) -> JSONResponse:
    """Batch import front and back artwork in one request, switching directly to dual-side mode."""
    front_rgb, front_alpha, front_name = _read_upload_named(front)
    back_rgb, _, back_name = _read_upload_named(back)
    cfg = analyze_and_recommend(front_rgb)[0] if auto_optimize else ProcessConfig()
    cfg = cfg.model_copy(update={"back_mode": BackSideMode.CUSTOM_IMAGE})
    sid = uuid.uuid4().hex[:16]
    state = SessionState(
        session_id=sid,
        filename=front_name,
        source_alpha=front_alpha,
        rgb=front_rgb,
        back_rgb=back_rgb,
        back_filename=back_name,
        config=cfg,
        output=None,
        revision=1,
    )
    _prepare_preview(state, prepare_lines)
    _put_session(state)
    state.upload_warning = _upload_resolution_warning([
        ("正面图", front_rgb, front_name),
        ("背面图", back_rgb, back_name),
    ])
    return JSONResponse(_session_summary(state))


def _prepare_preview(updated: SessionState, prepare_lines: bool) -> None:
    """Process an unpublished copy so a failed prediction cannot replace an existing drawing."""
    try:
        if prepare_lines:
            _prepare_lineart(updated)
        if updated.top_gold_mask_raw is not None:
            updated.codex_source = False
        active_rear_lines = updated.bottom_local_lineart and updated.config.back_mode != BackSideMode.SINGLE_IMAGE
        if updated.top_local_lineart or active_rear_lines:
            updated.config = updated.config.model_copy(update={"vector_engine": "native_image"})
        updated.output = _run_session(updated, updated.config)
        updated._pin_frames.clear()
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _commit_preview(previous: SessionState, updated: SessionState, *, prepare_lines: bool = False) -> JSONResponse:
    """Publish an edit only after all of its layers have rendered successfully (CAS under _SESSIONS_LOCK)."""
    _prepare_preview(updated, prepare_lines)
    with _SESSIONS_LOCK:
        if SESSIONS.get(previous.session_id) is not previous:
            raise HTTPException(status_code=409, detail="图稿已变更，请刷新后重试。")
        updated.revision = previous.revision + 1
        _put_session(updated)
    return JSONResponse(_session_summary(updated))


def _read_upload_named(file: UploadFile) -> tuple[np.ndarray, Optional[np.ndarray], str]:
    data, safe_name = _read_bounded_upload(file)
    rgb, alpha = _decode_image_bounded(data)
    return rgb, alpha, safe_name


def _read_upload(file: UploadFile) -> tuple[np.ndarray, Optional[np.ndarray]]:
    rgb, alpha, _ = _read_upload_named(file)
    return rgb, alpha


@app.post("/api/session/{session_id}/upload-shape-mask", dependencies=[Depends(bridge.require_studio_origin)])
def upload_shape_mask(session_id: str, file: UploadFile = File(...)) -> JSONResponse:
    state = _get_session(session_id)
    try:
        mask, settings = _read_shape(file.file, _safe_filename(file.filename, "shape_mask.png"))
    except (OSError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    updated = replace(
        state, config=state.config.model_copy(update=settings),
        custom_shape_mask=mask, custom_shape_name=_safe_filename(file.filename, "shape_mask.png"),
    )
    return _commit_preview(state, updated)


@app.post("/api/session/{session_id}/upload-front", dependencies=[Depends(bridge.require_studio_origin), Depends(_require_one_artwork)])
def upload_front_image(session_id: str, file: UploadFile = File(...), prepare_lines: bool = False) -> JSONResponse:
    """Replace only the front artwork and discard all masks/overrides tied to that image."""
    state = _get_session(session_id)
    rgb, alpha, safe_name = _read_upload_named(file)
    updated = replace(
        state, rgb=rgb, source_alpha=alpha, filename=safe_name, codex_source=False,
        config=state.config.model_copy(update=_reset_drawing("top")),
        top_gold_mask_raw=None, top_gold_mask_name=None, top_local_lineart=False,
        top_silk_fill_mask_raw=None, top_edits=None, top_edit_frame=None, top_color_art=None, top_material_art=None,
        top_region_overrides=(), top_selection_mask=None, top_selection_undo=[], top_hotreload=None,
    )
    updated.upload_warning = _upload_resolution_warning([("正面图", rgb, safe_name)])
    return _commit_preview(state, updated, prepare_lines=prepare_lines)


@app.post("/api/session/{session_id}/upload-back", dependencies=[Depends(bridge.require_studio_origin), Depends(_require_one_artwork)])
def upload_back_image(session_id: str, file: UploadFile = File(...), prepare_lines: bool = False) -> JSONResponse:
    state = _editable_face(session_id, "bottom")
    rgb, _, safe_name = _read_upload_named(file)
    updated = replace(
        state, back_rgb=rgb, back_filename=safe_name,
        bottom_gold_mask_raw=None, bottom_gold_mask_name=None, bottom_local_lineart=False,
        bottom_silk_fill_mask_raw=None, bottom_edits=None, bottom_edit_frame=None,
        bottom_color_art=None, bottom_material_art=None,
        bottom_region_overrides=(), bottom_selection_mask=None, bottom_selection_undo=[], bottom_hotreload=None,
        config=state.config.model_copy(update={"back_mode": BackSideMode.CUSTOM_IMAGE, **_reset_drawing("bottom")}),
    )
    updated.upload_warning = _upload_resolution_warning([("背面图", rgb, safe_name)])
    return _commit_preview(state, updated, prepare_lines=prepare_lines)


@app.delete("/api/session/{session_id}/back-image", dependencies=[Depends(bridge.require_studio_origin)])
def clear_back_image(session_id: str) -> JSONResponse:
    state = _editable_face(session_id, "bottom")
    updated = replace(
        state, back_rgb=None, back_filename=None, bottom_gold_mask_raw=None,
        bottom_gold_mask_name=None, bottom_local_lineart=False, bottom_silk_fill_mask_raw=None, bottom_edits=None,
        bottom_edit_frame=None, bottom_color_art=None, bottom_material_art=None,
        bottom_region_overrides=(), bottom_selection_mask=None, bottom_selection_undo=[], bottom_hotreload=None,
        config=state.config.model_copy(update={"back_mode": BackSideMode.AUTO, **_reset_drawing("bottom")}),
    )
    return _commit_preview(state, updated)


def _set_lineart(
    state: SessionState, side: Literal["top", "bottom"], mask: Optional[np.ndarray],
    name: Optional[str], *, local: bool = False,
) -> JSONResponse:
    config = state.config.model_copy(update={
        "vector_engine": "native_image", **_reset_drawing(side),
    })
    if side == "top":
        updated = replace(state, config=config, top_gold_mask_raw=mask,
                          top_gold_mask_name=name, top_local_lineart=local, top_edits=None, top_edit_frame=None)
    else:
        if mask is not None and state.back_rgb is not None:
            config.back_mode = BackSideMode.CUSTOM_IMAGE
        updated = replace(state, config=config, bottom_gold_mask_raw=mask,
                          bottom_gold_mask_name=name, bottom_local_lineart=local, bottom_edits=None, bottom_edit_frame=None)
    return _commit_preview(state, updated)


@app.post("/api/session/{session_id}/local-lineart", dependencies=[Depends(bridge.require_studio_origin)])
def generate_for_side(
    session_id: str,
    side: Literal["top", "bottom", "both"] = Query(default="top"),
    engine: Optional[LineartEngine] = Query(default=None),
) -> JSONResponse:
    if side == "both":
        state = _get_session(session_id)
        top_craft = state.config.craft_mode
        if top_craft not in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART,
                             CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
            raise HTTPException(status_code=422, detail="请先选择彩印沉金或阻焊字符工艺。")
        try:
            top_mask, top_name, top_local = _source_lines(state.rgb, engine=engine)
        except RuntimeError as exc:
            logger.warning("正面提线失败：%s", exc)
            raise HTTPException(status_code=422, detail=f"正面提线失败：{exc}") from exc
        config = state.config.model_copy(update={"vector_engine": "native_image", **_reset_drawing("top")})
        updates: dict[str, Any] = {
            "top_gold_mask_raw": top_mask,
            "top_gold_mask_name": top_name,
            "top_local_lineart": top_local,
            "top_edits": None,
            "top_edit_frame": None,
        }
        has_custom_back = (
            state.back_rgb is not None
            and state.config.back_mode != BackSideMode.SINGLE_IMAGE
        )
        if has_custom_back:
            try:
                bot_mask, bot_name, bot_local = _source_lines(state.back_rgb, engine=engine)
            except RuntimeError as exc:
                logger.warning("背面提线失败：%s", exc)
                raise HTTPException(status_code=422, detail=f"背面提线失败：{exc}") from exc
            config = config.model_copy(update={"back_mode": BackSideMode.CUSTOM_IMAGE, **_reset_drawing("bottom")})
            updates.update({
                "bottom_gold_mask_raw": bot_mask,
                "bottom_gold_mask_name": bot_name,
                "bottom_local_lineart": bot_local,
                "bottom_edits": None,
                "bottom_edit_frame": None,
            })
        updated = replace(state, config=config, **updates)
        return _commit_preview(state, updated)

    state = _editable_face(session_id, side)
    rgb = state.rgb if side == "top" else state.back_rgb
    if rgb is None:
        raise HTTPException(status_code=422, detail="请先导入独立的背面原图。")
    craft = state.config.craft_mode
    if side == "bottom" and state.config.back_craft_mode != "same":
        craft = CraftMode(state.config.back_craft_mode)
    if craft not in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART,
                     CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
        raise HTTPException(status_code=422, detail="请先选择彩印沉金或阻焊字符工艺。")
    try:
        mask, name, local = _source_lines(rgb, engine=engine)
    except RuntimeError as exc:
        logger.warning("提线失败：%s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _set_lineart(state, side, mask, name, local=local)


# ---------------------------------------------------------------------------
# Multi-engine cloud line art + Gemini/GPT web-membership bridge
# ---------------------------------------------------------------------------

class StandaloneProviderConfigRequest(BaseModel):
    provider: Optional[str] = None
    api_key: Optional[str] = None
    token: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    clear_key: bool = False


class StandaloneExtractRequest(BaseModel):
    provider: Optional[str] = None
    engine: Optional[str] = None
    api_key: Optional[str] = None
    hf_token: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    side: str = "front"
    seed: int = 0


def _side_name(side: Optional[str]) -> str:
    value = (side or "front").strip().lower()
    if value in ("front", "top"):
        return "top"
    if value in ("back", "bottom"):
        return "bottom"
    if value == "both":
        return "both"
    raise HTTPException(status_code=422, detail="side 只能是 front / back / both。")


@app.get("/api/standalone-lineart/status")
def get_standalone_lineart_status() -> JSONResponse:
    return JSONResponse({**provider_status(), "plugin_mode": _plugin_mode()})


@app.post("/api/standalone-lineart/config", dependencies=[Depends(bridge.require_studio_origin)])
def set_standalone_lineart_config(payload: StandaloneProviderConfigRequest) -> JSONResponse:
    key = payload.api_key if payload.api_key is not None else payload.token
    try:
        return JSONResponse(save_provider_config(
            payload.provider, api_key=key, model=payload.model,
            base_url=payload.base_url, clear_key=payload.clear_key,
        ))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _provider_lines(
    rgb: np.ndarray, provider: str, *, api_key: Optional[str], model: Optional[str],
    base_url: Optional[str], seed: int,
) -> tuple[np.ndarray, str]:
    lineart, _info = extract_standalone_lineart(
        rgb, provider=provider, api_key=api_key, model=model, base_url=base_url, seed=seed, align=True,
    )
    return lineart, _LINEART_NAMES.get(provider, "ZeroGPU_Kontext_Aligned.png")


def _check_lineart_craft(state: SessionState, side: str) -> None:
    craft = state.config.craft_mode
    if side == "bottom" and state.config.back_craft_mode != "same":
        craft = CraftMode(state.config.back_craft_mode)
    if craft not in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART,
                     CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
        raise HTTPException(status_code=422, detail="请先选择彩印沉金或阻焊字符工艺。")


@app.post("/api/session/{session_id}/extract-standalone-lineart", dependencies=[Depends(bridge.require_studio_origin)])
def extract_standalone_lineart_route(
    session_id: str,
    payload: Optional[StandaloneExtractRequest] = Body(default=None),
    side: Optional[str] = Query(default=None),
    provider: Optional[str] = Query(default=None),
    engine: Optional[str] = Query(default=None),
) -> JSONResponse:
    req = payload or StandaloneExtractRequest()
    chosen = normalize_provider(req.provider or req.engine or provider or engine) or load_selected_provider()
    face = _side_name(side or req.side)
    key = req.api_key or req.hf_token

    def run(rgb: np.ndarray) -> tuple[np.ndarray, str]:
        return _provider_lines(rgb, chosen, api_key=key, model=req.model, base_url=req.base_url, seed=req.seed)

    if face == "both":
        state = _get_session(session_id)
        _check_lineart_craft(state, "top")
        has_back = state.back_rgb is not None and state.config.back_mode != BackSideMode.SINGLE_IMAGE
        if has_back and chosen in _STATELESS_CLOUD_PROVIDERS:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_top = pool.submit(run, state.rgb)
                fut_bot = pool.submit(run, state.back_rgb)
                try:
                    top_mask, top_name = fut_top.result()
                except (RuntimeError, ValueError) as exc:
                    raise HTTPException(status_code=422, detail=f"正面提线失败：{exc}") from exc
                try:
                    bot_mask, bot_name = fut_bot.result()
                except (RuntimeError, ValueError) as exc:
                    raise HTTPException(status_code=422, detail=f"背面提线失败：{exc}") from exc
        else:
            try:
                top_mask, top_name = run(state.rgb)
            except (RuntimeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"正面提线失败：{exc}") from exc
            bot_mask = bot_name = None
            if has_back:
                try:
                    bot_mask, bot_name = run(state.back_rgb)
                except (RuntimeError, ValueError) as exc:
                    raise HTTPException(status_code=422, detail=f"背面提线失败：{exc}") from exc
        config = state.config.model_copy(update={"vector_engine": "native_image", **_reset_drawing("top")})
        updates: dict[str, Any] = {
            "top_gold_mask_raw": top_mask, "top_gold_mask_name": top_name, "top_local_lineart": False,
            "top_edits": None, "top_edit_frame": None,
        }
        if has_back and bot_mask is not None:
            config = config.model_copy(update={"back_mode": BackSideMode.CUSTOM_IMAGE, **_reset_drawing("bottom")})
            updates.update({
                "bottom_gold_mask_raw": bot_mask, "bottom_gold_mask_name": bot_name,
                "bottom_local_lineart": False, "bottom_edits": None, "bottom_edit_frame": None,
            })
        updated = replace(state, config=config, **updates)
        return _commit_preview(state, updated)

    state = _editable_face(session_id, face)
    rgb = state.rgb if face == "top" else state.back_rgb
    if rgb is None:
        raise HTTPException(status_code=422, detail="请先导入独立的背面原图。")
    _check_lineart_craft(state, face)
    try:
        mask, name = run(rgb)
    except (RuntimeError, ValueError) as exc:
        logger.warning("提线失败：%s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _set_lineart(state, face, mask, name, local=False)


def _decode_external_image(raw: bytes) -> np.ndarray:
    rgb, _ = _decode_image_bounded(raw)
    return rgb


@app.post("/api/session/{session_id}/import-external-lineart", dependencies=[Depends(bridge.require_studio_origin)])
async def import_external_lineart_route(
    session_id: str,
    request: Request,
    side: Optional[str] = Query(default=None),
    apply_comb8: Optional[bool] = Query(default=None),
) -> JSONResponse:
    """Attach a line art produced elsewhere (Gemini / ChatGPT web) after comb8 alignment."""
    import base64 as _b64
    content_type = (request.headers.get("content-type") or "").lower()
    chosen_side = side
    align = True if apply_comb8 is None else bool(apply_comb8)
    raw: Optional[bytes] = None
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file") or form.get("image")
        if isinstance(upload, StarletteUploadFile):
            data = await upload.read(_MAX_UPLOAD_BYTES + 1)
            if len(data) > _MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="线稿图片不能超过 48 MiB。")
            raw = data
        elif isinstance(upload, str) and upload:
            b64_text = upload.split(",", 1)[-1]
            if len(b64_text) > _MAX_B64_CHARS:
                raise HTTPException(status_code=413, detail="线稿图片超过 48 MiB 限制。")
            try:
                raw = _b64.b64decode(b64_text, validate=False)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(status_code=422, detail="base64 图片无法解码。") from exc
        if not chosen_side and isinstance(form.get("side"), str):
            chosen_side = str(form.get("side"))
        flag = form.get("apply_comb8")
        if apply_comb8 is None and isinstance(flag, str):
            align = flag.strip().lower() not in ("0", "false", "no", "off")
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=422, detail="请上传线稿图片文件，或提交 base64 图片。") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="请求格式不正确。")
        data = body.get("image_base64") or body.get("image") or body.get("data")
        if isinstance(data, str) and data:
            b64_text = data.split(",", 1)[-1]
            if len(b64_text) > _MAX_B64_CHARS:
                raise HTTPException(status_code=413, detail="线稿图片超过 48 MiB 限制。")
            try:
                raw = _b64.b64decode(b64_text, validate=False)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(status_code=422, detail="base64 图片无法解码。") from exc
        if not chosen_side and isinstance(body.get("side"), str):
            chosen_side = body.get("side")
        if apply_comb8 is None and "apply_comb8" in body:
            align = bool(body.get("apply_comb8"))
    if raw is None:
        raise HTTPException(status_code=422, detail="没有收到线稿图片，请粘贴或选择一张网页生成的线稿。")

    def _work() -> JSONResponse:
        external = _decode_external_image(raw)
        face = _side_name(chosen_side or "front")
        if face == "both":
            face = "top"
        state = _editable_face(session_id, face)
        rgb = state.rgb if face == "top" else state.back_rgb
        if rgb is None:
            raise HTTPException(status_code=422, detail="请先导入独立的背面原图。")
        _check_lineart_craft(state, face)
        try:
            mask, _info = import_external_lineart_and_align(rgb, external, align=align)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"网页线稿贴合失败：{exc}") from exc
        return _set_lineart(state, face, mask, "WebBridge_Aligned.png" if align else "WebBridge_Lineart.png", local=False)

    return await run_in_threadpool(_work)


ArtLayout = Literal["white_relief", "auto_silhouette", "open_frame", "portrait_frame",
                    "chamfer_card", "work_badge"]
_CARD_LABELS = {
    "chamfer_card": ("AURORA", "ART EDITION / 01"),
    "work_badge": ("STUDIO PASS", "CREW / 01"),
}


def _layout_config(state: SessionState, layout: ArtLayout) -> ProcessConfig:
    """Apply a complete editable non-colour design while preserving user-supplied artwork."""
    card = layout in _CARD_LABELS
    osp = layout in ("work_badge", "white_relief", "auto_silhouette", "portrait_frame")
    previous = state.config
    if layout == "white_relief":
        return previous.model_copy(update={
            "craft_mode": CraftMode.MASK_SILK_ONLY, "back_craft_mode": "same",
            "mask_color": MaskColor.WHITE, "silk_color": SilkColor.BLACK,
            "back_mask_color": MaskColor.WHITE, "back_silk_color": SilkColor.BLACK,
            "surface_finish": SurfaceFinish.OSP, "vector_engine": "native_image",
            "subtractive_style": "unified", "enable_copper_silhouette": False,
            "template_accents": False,
        })
    height, width = state.rgb.shape[:2]
    longest = 92. if layout == "auto_silhouette" else 98.
    board_width = 86. if card else round(min(longest, longest * width / height), 3)
    if board_width < 20:
        raise ValueError("原图过长，请先裁成宽高比不低于 1:4.9 的人物图。")
    title, subtitle = previous.back_title, previous.back_subtitle
    defaults = ProcessConfig()
    old_labels = _CARD_LABELS.get(previous.board_shape.value, (defaults.back_title, defaults.back_subtitle))
    new_labels = _CARD_LABELS.get(layout, (defaults.back_title, defaults.back_subtitle))
    return previous.model_copy(update={
        "board_shape": BoardShapeMode(layout), "board_width_mm": board_width, "board_height_mm": 0.,
        "craft_mode": CraftMode.MASK_SILK_ONLY if osp else CraftMode.MASK_SILK_ENIG,
        "surface_finish": SurfaceFinish.OSP if osp else SurfaceFinish.ENIG,
        "mask_color": MaskColor.WHITE, "silk_color": SilkColor.BLACK,
        "back_mask_color": MaskColor.WHITE, "back_silk_color": SilkColor.BLACK,
        "back_craft_mode": "same", "vector_engine": "native_image", "shape_fit": "smart",
        "back_title": new_labels[0] if title == old_labels[0] else title,
        "back_subtitle": new_labels[1] if subtitle == old_labels[1] else subtitle,
        "subtractive_style": "regions" if layout == "chamfer_card" else "unified",
        "subtractive_fill_level": .34,
        "enable_copper_silhouette": layout == "chamfer_card", "template_accents": not osp,
        "hole_preset": HolePreset.NONE, "hole_gold_ring": False, "shape_lanyard_ear": False,
        "shape_allow_cutouts": True, "shape_margin_mm": 1.2 if layout == "auto_silhouette" else 2.4,
        "frame_style": FrameStyle.NONE,
    })


def _original_ink(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Recognize a genuine high-contrast monochrome drawing without AI retracing."""
    # This is a lower bound on the *whole image's* colour count, not a
    # sample estimate. If this subset alone exceeds the full-image limit,
    # neither of the monochrome paths below can possibly accept the source.
    # Sparse colour and scans still take the complete original checks.
    sample = rgb[::8, ::8]
    if np.count_nonzero(np.ptp(sample, axis=2) > 12) >= .002 * rgb.shape[0] * rgb.shape[1]:
        return None
    if (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])):
        gray = rgb[..., 0]
        # Accept antialiased edges, but do not treat a grayscale photograph as an ink master.
        if (np.mean((gray > 15) & (gray < 240)) < .055 and
                .0005 < np.mean(gray <= 15) < .48 and np.mean(gray >= 240) > .50):
            return gray.copy()
    # Scanned or JPEG line drawings often have an off-white paper tint and
    # antialiased gray edges. Retracing both edges would hollow out the ink.
    if np.mean(np.ptp(rgb, axis=2) > 12) < .002:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if np.mean(gray >= 232) > .78 and .002 < np.mean(gray < 112) < .20:
            ink = (gray < 128).astype(np.uint8)
            radius = max(1, round(min(gray.shape) * .004))
            near_ink = cv2.dilate(ink, np.ones((radius * 2 + 1,) * 2, np.uint8))
            # Gradual shading away from the dark marks suggests a photo.
            if np.mean((gray < 222) & (near_ink == 0)) < .012:
                return gray
    return None


def _source_lines(rgb: np.ndarray, *, engine: Optional[LineartEngine] = None) -> tuple[np.ndarray, str, bool]:
    drawing = _original_ink(rgb)
    if drawing is not None:
        return drawing, "原图黑白线稿.png", False
    backend = os.environ.get("GOLDTRACE_LINEART_BACKEND", "auto").strip().lower()
    if backend == "anilines":
        return generate_local_lineart(rgb), "LocalLines.png", True
    chosen = engine if engine in ALL_LINEART_ENGINES else load_engine_pref()
    lineart, _info = extract_standalone_lineart(rgb, engine=chosen, align=True)
    name = _LINEART_NAMES.get(chosen, "ZeroGPU_Kontext_Aligned.png")
    return lineart, name, False


_LINEART_NAMES = {
    "builtin": "BuiltIn_Local_Lineart.png",
    "local_offline": "Local_Offline_Lineart.png",
    "zerogpu": "ZeroGPU_Kontext_Aligned.png",
    "modelscope": "ModelScope_Qwen_Aligned.png",
    "nvidia_nim": "NvidiaNIM_Kontext_Aligned.png",
    "gemini": "Gemini_Aligned.png",
    "openai_compat": "OpenAI_Aligned.png",
}
_LINEART_LABELS = {
    "builtin": "内置本地",
    "local_offline": "本地离线",
    "zerogpu": "ZeroGPU 高精",
    "modelscope": "魔搭 ModelScope 高精",
    "nvidia_nim": "NVIDIA NIM 高精",
    "gemini": "Gemini 高精",
    "openai_compat": "OpenAI 兼容 高精",
}


_LINEART_FALLBACK_NOTICE = (
    "ZeroGPU 高精提线暂时不可用（{reason}），已先用普通边缘预览完成导入。"
    "请在工作室右侧「ZeroGPU 高精提线」填入免费 Hugging Face Token，"
    "再点「✨ 一键高精提线 (ZeroGPU)」重新提取高精线稿。"
)


def _import_lines(rgb: np.ndarray) -> tuple[Optional[np.ndarray], Optional[str], bool, str]:
    """Automatic line art for imports. A ZeroGPU quota/network failure must never break the import:
    fall back to GoldTrace's standard preview lines (no stored mask) and report a notice."""
    try:
        mask, name, local = _source_lines(rgb)
        return mask, name, local, ""
    except Exception as exc:  # quota, network, missing dependency, remote failure
        reason = str(exc).strip() or exc.__class__.__name__
        if len(reason) > 160:
            reason = reason[:160] + "…"
        try:
            builtin_mask, _ = extract_builtin_local_lineart(rgb)
            return builtin_mask, "BuiltIn_Local_Lineart.png", False, reason.rstrip("。")
        except Exception:
            return None, None, False, reason.rstrip("。")


def _prepare_lineart(state: SessionState) -> None:
    """Use full, uncropped originals. Reuse each master across shapes, edits and finishes."""
    cfg = state.config
    shares_front = (
        cfg.back_mode == BackSideMode.AUTO and cfg.board_shape != BoardShapeMode.ROUNDED_RECT
        and all(item is None for item in (
            state.back_rgb, state.bottom_gold_mask_raw, state.bottom_silk_fill_mask_raw,
            state.bottom_edits, getattr(state, _art_key(cfg, "bottom")),
        ))
    )
    needs_front = not cfg.color_print_only() or (shares_front and not cfg.color_print_only(bottom=True))
    needs_back = (cfg.back_mode in (BackSideMode.AUTO, BackSideMode.CUSTOM_IMAGE)
                  and state.back_rgb is not None and not cfg.color_print_only(bottom=True))
    if needs_front or needs_back:
        state.config = cfg.model_copy(update={"vector_engine": "native_image"})
    failures: list[str] = []
    if needs_front and state.top_gold_mask_raw is None:
        mask, name, local, reason = _import_lines(state.rgb)
        if mask is not None:
            state.top_gold_mask_raw, state.top_gold_mask_name, state.top_local_lineart = mask, name, local
            state.config = state.config.model_copy(update=_reset_drawing("top"))
        if reason:
            failures.append(reason)
    if needs_back and state.bottom_gold_mask_raw is None:
        mask, name, local, reason = _import_lines(state.back_rgb)
        if mask is not None:
            state.bottom_gold_mask_raw, state.bottom_gold_mask_name, state.bottom_local_lineart = mask, name, local
            state.config = state.config.model_copy(update=_reset_drawing("bottom"))
        if reason:
            failures.append(reason)
    if failures:
        state.lineart_notice = _LINEART_FALLBACK_NOTICE.format(reason=failures[0])


@app.post("/api/session/{session_id}/generate", dependencies=[Depends(bridge.require_studio_origin)])
def generate_board(session_id: str, layout: Optional[ArtLayout] = None,
                   enig: Optional[bool] = None, surface_finish: Optional[SurfaceFinish] = None,
                   reset_board: bool = False) -> JSONResponse:
    """Fill only missing artwork. A failed second side must not replace the first."""
    state = _get_session(session_id)
    try:
        config = (_layout_config(state, layout) if layout else
                  state.config.model_copy(update={"vector_engine": "native_image"}))
        if reset_board and layout == "white_relief":
            config = config.model_copy(update={
                "board_shape": BoardShapeMode.ROUNDED_RECT, "board_height_mm": 0.,
                "corner_radius_mm": 3., "hole_preset": HolePreset.NONE, "hole_gold_ring": False,
                "shape_lanyard_ear": False, "frame_style": FrameStyle.NONE, "shape_fit": "smart",
            })
        if layout and state.config.back_mode == BackSideMode.SINGLE_IMAGE:
            # Keep the dormant reverse-side settings for a later switch back.
            config = config.model_copy(update={
                "back_craft_mode": state.config.back_craft_mode,
                "back_mask_color": state.config.back_mask_color,
                "back_silk_color": state.config.back_silk_color,
                "back_title": state.config.back_title,
                "back_subtitle": state.config.back_subtitle,
            })
        if surface_finish is None and enig is not None:
            surface_finish = SurfaceFinish.ENIG if enig else SurfaceFinish.OSP
        if layout and surface_finish is not None:
            config = config.model_copy(update={
                "craft_mode": (CraftMode.MASK_SILK_ONLY if surface_finish == SurfaceFinish.OSP
                               else CraftMode.MASK_SILK_ENIG),
                "surface_finish": surface_finish,
            })
        updated = replace(state, config=config)
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return _commit_preview(state, updated, prepare_lines=True)


def _edit_frame(state: SessionState, side: str) -> Optional[EditFrame]:
    bottom = side == "bottom"
    rgb = _back_source(state.config, state.back_rgb, state.bottom_gold_mask_raw) if bottom else state.rgb
    if rgb is None:
        return None
    return artwork_frame(
        state.output.layers.board, state.config, rgb, bottom=bottom,
        alpha=None if bottom else state.source_alpha, has_custom_shape=state.custom_shape_mask is not None,
    )


@app.get("/api/session/{session_id}/edits.png")
def read_edits(session_id: str, side: Literal["top", "bottom"] = "top") -> Response:
    state = _get_session(session_id)
    mirror = side == "bottom" and state.output.mirrored_back
    if mirror:
        side = "top"
    pixels = state.top_edits if side == "top" else state.bottom_edits
    if pixels is None:
        pixels = np.full(state.output.layers.board_mask.shape, 128, dtype=np.uint8)
    else:
        origin = getattr(state, f"{side}_edit_frame")
        current = _edit_frame(state, side)
        if origin is not None and current is not None:
            pixels = project_line_edits(pixels, origin, current, state.output.layers.board)
    return _art_response(pixels[:, ::-1] if mirror else pixels)


@app.post("/api/session/{session_id}/edits", dependencies=[Depends(bridge.require_studio_origin)])
def apply_edits(
    session_id: str, side: Literal["top", "bottom"] = "top", file: UploadFile = File(...),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    if getattr(state, f"{side}_gold_mask_raw") is None:
        raise HTTPException(422, "请先生成或导入该面的线稿。")
    raw = file.file.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise HTTPException(413, "局部修改图层过大。")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as img:
            if img.mode != "L" or img.is_animated or max(img.size) > 4096:
                raise ValueError("Invalid edit plane")
            pixels = np.array(img)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "局部修改需要长边不超过 4096 像素的单通道 PNG。") from exc
    if np.any((pixels != 0) & (pixels != 128) & (pixels != 255)):
        raise HTTPException(422, "局部修改仅允许添加、保留、擦除三种灰度值。")
    changes = pixels if np.any(pixels != 128) else None
    return _commit_preview(state, replace(state, **{
        f"{side}_edits": changes,
        f"{side}_edit_frame": _edit_frame(state, side) if changes is not None else None,
    }))


@app.delete("/api/session/{session_id}/edits", dependencies=[Depends(bridge.require_studio_origin)])
def clear_edits(session_id: str, side: Literal["top", "bottom"] = "top") -> JSONResponse:
    state = _editable_face(session_id, side)
    return _commit_preview(state, replace(state, **{f"{side}_edits": None, f"{side}_edit_frame": None}))


def _art_size(state: SessionState) -> tuple[int, int]:
    board = state.output.layers.board
    scale = 2048 / max(board.width_mm, board.height_mm)
    return max(1, round(board.width_mm * scale)), max(1, round(board.height_mm * scale))


def _art_response(pixels: np.ndarray) -> Response:
    return Response(encode_png_bytes(pixels), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/session/{session_id}/source.png")
def source_image(session_id: str, side: Literal["top", "bottom"] = "top") -> Response:
    state = _get_session(session_id)
    if side == "bottom" and state.output.mirrored_back:
        return _art_response(state.rgb[:, ::-1])
    source = state.rgb if side == "top" else state.back_rgb
    if source is None:
        raise HTTPException(404, "请先导入背面原图。")
    return _art_response(source)


def _codex_face(session_id: str, side: str, revision: int) -> tuple[SessionState, np.ndarray]:
    _restore_link(session_id)
    state = _get_session(session_id)
    if revision != state.revision:
        raise HTTPException(409, "原工程已更新，请重新获取当前版本的原图。")
    if side == "bottom" and state.output.mirrored_back:
        raise HTTPException(422, "背面跟随正面镜像，请对正面原图进行精绘。")
    source = state.rgb if side == "top" else state.back_rgb
    if source is None:
        raise HTTPException(422, "这面没有独立原图，请先导入背面图。")
    return state, source


@app.get("/api/session/{session_id}/codex-source.png", dependencies=[Depends(bridge.require_studio_origin)])
def codex_source_image(session_id: str, revision: int, side: Literal["top", "bottom"] = "top") -> Response:
    """Return the oriented, full-frame session original without a board crop or brush overlay."""
    state, source = _codex_face(session_id, side, revision)
    response = _art_response(source)
    if SESSIONS.get(session_id) is not state:
        raise HTTPException(409, "导出过程中原工程已更新，请重新获取原图。")
    response.headers["X-GoldTrace-Revision"] = str(revision)
    return response


def _review_args(state: SessionState, side: str) -> tuple:
    if not _ink_available(state, side):
        raise HTTPException(422, "当前面没有可核对的 Codex 精绘母稿。")
    source = state.rgb if side == "top" else state.back_rgb
    drawing = getattr(state, f"{side}_gold_mask_raw")
    frame = _edit_frame(state, side)
    if frame is None:
        raise HTTPException(422, "当前面缺少独立原图。")
    return ink_guard_args(source, drawing, state.output.layers.board, frame, state.config, side)


@app.get("/api/session/{session_id}/ink-check.png")
def check_ink(
    session_id: str, revision: int = Query(..., ge=1), side: Literal["top", "bottom"] = "top",
) -> Response:
    """Review the undistorted original and master used by this exact revision."""
    state = _get_session(session_id)
    if revision != state.revision:
        raise HTTPException(409, "工程已更新，请重新打开核对图。")
    if side == "bottom" and state.output.mirrored_back:
        side = "top"
    from .source_guard import review_sheet
    try:
        data = _artifact(state, ("detail", side), lambda: review_sheet(*_review_args(state, side)))
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    if SESSIONS.get(session_id) is not state or state.revision != revision:
        raise HTTPException(409, "工程已更新，请重新打开核对图。")
    return Response(data, media_type="image/png", headers={
        "Cache-Control": "no-store", "X-GoldTrace-Revision": str(revision),
    })


def _codex_line_mask(file: UploadFile | bytes, source: np.ndarray, *, strip_watermark: bool = False) -> np.ndarray:
    """Keep black ink and antialiased edges, rejecting blank pages and color artwork."""
    rgb, _ = _read_codex_image(file)
    longest = max(rgb.shape[:2])
    step = max(1, longest // 1024)
    if np.mean(np.ptp(rgb[::step, ::step], axis=2) > 16) > .005:
        raise HTTPException(422, "请上传 Antigravity/Codex 生成的白底黑色线稿，不能使用彩色原图。")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if strip_watermark:
        from .source_guard import strip_corner_watermark
        gray = strip_corner_watermark(gray)
    dark = np.count_nonzero(gray < 128)
    paper = np.count_nonzero(gray >= 232)
    if dark < max(8, gray.size * .0001) or paper < gray.size * .55 or dark + paper < gray.size * .82:
        raise HTTPException(422, "请上传黑线清晰、白底干净的线稿，不能是空白图、灰阶照片或大面积实色。")

    # A Codex redraw uses the full original frame. The native imported-mask
    # path registers small offsets against that image. Keep its input above
    # the 2200 px 4x-superresolution threshold and bound raster memory.
    height, width = source.shape[:2]
    target = min(3072, max(2200, longest))
    scale = target / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    if size == gray.shape[::-1]:
        return gray
    interpolation = cv2.INTER_AREA if longest > target else cv2.INTER_CUBIC
    return cv2.resize(gray, size, interpolation=interpolation)


def _codex_drawing(
    base: ProcessConfig, source: np.ndarray, file: UploadFile | bytes, side: Literal["top", "bottom"],
    mode: CodexMode, zones: Optional[str],
) -> tuple[ProcessConfig, np.ndarray]:
    """Validate a face and its alignment settings before any rendering or session write."""
    try:
        if zones is not None and len(zones) > 4096:
            raise ValueError("zones too large")
        regions = [] if zones is None else _INK_ZONES.validate_python(json.loads(zones), strict=True)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, "校正区域须为最多 12 个带 kind 和 rect 的归一化矩形。") from exc
    redraw = _original_ink(source) is None
    mask = _codex_line_mask(file, source, strip_watermark=redraw)
    config = _codex_config(base, mode)
    if side == "bottom":
        config.back_mode = BackSideMode.CUSTOM_IMAGE
    # Preserve the old drawing and its brush master in the source session.
    # The new drawing keeps the layout and brush edits. Local corrections
    # belonged to the previous strokes, so reset them on the replaced face.
    config = config.model_copy(update={
        f"{side}_gold_mask_mode": "lineart",
        f"{side}_color_line_mode": "registered" if redraw else "master",
        f"{side}_color_line_pins": (),
        f"{side}_ink_guard": "balanced" if redraw else "off",
        f"{side}_ink_zones": regions if redraw else [],
        f"{side}_gold_mask_polarity": "dark_on_light",
        f"{side}_gold_mask_declutter": 0.,
        f"{side}_gold_mask_threshold": .5,
    })
    return config, mask


def _codex_response(state: SessionState, side: Literal["top", "bottom"]) -> JSONResponse:
    summary = _session_summary(state)
    if state.config.color_print_only(bottom=side == "bottom"):
        summary["codex_notice"] = "线稿已保存在新工程。当前面是纯彩印 OSP，开启沉金或改用白板黑线后才会显示。"
    elif not _proof_specs(state, side):
        summary["codex_notice"] = "线稿已保存，当前面没有可见矢量线条，请检查工艺、裁图和擦除记录。"
    return JSONResponse(summary, headers={"Cache-Control": "no-store"})


async def _require_codex_pair(request: Request) -> None:
    """Scalar file parameters expose only the last duplicate; inspect the complete form."""
    parts = (await request.form()).multi_items()
    file_parts = [name for name, value in parts if isinstance(value, StarletteUploadFile)]
    fields = set(file_parts)
    if len(fields) != len(file_parts):
        raise HTTPException(422, "上传的文件字段不可重复。")
    allowed_optional = {"front_spot_gold", "back_spot_gold", "front_silk_mask", "back_silk_mask", "shape_mask"}
    required = fields - allowed_optional
    front = {"front", "front_ink"}
    if required not in (front, front | {"back", "back_ink"}):
        raise HTTPException(422, "请为每面各上传一张原图和一张线稿，不可重复或缺失。")
    allowed_query = {
        "mode", "front_zones", "back_zones",
        "board_shape", "mask_color", "silk_color",
        "shading_mode", "shading_strength", "lanyard_ear",
        "enable_copper_emboss", "front_focus_rect", "back_focus_rect",
    }
    keys = [name for name, _ in request.query_params.multi_items()]
    if len(keys) != len(set(keys)) or not set(keys) <= allowed_query:
        raise HTTPException(422, "请核对制板工艺、板型和正背面的参数。")


def _parse_focus_rect_param(raw: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not raw:
        return None
    try:
        vals = json.loads(raw)
        if not isinstance(vals, list) or len(vals) != 4:
            raise ValueError
        x0, y0, x1, y1 = (float(v) for v in vals)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError
        return (x0, y0, x1, y1)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "focus_rect 须为 [x0, y0, x1, y1] 归一化矩形。") from exc


@app.post("/api/codex-create", dependencies=[Depends(bridge.require_studio_origin), Depends(_require_codex_pair)])
def create_codex_board(
    front: UploadFile = File(...), front_ink: UploadFile = File(...),
    back: Optional[UploadFile] = File(None), back_ink: Optional[UploadFile] = File(None),
    front_spot_gold: Optional[UploadFile] = File(None), back_spot_gold: Optional[UploadFile] = File(None),
    front_silk_mask: Optional[UploadFile] = File(None), back_silk_mask: Optional[UploadFile] = File(None),
    shape_mask: Optional[UploadFile] = File(None),
    mode: CodexMode = "osp", front_zones: Optional[str] = None, back_zones: Optional[str] = None,
    board_shape: Optional[str] = None, mask_color: Optional[str] = None, silk_color: Optional[str] = None,
    shading_mode: Optional[str] = None, shading_strength: Optional[int] = None,
    lanyard_ear: Optional[bool] = None, enable_copper_emboss: Optional[bool] = None,
    front_focus_rect: Optional[str] = None, back_focus_rect: Optional[str] = None,
) -> JSONResponse:
    """Create a board with one full preview, publishing only the finished session."""
    if back is None and back_zones is not None:
        raise HTTPException(422, "单图背面跟随正面镜像，请只指定正面校正区域。")
    front_bytes = _codex_bytes(front)
    rgb, alpha = _read_codex_image(front_bytes)
    config = _new_codex_config(rgb, dual=back is not None)
    front_ink_bytes = _codex_bytes(front_ink)
    config, top = _codex_drawing(config, rgb, front_ink_bytes, "top", mode, front_zones)
    back_bytes = back_ink_bytes = None
    rear = bottom = None
    if back is not None and back_ink is not None:
        back_bytes = _codex_bytes(back)
        rear, _ = _read_codex_image(back_bytes)
        back_ink_bytes = _codex_bytes(back_ink)
        config, bottom = _codex_drawing(config, rear, back_ink_bytes, "bottom", "keep", back_zones)
    overrides: dict[str, Any] = {}
    if board_shape is not None:
        try:
            overrides["board_shape"] = BoardShapeMode(board_shape)
        except ValueError as exc:
            raise HTTPException(422, f"不支持的板型: {board_shape}") from exc
    if mask_color is not None:
        try:
            overrides["mask_color"] = MaskColor(mask_color)
        except ValueError as exc:
            raise HTTPException(422, f"不支持的阻焊颜色: {mask_color}") from exc
    if silk_color is not None:
        try:
            overrides["silk_color"] = SilkColor(silk_color)
        except ValueError as exc:
            raise HTTPException(422, f"不支持的字符颜色: {silk_color}") from exc
    if shading_mode is not None:
        if shading_mode not in ("none", "cel_duo", "four_tone", "halftone", "hatching"):
            raise HTTPException(422, f"不支持的阴影模式: {shading_mode}")
        overrides["mono_shading_mode"] = shading_mode
    if shading_strength is not None:
        if not 0 <= int(shading_strength) <= 100:
            raise HTTPException(422, "阴影强度须在 0 至 100 之间。")
        overrides["mono_shading_strength"] = int(shading_strength)
    if lanyard_ear is not None:
        overrides["shape_lanyard_ear"] = bool(lanyard_ear)
    if enable_copper_emboss is not None:
        overrides["color_copper_emboss"] = bool(enable_copper_emboss)
    f_focus = _parse_focus_rect_param(front_focus_rect)
    if f_focus is not None:
        overrides["top_focus_rect"] = f_focus
    b_focus = _parse_focus_rect_param(back_focus_rect)
    if b_focus is not None:
        overrides["bottom_focus_rect"] = b_focus
    if overrides:
        config = config.model_copy(update=overrides)
    def _opt_gray(upload: Optional[UploadFile]) -> Optional[np.ndarray]:
        if upload is None:
            return None
        img, _ = _read_codex_image(_codex_bytes(upload))
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    custom_shape = None
    if shape_mask is not None:
        custom_shape = decode_shape_mask(_codex_bytes(shape_mask))
    state = SessionState(
        session_id=uuid.uuid4().hex[:16], filename=front.filename or "artwork.png",
        rgb=rgb, source_alpha=alpha, config=config, output=None,
        top_gold_mask_raw=top, top_gold_mask_name=_CODEX_LINE_NAME,
        back_rgb=rear, back_filename=(back.filename or "back_artwork.png") if back else None,
        bottom_gold_mask_raw=bottom, bottom_gold_mask_name=_CODEX_LINE_NAME if back else None,
        top_spot_gold_mask_raw=_opt_gray(front_spot_gold),
        bottom_spot_gold_mask_raw=_opt_gray(back_spot_gold),
        top_silk_fill_mask_raw=_opt_gray(front_silk_mask),
        bottom_silk_fill_mask_raw=_opt_gray(back_silk_mask),
        custom_shape_mask=custom_shape,
        custom_shape_name=_safe_filename(shape_mask.filename, "shape_mask.png") if shape_mask is not None else None,
    )
    _prepare_preview(state, prepare_lines=False)
    response = _codex_response(state, "bottom" if back else "top")
    _put_session(state)
    from .ink_reuse import remember
    remember(state, front_bytes, front_ink_bytes, back_bytes, back_ink_bytes, mode)
    return response


@app.post("/api/session/{session_id}/codex-lineart",
          dependencies=[Depends(bridge.require_studio_origin), Depends(_require_one_artwork)])
def import_codex_lineart(
    session_id: str, revision: int, file: UploadFile = File(...),
    side: Literal["top", "bottom"] = "top", mode: CodexMode = "keep",
    zones: Optional[str] = None,
) -> JSONResponse:
    """Fork a session only after the selected mask has rendered successfully."""
    state, source = _codex_face(session_id, side, revision)
    config, mask = _codex_drawing(state.config, source, file, side, mode, zones)
    updated = replace(
        state, session_id=uuid.uuid4().hex[:16], revision=1, config=config, codex_source=False,
        top_region_overrides=(), bottom_region_overrides=(),
        top_selection_mask=None, bottom_selection_mask=None,
        top_selection_undo=[], bottom_selection_undo=[],
        top_hotreload=None, bottom_hotreload=None,
        **{f"{side}_gold_mask_raw": mask, f"{side}_gold_mask_name": _CODEX_LINE_NAME,
           f"{side}_local_lineart": False},
    )
    _prepare_preview(updated, prepare_lines=False)
    with _SESSIONS_LOCK:
        if SESSIONS.get(session_id) is not state or state.revision != revision:
            raise HTTPException(409, "精绘期间原工程已更新，请重新获取当前版本的原图。")
        response = _codex_response(updated, side)
        # Keep the source in the bounded session cache even after a slow redraw.
        SESSIONS.move_to_end(session_id)
        _put_session(updated)
    return response


def _board_original(state: SessionState, side: str, *, fallback_to_front: bool = False) -> np.ndarray:
    cfg = state.config
    board = state.output.layers.board
    has_custom_shape = state.custom_shape_mask is not None
    src = state.rgb
    if side == "bottom":
        if state.output.mirrored_back:
            return _board_original(state, "top")[:, ::-1]
        source = _back_source(cfg, state.back_rgb, state.bottom_gold_mask_raw)
        if source is not None:
            standalone = state.back_rgb is None
            src, _ = _position_back_layers(
                board, cfg, source, state.bottom_gold_mask_raw,
                has_custom_shape=has_custom_shape, standalone=standalone,
            )
            return _fit_back_rgb(src, board.width_px, board.height_px)
        if not fallback_to_front:
            raise HTTPException(422, "背面没有独立原图，可手动刷选区域。")
    if should_fit_shape(cfg, has_custom_shape=has_custom_shape, board=board, rgb=src):
        src, _ = fit_artwork(board, cfg, src, state.top_gold_mask_raw, alpha=state.source_alpha)
    return _fit_back_rgb(src, board.width_px, board.height_px)


@app.get("/api/session/{session_id}/select-region")
def select_artwork_region(
    session_id: str, x: float = Query(ge=0, le=1), y: float = Query(ge=0, le=1),
    side: Literal["top", "bottom"] = "top", tolerance: float = Query(1.0, ge=.4, le=1.8),
) -> Response:
    state = _get_session(session_id)
    inside = state.output.layers.board_mask
    if side == "bottom":
        inside = inside[:, ::-1]
    selection, method = select_region(_board_original(state, side), inside, x, y, tolerance)
    response = _art_response(selection)
    response.headers["X-Selection-Method"] = method
    return response


@app.get("/api/session/{session_id}/artwork")
def read_artwork(session_id: str, side: Literal["top", "bottom"] = "top") -> Response:
    state = _get_session(session_id)
    mirror = side == "bottom" and state.output.mirrored_back
    pixels = getattr(state, _art_key(state.config, "top" if mirror else side))
    width, height = _art_size(state)
    if pixels is None:
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
    elif pixels.shape[:2] != (height, width):
        pixels = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    return _art_response(pixels[:, ::-1] if mirror else pixels)


@app.post("/api/session/{session_id}/artwork", dependencies=[Depends(bridge.require_studio_origin)])
def save_artwork(session_id: str, file: UploadFile = File(...),
                 side: Literal["top", "bottom"] = "top") -> JSONResponse:
    state = _editable_face(session_id, side)
    if side == "bottom" and state.output.mirrored_back:
        raise HTTPException(422, "当前背面随正面镜像。请编辑正面，或先导入独立背图或线稿。")
    key = _art_key(state.config, side)
    raw = file.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "区域修改图层过大。")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if image.mode != "RGBA" or image.is_animated or max(image.size) > 2048:
                raise ValueError("区域改色需要长边不超过 2048 像素的 RGBA 图。")
            board_w, board_h = _art_size(state)
            if abs(image.width * board_h - image.height * board_w) > 4096:
                raise ValueError("区域图层比例与板框不符，请重新打开编辑器。")
            pixels = np.array(image)
        validate_artwork(pixels, color=key.endswith("_color_art"))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, str(exc)) from exc
    auto_card = (
        side == "bottom" and state.config.board_shape.value in _CARD_LABELS
        and (state.config.back_mode == BackSideMode.AUTO_CARD_BACK or (
            state.config.back_mode == BackSideMode.AUTO and not state.output.mirrored_back
            and state.back_rgb is None and state.bottom_gold_mask_raw is None
        ))
    )
    if not auto_card and not key.endswith("_color_art") and getattr(state, side + "_gold_mask_raw") is None:
        raise HTTPException(422, "普通工艺请先生成线稿。")
    changes = pixels if np.any(pixels[..., 3]) else None
    return _commit_preview(state, replace(state, **{key: changes}))


@app.delete("/api/session/{session_id}/artwork", dependencies=[Depends(bridge.require_studio_origin)])
def reset_artwork(session_id: str, side: Literal["top", "bottom"] = "top") -> JSONResponse:
    state = _editable_face(session_id, side)
    return _commit_preview(state, replace(state, **{_art_key(state.config, side): None}))


@app.get("/api/session/{session_id}/project")
def save_project(session_id: str) -> Response:
    state = _get_session(session_id)
    try:
        data = dump_project(state)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    stem = _safe_project_name(state.filename)
    return Response(data, media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="{stem}.gtpcb"', "Cache-Control": "no-store",
    })


@app.post("/api/project", dependencies=[Depends(bridge.require_studio_origin)])
def open_project(file: UploadFile = File(...)) -> JSONResponse:
    raw, _ = _read_bounded_upload(file, max_bytes=128 * 1024 * 1024)
    return _open_project_bytes(raw)


def _open_project_bytes(data: bytes, sample_craft: Optional[CraftMode] = None,
                        layout: Optional[ArtLayout] = None, *, single_image_demo: bool = False,
                        linked_session: Optional[str] = None) -> JSONResponse:
    try:
        fields = load_project(data)
        state = SessionState(session_id=linked_session or uuid.uuid4().hex[:16], output=None, **fields)
        # The bundled single-image samples predate automatic two-sided artwork.
        # Preserve an explicit card back in projects opened by the user.
        if single_image_demo:
            state.config.back_mode = BackSideMode.SINGLE_IMAGE
        # A legacy project stores strokes in its saved board view. Capture that
        # view before a demo shortcut changes the shape or the original crop.
        unregistered = [side for side in ("top", "bottom")
                        if getattr(state, f"{side}_edits") is not None
                        and getattr(state, f"{side}_edit_frame") is None]
        if unregistered and layout and layout != "white_relief":
            state.output = _run_session(state, state.config)
            for side in unregistered:
                setattr(state, f"{side}_edit_frame", _edit_frame(state, side))
            unregistered.clear()
        if layout:
            state.config = _layout_config(state, layout)
        elif sample_craft in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
            state.config.craft_mode = sample_craft
            state.config.mask_color = state.config.back_mask_color = MaskColor.WHITE
            state.config.silk_color = state.config.back_silk_color = SilkColor.BLACK
            state.config.subtractive_style = "unified"
            state.config.enable_copper_silhouette = False
            state.config.surface_finish = (SurfaceFinish.OSP if sample_craft == CraftMode.MASK_SILK_ONLY
                                           else SurfaceFinish.ENIG)
        state.output = _run_session(state, state.config)
        for side in unregistered:
            setattr(state, f"{side}_edit_frame", _edit_frame(state, side))
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    _put_session(state)
    return JSONResponse(_session_summary(state))


@app.get("/api/session/{session_id}/lineart.png")
def download_lineart(
    session_id: str, request: Request, side: Literal["top", "bottom"] = Query(default="top"),
    corrected: bool = False, revision: Optional[int] = Query(default=None, ge=1),
) -> Response:
    state = _get_session(session_id)
    mirror = side == "bottom" and state.output.mirrored_back
    source = "top" if mirror else side
    suffix = "lineart"
    if corrected:
        from .source_guard import guard_ink
        if revision != state.revision:
            raise HTTPException(409, "图稿版本已更新，请刷新后下载。")
        if getattr(state.config, f"{source}_ink_guard") == "off":
            raise HTTPException(422, "当前面未启用精绘校正，请下载原稿。")

        def _build_corrected() -> bytes:
            mask_c, report = guard_ink(*_review_args(state, source))
            if not report["checked"]:
                raise HTTPException(422, "当前面未启用精绘校正，请下载原稿。")
            return encode_png_bytes(mask_c[:, ::-1] if mirror else mask_c)

        data = _artifact(state, ("lineart_corrected", side, mirror), _build_corrected)
        suffix = "corrected"
        return _etag_response(
            data, "image/png", request,
            extra_headers={"Content-Disposition": f'attachment; filename="GoldTrace_{side}_{suffix}.png"'},
        )

    mask = getattr(state, f"{source}_gold_mask_raw")
    if mask is None:
        raise HTTPException(status_code=404, detail="当前面没有可保存的线稿。")
    data = encode_png_bytes(mask[:, ::-1] if mirror else mask)
    return _etag_response(
        data, "image/png", request,
        extra_headers={"Content-Disposition": f'attachment; filename="GoldTrace_{side}_{suffix}.png"'},
    )


@app.post("/api/session/{session_id}/upload-gold-mask", dependencies=[Depends(bridge.require_studio_origin)])
def upload_gold_mask(
    session_id: str, side: Literal["top", "bottom"] = Query(default="top"),
    file: UploadFile = File(...),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    mask, _, safe_name = _read_upload_named(file)
    return _set_lineart(state, side, mask, safe_name or f"{side}_gold_mask.png")


@app.delete("/api/session/{session_id}/gold-mask", dependencies=[Depends(bridge.require_studio_origin)])
def clear_gold_mask(
    session_id: str, side: Literal["top", "bottom"] = Query(default="top"),
) -> JSONResponse:
    return _set_lineart(_editable_face(session_id, side), side, None, None)


_EXAMPLES = {
    "ink": "01_双面线稿_OSP",
    "color": "02_双面彩图_彩印沉金",
    "miku": "03_初音未来_随图异形",
    "frieren": "04_芙莉莲_随图异形",
    "badge": "双孔工牌_自动取景",
}
_CODEX_EXAMPLES = {
    "trace-a": "A", "trace-b": "B",
    "registered-badge": "双图工牌_贴合原图",
    "corrected-badge": "双图工牌_整稿对位",
}


@app.post("/api/demo", dependencies=[Depends(bridge.require_studio_origin)])
def load_demo(fine: bool = False, craft: Optional[CraftMode] = None,
              layout: Optional[ArtLayout] = None, example: Optional[str] = None) -> JSONResponse:
    if example in _CODEX_EXAMPLES:
        sample = ROOT_DIR.parent / "Codex精绘实测" / (_CODEX_EXAMPLES[example] + ".gtpcb")
        if not sample.is_file():
            raise HTTPException(404, "这台机器没有安装该校样，请打开本地保存的项目。")
        return _open_project_bytes(sample.read_bytes(), sample_craft=craft)
    if example is not None:
        name = _EXAMPLES.get(example)
        if not name:
            raise HTTPException(404, "没有这个测试样例。")
        sample = ROOT_DIR.parent / "六图实测" / (name + ".gtpcb")
        if not sample.is_file():
            raise HTTPException(404, "未找到本机样例，请用「打开项目」导入。")
        return _open_project_bytes(sample.read_bytes(), sample_craft=craft,
                                   single_image_demo=example in ("miku", "frieren"))
    if layout == "auto_silhouette":
        sample = ROOT_DIR.parent / "异形板" / "星轨月蛾.gtpcb"
        if not sample.is_file():
            raise HTTPException(404, "请导入透明图，点击随图异形。")
        return _open_project_bytes(sample.read_bytes(), single_image_demo=True)
    if fine or layout:
        sample = ROOT_DIR.parent / "双面示例" / "GoldTrace_Jeanne_Fitted.gtpcb"
        if sample.is_file():
            return _open_project_bytes(sample.read_bytes(), sample_craft=craft, layout=layout)
    rgb = _generate_demo_artwork()
    cfg, _ = analyze_and_recommend(rgb)
    cfg.craft_mode = CraftMode.COLOR_SILK_ENIG
    cfg.frame_style = FrameStyle.SSR_ORNATE
    output = process_artwork(rgb, cfg, mode="preview")
    sid = uuid.uuid4().hex[:16]
    state = SessionState(
        session_id=sid,
        filename="GoldTrace_Demo_Emblem.png",
        rgb=rgb,
        config=cfg,
        output=output,
        revision=1,
    )
    _put_session(state)
    return JSONResponse(_session_summary(state))


@app.post("/api/session/{session_id}/process", dependencies=[Depends(bridge.require_studio_origin)])
def reprocess_session(session_id: str, config: ProcessConfig, prepare_lines: bool = False) -> JSONResponse:
    state = _get_session(session_id)
    if state.config.back_mode == BackSideMode.SINGLE_IMAGE and "back_mode" not in config.model_fields_set:
        config = config.model_copy(update={"back_mode": BackSideMode.SINGLE_IMAGE})
    # Older clients omit pin fields. An explicit empty list clears one face,
    # while the hidden reverse image retains its own settings in single mode.
    if "top_color_line_pins" not in config.model_fields_set:
        config.top_color_line_pins = state.config.top_color_line_pins
    if config.back_mode == BackSideMode.SINGLE_IMAGE or "bottom_color_line_pins" not in config.model_fields_set:
        config.bottom_color_line_pins = state.config.bottom_color_line_pins
    for side in ("top", "bottom"):
        parked = side == "bottom" and config.back_mode == BackSideMode.SINGLE_IMAGE
        for field in (f"{side}_ink_guard", f"{side}_ink_zones"):
            if parked or field not in config.model_fields_set:
                setattr(config, field, getattr(state.config, field))
    return _commit_preview(state, replace(state, config=config), prepare_lines=prepare_lines)


@app.post("/api/session/{session_id}/preset/{preset_id}", dependencies=[Depends(bridge.require_studio_origin)])
def apply_preset_endpoint(session_id: str, preset_id: StylePreset) -> JSONResponse:
    state = _get_session(session_id)
    cfg = apply_preset_to_config(preset_id, base=state.config)
    return _commit_preview(state, replace(state, config=cfg))


@app.get("/api/session/{session_id}/render")
def render_view_endpoint(
    session_id: str,
    request: Request,
    view: str = Query(default="composite"),
    side: Literal["top", "bottom"] = Query(default="top"),
    light_angle: float = Query(default=35.0),
) -> Response:
    state = _get_session(session_id)
    q_angle = round(float(light_angle) * 2.0) / 2.0

    def _build_render() -> bytes:
        if view == "original":
            h, w = state.output.layers.board_mask.shape
            orig = _board_original(state, side, fallback_to_front=True)
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = orig
            rgba[:, :, 3] = state.output.layers.board_mask[:, ::-1] if side == "bottom" else state.output.layers.board_mask
            return encode_png_bytes(rgba)
        img = render_layer_view(state.output, view=view, light_angle_deg=q_angle, side=side)
        return encode_png_bytes(img)

    data = _artifact(state, ("render", view, side, q_angle), _build_render)
    return _etag_response(data, "image/png", request)


@app.get("/api/session/{session_id}/proof.png")
def proof_view(
    session_id: str, side: Literal["top", "bottom"],
    x0: float, y0: float, x1: float, y1: float, width: int = Query(1320, ge=1, le=2200),
    color: bool = False, materials: bool = False, rev: Optional[int] = None, revision: Optional[int] = None,
) -> Response:
    state = _get_session(session_id)
    if any(version is not None and version != state.revision for version in (rev, revision)):
        raise HTTPException(409, "工程已更新，请刷新后重新查看校样。")
    rect = (x0, y0, x1, y1)
    if (not np.isfinite(rect).all() or x1 - x0 < 0.001 or y1 - y0 < 0.001
            or max(map(abs, rect)) > 10000 or width * (y1 - y0) / (x1 - x0) > 2600):
        raise HTTPException(422, "请调整校样区域或缩放比例。")
    data = _artifact(state, ("proof", side, rect, width, color, materials),
                     lambda: _proof_bytes(state, side, rect, width, color, materials))
    return Response(data, media_type="image/png", headers={
        "Cache-Control": "no-store", "X-GoldTrace-Revision": str(state.revision),
    })


def _proof_bytes(
    state: SessionState, side: Literal["top", "bottom"], rect: tuple[float, float, float, float],
    width: int, color: bool, materials: bool,
) -> bytes:
    layers = state.output.layers
    config = state.output.config
    bottom = side == "bottom"
    independent = bottom and config.back_craft_mode != "same"
    craft = CraftMode(config.back_craft_mode) if independent else config.craft_mode
    if color and materials:
        raise HTTPException(422, "彩印和普通工艺校样不能同时启用。")
    if materials and craft not in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
        raise HTTPException(422, "当前面不使用普通阻焊和丝印工艺。")
    specs = _proof_specs(state, side)
    if not specs and not (materials and layers.native_images.get(2 if bottom else 1)):
        raise HTTPException(404, "当前面尚未生成原生矢量线稿。")
    try:
        silk = SILK_PALETTES[config.back_silk_color if independent else config.silk_color]
        if materials:
            palette = MASK_PALETTES[config.back_mask_color if independent else config.mask_color]
            data = render_materials(
                layers, side, rect, width, mask=palette["fr4_mask"], copper=palette["copper_mask"],
                silk=silk, metal=FINISH_PALETTES[config.surface_finish]["base"],
            )
        else:
            underlay = None
            metal = FINISH_PALETTES[config.surface_finish]["base"] if config.surface_finish == SurfaceFinish.HASL else None
            if color:
                rgba = layers.bottom_color_silk_rgba if bottom else layers.top_color_silk_rgba
                if rgba is None:
                    raise HTTPException(404, "当前面没有彩印图层。")
                underlay = proof_underlay(layers, config, bottom, rect, width, metal=metal)
            data = render_specs(
                specs, layers.board.width_mm, side, rect, width, underlay=underlay,
                silk_color=silk if _silk_lineart(state, side) else None, metal=metal,
            )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return data


@app.get("/api/session/{session_id}/vectors")
def get_vectors_endpoint(
    session_id: str,
    side: Literal["top", "bottom"] = Query(default="top"),
) -> JSONResponse:
    state = _get_session(session_id)
    board = state.output.layers.board
    src_lines = state.output.layers.bottom_gold_polylines if side == "bottom" else state.output.layers.gold_polylines
    polys = []
    for p in src_lines:
        pts = np.round(p.points_mm, 3).tolist()
        polys.append({
            "pts": pts,
            "w": round(p.width_mm, 3),
            "tier": p.tier,
            "closed": bool(p.closed),
        })
    return JSONResponse({
        "side": side,
        "width_mm": board.width_mm,
        "height_mm": board.height_mm,
        "count": len(polys),
        "polylines": polys,
    })


def _final_project(state: SessionState, name: str) -> bytes:
    return _artifact(state, ("epro", name), lambda: _validated_project(state, name))


def _validated_project(state: SessionState, name: str) -> bytes:
    try:
        output = _get_export_output(state, state.config)
        data = export_epro_bytes(output.layers, output.config, name)
        result = validate_epro_bytes(data, min_spacing_mm=output.config.min_copper_spacing_mm,
                                     edge_clearance_mm=output.config.edge_clearance_mm)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    if not result["valid"]:
        raise HTTPException(422, "工程检查失败：" + "，".join(map(str, result["errors"])))
    if result["stats"]["slots"] != len(output.layers.board.cutouts_mm):
        raise HTTPException(422, "工程中的贯穿槽数量与当前板型不一致，已停止导出。")
    with _SESSIONS_LOCK:
        if SESSIONS.get(state.session_id) is not state:
            raise HTTPException(409, "导出期间图稿已变更，请重新导出当前版本。")
    return data


@app.get("/api/bridge/extension")
def extension_download() -> FileResponse:
    extension = ROOT_DIR / "eda-extension" / "goldtrace-local-import_v1.0.1.eext"
    if not extension.is_file():
        raise HTTPException(404, "未找到嘉立创 EDA 导入扩展文件。")
    return FileResponse(extension, filename=extension.name, media_type="application/octet-stream")


@app.post("/api/session/{session_id}/send-to-eda", dependencies=[Depends(bridge.require_studio_origin)])
def send_to_eda(session_id: str) -> dict[str, str]:
    state = _get_session(session_id)
    stem = _safe_project_name(state.filename)
    return bridge.enqueue(stem, _final_project(state, stem))



class RegionSelectRequest(BaseModel):
    side: Literal["top", "bottom"] = "top"
    nx: float = Field(ge=0.0, le=1.0)
    ny: float = Field(ge=0.0, le=1.0)
    mode: SelectMode = "enclosed"
    tolerance: float = Field(default=22.0, ge=5.0, le=60.0)
    op: CombineOp = "replace"
    global_similar: bool = False


class RegionCreateRequest(BaseModel):
    side: Literal["top", "bottom"] = "top"
    action: RegionAction = "solid_gold"
    name: Optional[str] = None


class RegionPatchRequest(BaseModel):
    side: Literal["top", "bottom"] = "top"
    enabled: Optional[bool] = None
    action: Optional[RegionAction] = None
    name: Optional[str] = None


_ACTION_LABELS = {
    "solid_gold": "整体沉金",
    "line_only": "仅留金线",
    "suppress": "屏蔽沉金",
}


def _side_rgb_and_mask(state: SessionState, side: Literal["top", "bottom"]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    rgb = state.rgb if side == "top" else state.back_rgb
    if rgb is None:
        raise HTTPException(status_code=422, detail="当前面没有原图，请先导入图片。")
    mask = state.top_gold_mask_raw if side == "top" else state.bottom_gold_mask_raw
    return rgb, mask


@app.post("/api/session/{session_id}/region-select", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_select(session_id: str, req: RegionSelectRequest) -> JSONResponse:
    state = _editable_face(session_id, req.side)
    rgb, lineart = _side_rgb_and_mask(state, req.side)
    sel_attr = f"{req.side}_selection_mask"
    undo_attr = f"{req.side}_selection_undo"
    with state._selection_lock:
        cur = getattr(state, sel_attr)
        undo_stack: list[Optional[np.ndarray]] = getattr(state, undo_attr)
        undo_stack.append(cur.copy() if cur is not None else None)
        if len(undo_stack) > 20:
            del undo_stack[:-20]

        incoming, stats = select_region_mask(
            rgb, lineart, req.nx, req.ny,
            mode=req.mode, tolerance=req.tolerance, global_similar=req.global_similar,
        )
        merged = combine_selection_masks(cur, incoming, req.op)
        has_sel = bool(np.any(merged > 127))
        setattr(state, sel_attr, merged if has_sel else None)
        pixels = int(np.count_nonzero(merged > 127))
        total = max(1, int(merged.shape[0] * merged.shape[1]))
        can_undo = len(undo_stack) > 0
    return JSONResponse({
        "has_selection": has_sel,
        "pixels": pixels,
        "area_pct": round(pixels * 100.0 / total, 2),
        "can_undo": can_undo,
        "click_stats": stats,
    })


@app.get("/api/session/{session_id}/region-selection.png")
def api_region_selection_png(
    session_id: str, side: Literal["top", "bottom"] = Query(default="top"),
) -> Response:
    state = _get_session(session_id)
    with state._selection_lock:
        mask = getattr(state, f"{side}_selection_mask")
        snapshot = mask.copy() if mask is not None else None
    if snapshot is None or not np.any(snapshot > 127):
        raise HTTPException(status_code=404, detail="当前无选区。")
    return Response(
        render_selection_overlay_png(snapshot),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


class RegionBrushRequest(BaseModel):
    side: Literal["top", "bottom"] = "top"
    mode: Literal["add", "erase"] = "add"
    radius_px: int = Field(default=16, ge=2, le=160)
    points: list[list[float]] = Field(min_length=1, max_length=2000)


@app.post("/api/session/{session_id}/region-selection/brush", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_selection_brush(session_id: str, req: RegionBrushRequest) -> JSONResponse:
    state = _editable_face(session_id, req.side)
    rgb, _ = _side_rgb_and_mask(state, req.side)
    sel_attr = f"{req.side}_selection_mask"
    undo_attr = f"{req.side}_selection_undo"
    with state._selection_lock:
        cur = getattr(state, sel_attr)
        undo_stack: list[Optional[np.ndarray]] = getattr(state, undo_attr)
        undo_stack.append(cur.copy() if cur is not None else None)
        if len(undo_stack) > 20:
            del undo_stack[:-20]
        merged, stats = apply_brush_strokes(
            cur, rgb.shape[:2], req.points, mode=req.mode, radius_px=req.radius_px,
        )
        has_sel = bool(np.any(merged > 127))
        setattr(state, sel_attr, merged if has_sel else None)
        pixels = int(np.count_nonzero(merged > 127))
        total = max(1, int(merged.shape[0] * merged.shape[1]))
        can_undo = len(undo_stack) > 0
    return JSONResponse({
        "has_selection": has_sel,
        "pixels": pixels,
        "area_pct": round(pixels * 100.0 / total, 2),
        "can_undo": can_undo,
        "brush_stats": stats,
    })


@app.post("/api/session/{session_id}/region-selection/undo", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_selection_undo(
    session_id: str, side: Literal["top", "bottom"] = Query(default="top"),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    with state._selection_lock:
        undo_stack: list[Optional[np.ndarray]] = getattr(state, f"{side}_selection_undo")
        prev = undo_stack.pop() if undo_stack else None
        setattr(state, f"{side}_selection_mask", prev)
        pixels = int(np.count_nonzero(prev > 127)) if prev is not None else 0
        can_undo = len(undo_stack) > 0
    return JSONResponse({
        "has_selection": pixels > 0,
        "pixels": pixels,
        "can_undo": can_undo,
    })


@app.delete("/api/session/{session_id}/region-selection", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_selection_clear(
    session_id: str, side: Literal["top", "bottom"] = Query(default="top"),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    with state._selection_lock:
        setattr(state, f"{side}_selection_mask", None)
        getattr(state, f"{side}_selection_undo").clear()
    return JSONResponse({"has_selection": False, "pixels": 0, "can_undo": False})


@app.post("/api/session/{session_id}/regions", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_create(session_id: str, req: RegionCreateRequest) -> JSONResponse:
    state = _editable_face(session_id, req.side)
    sel_attr = f"{req.side}_selection_mask"
    ov_attr = f"{req.side}_region_overrides"
    undo_attr = f"{req.side}_selection_undo"
    with state._selection_lock:
        mask = getattr(state, sel_attr)
        mask_copy = mask.copy() if mask is not None else None
    if mask_copy is None or not np.any(mask_copy > 127):
        raise HTTPException(status_code=422, detail="请先在画布上点选一个区域。")
    overrides = tuple(getattr(state, ov_attr))
    if len(overrides) >= _MAX_REGIONS:
        raise HTTPException(status_code=400, detail=f"单面区域图层数量已达上限（{_MAX_REGIONS} 个）。")
    idx = len(overrides) + 1
    default_name = f"区域 {idx} - {_ACTION_LABELS[req.action]}"
    name = (req.name or "").strip()[:80] or default_name
    new_ov = RegionOverride(
        id=new_region_id(),
        name=name,
        action=req.action,
        enabled=True,
        mask=mask_copy,
    )
    updated = replace(
        state,
        **{
            ov_attr: (*overrides, new_ov),
            sel_attr: None,
            undo_attr: [],
        },
    )
    return _commit_preview(state, updated)


@app.patch("/api/session/{session_id}/regions/{region_id}", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_patch(session_id: str, region_id: str, req: RegionPatchRequest) -> JSONResponse:
    state = _editable_face(session_id, req.side)
    ov_attr = f"{req.side}_region_overrides"
    overrides = tuple(getattr(state, ov_attr))
    found = False
    new_items: list[RegionOverride] = []
    for ov in overrides:
        if ov.id == region_id:
            found = True
            new_items.append(replace(
                ov,
                enabled=bool(req.enabled) if req.enabled is not None else ov.enabled,
                action=req.action if req.action is not None else ov.action,
                name=req.name.strip()[:80] if (req.name is not None and req.name.strip()) else ov.name,
            ))
        else:
            new_items.append(ov)
    if not found:
        raise HTTPException(status_code=404, detail="找不到指定的区域图层。")
    return _commit_preview(state, replace(state, **{ov_attr: tuple(new_items)}))


@app.delete("/api/session/{session_id}/regions/{region_id}", dependencies=[Depends(bridge.require_studio_origin)])
def api_region_delete(
    session_id: str, region_id: str, side: Literal["top", "bottom"] = Query(default="top"),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    ov_attr = f"{side}_region_overrides"
    overrides = tuple(getattr(state, ov_attr))
    filtered = tuple(ov for ov in overrides if ov.id != region_id)
    if len(filtered) == len(overrides):
        raise HTTPException(status_code=404, detail="找不到指定的区域图层。")
    return _commit_preview(state, replace(state, **{ov_attr: filtered}))


@app.post("/api/session/{session_id}/open-lineart", dependencies=[Depends(bridge.require_studio_origin)])
def api_open_external_lineart(
    session_id: str,
    side: Literal["top", "bottom"] = Query(default="top"),
    launch: bool = Query(default=True),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    rgb, mask = _side_rgb_and_mask(state, side)
    if mask is None:
        raise HTTPException(status_code=422, detail="请先提取或导入当前面的线稿，再使用外部画图热重载。")
    watch, launched = prepare_external_lineart(session_id, side, mask, launch=launch)
    setattr(state, f"{side}_hotreload", watch)
    return JSONResponse({"path": watch.path, "launched": launched})


@app.get("/api/session/{session_id}/lineart-watch")
def api_watch_external_lineart(
    session_id: str,
    side: Literal["top", "bottom"] = Query(default="top"),
) -> JSONResponse:
    state = _editable_face(session_id, side)
    watch_attr = f"{side}_hotreload"
    watch: Optional[HotReloadWatch] = getattr(state, watch_attr)
    if watch is None:
        return JSONResponse({"changed": False, "path": None})
    changed, new_gray, updated_watch = poll_external_lineart(watch)
    if not changed or new_gray is None:
        setattr(state, watch_attr, updated_watch)
        return JSONResponse({"changed": False, "path": updated_watch.path})
    if side == "top":
        updated = replace(
            state,
            top_gold_mask_raw=new_gray,
            top_gold_mask_name=state.top_gold_mask_name or "External_Edited_Lineart.png",
            top_hotreload=updated_watch,
        )
    else:
        updated = replace(
            state,
            bottom_gold_mask_raw=new_gray,
            bottom_gold_mask_name=state.bottom_gold_mask_name or "External_Edited_Lineart.png",
            bottom_hotreload=updated_watch,
        )
    resp = _commit_preview(state, updated)
    payload = json.loads(resp.body.decode("utf-8"))
    return JSONResponse({"changed": True, "path": updated_watch.path, "session": payload})


@app.get("/api/session/{session_id}/export/epro")
def export_epro_endpoint(session_id: str) -> Response:
    state = _get_session(session_id)
    stem = _safe_project_name(state.filename)
    # Distinguish the replacement download from an older colliding board.
    # Preserve the established filename for unrelated exports.
    framed = any(check.name in ("图稿与金框净距", "板框与铜图外框净距")
                 for check in state.output.layers.drc_report.checks)
    suffix = "_GoldTrace_4-12" if framed else ""
    return Response(
        content=_final_project(state, stem),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{stem}{suffix}_EasyEDA_Pro.epro"',
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/session/{session_id}/export/gerber", dependencies=[Depends(bridge.require_studio_origin)])
def export_gerber_endpoint(session_id: str, config: Optional[ProcessConfig] = None) -> Response:
    state = _get_session(session_id)
    use_cfg = config or state.config
    export_out = _get_export_output(state, use_cfg)
    proj = _safe_project_name(state.filename)
    zip_bytes = export_gerber_zip(export_out.layers, export_out.config, project_name=proj)
    validation = validate_gerber_zip(zip_bytes)
    has_color = export_out.layers.top_color_silk_rgba is not None or export_out.layers.bottom_color_silk_rgba is not None
    suffix = "Gerber_ColorReference" if has_color else "Gerber"
    headers = {
        "Content-Disposition": f'attachment; filename="{proj}_{suffix}.zip"',
        "X-Gerber-Valid": "true" if validation.get("valid") else "false",
    }
    return Response(content=zip_bytes, media_type="application/zip", headers=headers)


@app.post("/api/session/{session_id}/export/artpack", dependencies=[Depends(bridge.require_studio_origin)])
def export_artpack_endpoint(session_id: str, config: Optional[ProcessConfig] = None) -> Response:
    state = _get_session(session_id)
    use_cfg = config or state.config
    export_out = _get_export_output(state, use_cfg)
    proj = _safe_project_name(state.filename)
    preview_rgba = render_pcb_preview(export_out.layers, export_out.config, light_angle_deg=35.0, side="top")
    preview_png = encode_png_bytes(preview_rgba)
    zip_bytes = export_svg_and_png_zip(export_out.layers, export_out.config, preview_png_bytes=preview_png, project_name=proj)
    headers = {
        "Content-Disposition": f'attachment; filename="{proj}_SVG_EasyEDA_Pack.zip"',
    }
    return Response(content=zip_bytes, media_type="application/zip", headers=headers)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
