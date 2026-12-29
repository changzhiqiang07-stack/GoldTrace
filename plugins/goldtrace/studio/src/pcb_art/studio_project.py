"""Portable .gtpcb projects with lossless pixels and an optional millimetre outline."""

from __future__ import annotations

import json
import re
import stat
import struct
import zlib
from io import BytesIO
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from .models import ProcessConfig
from .outline_import import validate_outline
from .region_polish import RegionOverride

if TYPE_CHECKING:
    from .server import SessionState
    from .shape_fit import EditFrame


_MAX_ARCHIVE = 128 * 1024 * 1024
_MAX_MANIFEST = 64 * 1024
_MAX_PIXELS = 32_000_000
_MAX_DECODED = 256 * 1024 * 1024
_MAX_REGIONS = 64
_OUTLINE_PATH = "assets/custom_shape_mask.f64"
_MAX_OUTLINE_BYTES = 1024 * 1024
_NAME_FIELDS = ("filename", "back_filename", "top_gold_mask_name", "bottom_gold_mask_name", "custom_shape_name")
_FLAGS = ("top_local_lineart", "bottom_local_lineart")
_CHANNELS = {
    "rgb": (3,),
    "back_rgb": (3,),
    "top_gold_mask_raw": (1, 3),
    "bottom_gold_mask_raw": (1, 3),
    "source_alpha": (1,),
    "custom_shape_mask": (1, 3),
    "top_silk_fill_mask_raw": (1, 3),
    "bottom_silk_fill_mask_raw": (1, 3),
    "top_edits": (1,),
    "bottom_edits": (1,),
    "top_color_art": (4,),
    "bottom_color_art": (4,),
    "top_material_art": (4,),
    "bottom_material_art": (4,),
}
_MANIFEST_KEYS = {"format", "version", "config", "assets", *_NAME_FIELDS, *_FLAGS}
_EDIT_FRAMES = ("top_edit_frame", "bottom_edit_frame")


def _read_frame(values: object, *, allow_rotation: bool = True) -> EditFrame | None:
    if values is None:
        return None
    if (not isinstance(values, (list, tuple)) or len(values) not in (4, 5)
            or not all(type(n) in (int, float) and abs(n) <= 1e6 for n in values[:4])
            or min(values[2:4]) < 1e-6):
        raise ValueError("局部修改的图稿位置或比例无效。")
    x, y, width, height = map(float, values[:4])
    if len(values) == 4:
        return x, y, width, height
    if not allow_rotation or type(values[4]) is not int or values[4] != 90:
        raise ValueError("局部修改的图稿旋转角度无效。")
    return x, y, width, height, 90


def _display_name(value: str | None, *, saving: bool) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("工程素材名称格式无效。")
    if saving:
        value = value.replace("\\", "/").split("/")[-1]
    if (not value.strip(" .") or len(value) > 255
            or re.search(r'[\\/:*?"<>|\x00-\x1f]', value)):
        raise ValueError("工程素材只能使用文件名。")
    return value


def _pixel_cost(key: str, width: int, height: int, channels: int) -> int:
    if channels not in _CHANNELS[key]:
        raise ValueError("工程图层通道类型不匹配。")
    if min(width, height) < 1 or max(width, height) > 16_384 or width * height > _MAX_PIXELS:
        raise ValueError("工程单张图片长边不能超过 16384 像素，总像素不能超过 3200 万。")
    return width * height * channels


def _check_assets(assets: dict[str, np.ndarray], flags: dict[str, bool]) -> None:
    if "rgb" not in assets:
        raise ValueError("工程缺少正面图稿。")
    if "source_alpha" in assets and assets["source_alpha"].shape != assets["rgb"].shape[:2]:
        raise ValueError("透明度图层和正面图稿尺寸不一致。")
    if flags["top_local_lineart"] and "top_gold_mask_raw" not in assets:
        raise ValueError("工程缺少正面本地线稿。")
    if flags["bottom_local_lineart"] and not {"back_rgb", "bottom_gold_mask_raw"} <= assets.keys():
        raise ValueError("工程缺少背面图稿或本地线稿。")
    for key in ("top_edits", "bottom_edits"):
        mask = assets.get(key)
        if mask is not None and np.any((mask != 0) & (mask != 128) & (mask != 255)):
            raise ValueError("局部修改图层仅允许 0、128、255 三个灰度值。")
    for name, pixels in assets.items():
        if name.endswith("_art"):
            validate_artwork(pixels, color=name.endswith("_color_art"))


def validate_artwork(pixels: np.ndarray, *, color: bool) -> None:
    levels = (0, 200, 255) if color else (0, 10, 11, 20, 21, 30, 31, 40)
    if pixels.ndim != 3 or pixels.shape[2] != 4 or max(pixels.shape[:2]) > 2048:
        raise ValueError("区域修改应为长边不超过 2048 像素的 RGBA 图。")
    if not np.isin(pixels[..., 3], levels).all():
        raise ValueError("区域颜色与当前工艺不匹配。")


def dump_project(state: SessionState) -> bytes:
    """Save original RGB, alpha, supplied masks, predicted linework and brush edits."""
    names = {key: _display_name(getattr(state, key), saving=True) for key in _NAME_FIELDS}
    flags = {key: getattr(state, key) for key in _FLAGS}
    assets: dict[str, np.ndarray] = {}
    decoded_size = 0
    vector = False
    for key in _CHANNELS:
        pixels = getattr(state, key, None)
        if pixels is None:
            continue
        if key == "custom_shape_mask" and isinstance(pixels, np.ndarray) and pixels.dtype == np.float64:
            validate_outline(pixels)
            if pixels.nbytes > _MAX_OUTLINE_BYTES:
                raise ValueError("精确板框数据过大。")
            vector = True
            assets[key] = pixels
            continue
        if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim not in (2, 3):
            raise ValueError("工程素材必须是 8 位灰度或 RGB 图片。")
        channels = 1 if pixels.ndim == 2 else pixels.shape[2]
        if pixels.ndim == 3 and channels not in (3, 4):
            raise ValueError("工程图片通道数无效。")
        decoded_size += _pixel_cost(key, pixels.shape[1], pixels.shape[0], channels)
        if decoded_size > _MAX_DECODED:
            raise ValueError("工程解码后的图片总量超过 256 MiB。")
        assets[key] = pixels
    _check_assets(assets, flags)
    manifest = {
        "format": "GoldTrace", "version": 2 if vector else 1, "assets": list(assets),
        "config": state.config.model_dump(mode="json"), **names, **flags,
    }
    # Keep a saved, pending Codex source visibly distinct from finished artwork.
    # Ordinary projects and completed redraws retain their original file format.
    if getattr(state, "codex_source", False) and "top_gold_mask_raw" not in assets:
        manifest["codex_source"] = True
    frames = {key: _read_frame(getattr(state, key, None)) for key in _EDIT_FRAMES}
    if any(frames.values()):
        # Upgrade only a project with a brush master drawn on a rotated image.
        rotated = any(frame is not None and len(frame) == 5 for frame in frames.values())
        manifest.update(version=4 if rotated else 3, **frames)
    region_assets: dict[str, np.ndarray] = {}
    top_regions = list(getattr(state, "top_region_overrides", None) or ())
    bottom_regions = list(getattr(state, "bottom_region_overrides", None) or ())
    if len(top_regions) > _MAX_REGIONS or len(bottom_regions) > _MAX_REGIONS:
        raise ValueError(f"单面区域图层数量不能超过 {_MAX_REGIONS} 个。")
    if top_regions or bottom_regions:
        def _pack_regions(side: str, items: list[RegionOverride]) -> list[dict[str, Any]]:
            nonlocal decoded_size
            packed: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for idx, ov in enumerate(items):
                rid = str(ov.id).strip()
                if not rid or rid in seen_ids:
                    raise ValueError("区域图层 ID 缺失或重复。")
                seen_ids.add(rid)
                mask_u8 = (np.asarray(ov.mask, dtype=np.uint8) > 127).astype(np.uint8) * 255
                if mask_u8.ndim != 2:
                    raise ValueError("区域蒙版必须是单通道灰度图。")
                h, w = mask_u8.shape
                if min(w, h) < 1 or max(w, h) > 16_384 or w * h > _MAX_PIXELS:
                    raise ValueError("区域蒙版尺寸超出限制。")
                decoded_size += w * h
                if decoded_size > _MAX_DECODED:
                    raise ValueError("工程解码后的图片总量超过 256 MiB。")
                asset_path = f"assets/region_{side}_{idx}.png"
                region_assets[asset_path] = mask_u8
                packed.append({
                    "id": rid,
                    "name": str(ov.name)[:80],
                    "action": str(ov.action),
                    "enabled": bool(ov.enabled),
                    "asset": asset_path,
                })
            return packed
        manifest.update(
            version=5,
            **frames,
            top_region_overrides=_pack_regions("top", top_regions),
            bottom_region_overrides=_pack_regions("bottom", bottom_regions),
        )
    if not names["filename"] or any(type(value) is not bool for value in flags.values()):
        raise ValueError("工程名称或线稿状态无效。")
    raw = json.dumps(manifest, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(raw) > _MAX_MANIFEST:
        raise ValueError("工程清单超过大小限制。")
    output = BytesIO()
    # PNG is already compressed. Store each file once, without source metadata or paths.
    with ZipFile(output, "w", ZIP_STORED) as archive:
        archive.writestr("manifest.json", raw)
        for key, pixels in assets.items():
            if vector and key == "custom_shape_mask":
                # Pairs of little-endian millimetre coordinates. Never embed the source Gerber.
                archive.writestr(_OUTLINE_PATH, pixels.astype("<f8", copy=False).tobytes())
                continue
            with archive.open(f"assets/{key}.png", "w") as destination:
                Image.fromarray(pixels).save(destination, format="PNG", compress_level=3)
            if output.tell() > _MAX_ARCHIVE:
                raise ValueError("工程包超过 128 MiB。")
        for rpath, rmask in region_assets.items():
            with archive.open(rpath, "w") as destination:
                Image.fromarray(rmask, mode="L").save(destination, format="PNG", compress_level=3)
            if output.tell() > _MAX_ARCHIVE:
                raise ValueError("工程包超过 128 MiB。")
    if output.tell() > _MAX_ARCHIVE:
        raise ValueError("工程包超过 128 MiB。")
    return output.getvalue()


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("工程清单包含重复字段。")
    return obj


def _read_zip_entry(archive: ZipFile, name: str, max_bytes: int) -> bytes:
    """Safely read a ZIP entry enforcing declared and actual uncompressed byte limits."""
    info = archive.getinfo(name)
    if info.file_size < 0 or info.file_size > max_bytes:
        raise ValueError("工程条目大小超出限制。")
    with archive.open(info, "r") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes or len(data) != info.file_size:
        raise ValueError("工程条目实际解压大小与文件头不符。")
    return data


def _read_png_checked(data: bytes, allowed_channels: tuple[int, ...], decoded_size: int) -> tuple[np.ndarray, int]:
    """Validate PNG header and pixel budget before a single decode."""
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR" or data[24] != 8:
        raise ValueError("工程素材必须是 8 位 PNG。")
    width, height = struct.unpack_from(">II", data, 16)
    channels = {0: 1, 2: 3, 6: 4}.get(data[25], 0)
    if channels not in allowed_channels:
        raise ValueError("工程图层通道类型不匹配。")
    if min(width, height) < 1 or max(width, height) > 16_384 or width * height > _MAX_PIXELS:
        raise ValueError("工程单张图片长边不能超过 16384 像素，总像素不能超过 3200 万。")
    next_size = decoded_size + width * height * channels
    if next_size > _MAX_DECODED:
        raise ValueError("工程解码后的图片总量超过 256 MiB。")
    with Image.open(BytesIO(data), formats=["PNG"]) as image:
        if getattr(image, "is_animated", False) or image.size != (width, height) or image.mode not in ("L", "RGB", "RGBA"):
            raise ValueError("工程图片格式无效。")
        arr = np.array(image, dtype=np.uint8)
    return arr, next_size


def _read_project(archive: ZipFile) -> dict:
    entries = archive.infolist()
    allowed = {"manifest.json", _OUTLINE_PATH, *(f"assets/{key}.png" for key in _CHANNELS)}
    region_pat = re.compile(r"^assets/region_(?:top|bottom)_[0-9]{1,3}\.png$")
    files = {entry.filename for entry in entries}
    region_files = {name for name in files if region_pat.fullmatch(name)}
    if len(entries) != len(files) or not (files - region_files) <= allowed or "manifest.json" not in files:
        raise ValueError("工程包缺少清单，或包含未知、重复的文件。")
    for entry in entries:
        if (entry.orig_filename != entry.filename or entry.flag_bits & 1
                or stat.S_ISLNK(entry.external_attr >> 16)
                or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
            raise ValueError("工程包包含不支持的文件类型。")
    if (archive.getinfo("manifest.json").file_size > _MAX_MANIFEST
            or sum(entry.file_size for entry in entries) > _MAX_ARCHIVE):
        raise ValueError("工程包内容过大。")

    manifest = json.loads(
        _read_zip_entry(archive, "manifest.json", _MAX_MANIFEST).decode("utf-8"),
        object_pairs_hook=_unique_keys,
    )
    if (not isinstance(manifest, dict) or manifest.get("format") != "GoldTrace"
            or type(manifest.get("version")) is not int or manifest["version"] not in (1, 2, 3, 4, 5)):
        raise ValueError("无法识别工程格式或版本。")
    codex_source = manifest.pop("codex_source", False)
    if type(codex_source) is not bool:
        raise ValueError("待精绘状态无效。")
    required = _MANIFEST_KEYS.union(_EDIT_FRAMES) if manifest["version"] >= 3 else _MANIFEST_KEYS
    if manifest["version"] >= 5:
        required = required.union({"top_region_overrides", "bottom_region_overrides"})
    if set(manifest) != required:
        raise ValueError("工程清单字段无效。")
    frames = {key: _read_frame(manifest.get(key), allow_rotation=manifest["version"] >= 4)
              for key in _EDIT_FRAMES}
    keys = manifest["assets"]
    if (not isinstance(keys, list) or not all(isinstance(key, str) and key in _CHANNELS for key in keys)
            or len(keys) != len(set(keys)) or "rgb" not in keys):
        raise ValueError("工程素材与清单不一致。")
    paths = {key: f"assets/{key}.png" for key in keys}
    if manifest["version"] == 2 or (manifest["version"] >= 3 and _OUTLINE_PATH in files):
        if "custom_shape_mask" not in keys:
            raise ValueError("工程缺少精确板框。")
        paths["custom_shape_mask"] = _OUTLINE_PATH
    expected_region_files: set[str] = set()
    if manifest["version"] >= 5:
        for rkey in ("top_region_overrides", "bottom_region_overrides"):
            entries_meta = manifest.get(rkey)
            if not isinstance(entries_meta, list) or len(entries_meta) > _MAX_REGIONS:
                raise ValueError("工程区域图层清单无效。")
            seen_ids: set[str] = set()
            for item in entries_meta:
                if (not isinstance(item, dict)
                        or type(item.get("id")) is not str or not item["id"].strip()
                        or item["id"] in seen_ids
                        or type(item.get("name")) is not str
                        or type(item.get("enabled")) is not bool
                        or item.get("action") not in ("solid_gold", "line_only", "suppress")
                        or not isinstance(item.get("asset"), str)
                        or not region_pat.fullmatch(item["asset"])
                        or item["asset"] in expected_region_files):
                    raise ValueError("工程区域蒙版元数据或路径无效。")
                seen_ids.add(item["id"])
                expected_region_files.add(item["asset"])
    if files != {"manifest.json", *paths.values(), *expected_region_files}:
        raise ValueError("工程素材与清单不一致。")
    names = {key: _display_name(manifest[key], saving=False) for key in _NAME_FIELDS}
    flags = {key: manifest[key] for key in _FLAGS}
    if not names["filename"] or any(type(value) is not bool for value in flags.values()):
        raise ValueError("工程名称或线稿状态无效。")
    config = manifest["config"]
    if not isinstance(config, dict) or not config.keys() <= ProcessConfig.model_fields.keys() | {"shadow_strength"}:
        raise ValueError("工程包含未知设置。")
    try:
        parsed_config = ProcessConfig.model_validate_json(json.dumps(config, allow_nan=False), strict=True)
    except ValueError as exc:
        raise ValueError("工程工艺参数无效。") from exc

    assets: dict[str, np.ndarray] = {}
    decoded_size = 0
    for key in keys:
        if paths[key] == _OUTLINE_PATH:
            raw_outline = _read_zip_entry(archive, _OUTLINE_PATH, _MAX_OUTLINE_BYTES)
            if len(raw_outline) % 16 or not 48 <= len(raw_outline) <= _MAX_OUTLINE_BYTES:
                raise ValueError("工程的精确板框数据长度异常。")
            coords = np.frombuffer(raw_outline, dtype="<f8")
            profile = coords.reshape(-1, 2).astype(np.float64, copy=True)
            validate_outline(profile)
            assets[key] = profile
            continue
        data = _read_zip_entry(archive, paths[key], _MAX_ARCHIVE)
        arr, decoded_size = _read_png_checked(data, _CHANNELS[key], decoded_size)
        assets[key] = arr
    _check_assets(assets, flags)
    if codex_source and "top_gold_mask_raw" in assets:
        raise ValueError("待精绘原图不能同时包含正面线稿。")
    loaded_regions: dict[str, tuple[RegionOverride, ...]] = {
        "top_region_overrides": (),
        "bottom_region_overrides": (),
    }
    if manifest["version"] >= 5:
        for rkey in ("top_region_overrides", "bottom_region_overrides"):
            items_out: list[RegionOverride] = []
            for item in manifest[rkey]:
                rdata = _read_zip_entry(archive, item["asset"], _MAX_ARCHIVE)
                rmask_raw, decoded_size = _read_png_checked(rdata, (1, 3, 4), decoded_size)
                if rmask_raw.ndim == 3:
                    rmask_raw = rmask_raw[:, :, 0]
                rmask = (rmask_raw > 127).astype(np.uint8) * 255
                items_out.append(RegionOverride(
                    id=item["id"],
                    name=item["name"][:80] or "区域",
                    action=item["action"],
                    enabled=item["enabled"],
                    mask=rmask,
                ))
            loaded_regions[rkey] = tuple(items_out)
    return {"config": parsed_config, "codex_source": codex_source, **names, **flags, **frames,
            **loaded_regions, **{key: assets.get(key) for key in _CHANNELS}}


def load_project(data: bytes) -> dict:
    """Read a fixed-layout archive in memory, without following supplied paths."""
    if not isinstance(data, bytes) or len(data) > _MAX_ARCHIVE:
        raise ValueError("工程包无效或超过 128 MiB。")
    # A project has a bounded set of short entries and no archive comment.
    # Bound directory parsing before ZipFile constructs its in-memory index.
    if (not data.startswith(b"PK\x03\x04") or data[-22:-18] != b"PK\x05\x06"
            or int.from_bytes(data[-10:-6], "little") > _MAX_MANIFEST):
        raise ValueError("请选择有效的 GoldTrace .gtpcb 工程包。")
    try:
        with ZipFile(BytesIO(data)) as archive:
            return _read_project(archive)
    except (BadZipFile, OSError, RuntimeError, SyntaxError, EOFError, UnicodeError,
            OverflowError, struct.error, zlib.error, Image.DecompressionBombError, json.JSONDecodeError) as exc:
        raise ValueError("工程文件已损坏或无法解析。") from exc
