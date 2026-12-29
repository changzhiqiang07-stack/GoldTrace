from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
import threading
from typing import Dict, Literal, Optional, Tuple
import math
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely.geometry import LineString, Point, Polygon
from shapely.affinity import scale as scale_geometry
from shapely.prepared import prep

from .ai_extractor import (
    align_gold_mask_to_artwork,
    extract_centerline_polylines,
    extract_region_outline_polylines,
    process_custom_gold_mask,
)
from .art_templates import BADGE_ASPECT
from .card_layout import build_card_back
from .color_craft import (
    _background,
    _lettering,
    _medallion,
    _moat,
    _print_halo,
    _raster,
    _raster_coverage,
    apply_back_side,
    apply_color_silk_top,
    artwork_frame_paths,
    render_pbr_metal_map,
)
from .drc import _geometry_masks, _halo, build_board_geometry, compose_and_enforce_drc
from .gerber_export import _mirror_x_polylines, _outline_loops
from .frame_clearance import CopperArtwork, MIN_BOARD_GAP, clear_decoration, image_board_gap, minimum_clearance, required_gap
from .gold_lines import extract_gold_lines
from .native_area import image_area_mm2
from .outline_import import outline_size
from .open_frame import front_materials
from .print_ink import fitted_coverage, image_coverage, preview_underlay
from .registered_gold import Pins, board_pins, registered_gold_image
from .ink_spacing import InkPlan, make_plan
from .models import (
    BackSideMode,
    BoardGeometry,
    BoardShapeMode,
    GoldPolyline,
    CraftMode,
    DRCCheckItem,
    FrameStyle,
    GoldLineResult,
    InkGuardMode,
    InkZone,
    ManufacturingLayers,
    MaskColor,
    PRESET_OVERRIDES,
    ProcessConfig,
    SegmentationResult,
    SilkColor,
    StylePreset,
    SurfaceFinish,
)
from .segmentation import recommend_auto_config, segment_image_to_layers
from .shapes import build_shaped_board_geometry
from .shape_fit import EditFrame, artwork_frame, back_trim, fit_artwork, project_line_edits, should_fit_shape
from .region_polish import apply_mono_shading_to_layers
from .vector_image import (
    EasyEDAImageSpec,
    MM_TO_MIL,
    _mirror_board_mm_for_upright_bottom,
    build_subtractive_noncolor_layers,
    build_ultrafine_lineart_native_image,
    decompose_4tone_native_images,
    sharpen_4x_anime,
)


# Realistic PCB physical material palettes (RGB tuples)
MASK_PALETTES: Dict[MaskColor, Dict[str, Tuple[int, int, int]]] = {
    MaskColor.BLACK: {
        "fr4_mask": (18, 20, 25),
        "copper_mask": (44, 49, 59),
        "silk": (244, 246, 250),
    },
    MaskColor.BLUE: {
        "fr4_mask": (11, 42, 108),
        "copper_mask": (32, 84, 168),
        "silk": (246, 248, 252),
    },
    MaskColor.GREEN: {
        "fr4_mask": (12, 68, 41),
        "copper_mask": (34, 118, 72),
        "silk": (246, 248, 250),
    },
    MaskColor.RED: {
        "fr4_mask": (126, 18, 24),
        "copper_mask": (176, 46, 52),
        "silk": (248, 248, 250),
    },
    MaskColor.WHITE: {
        "fr4_mask": (242, 243, 239),
        "copper_mask": (212, 215, 221),
        "silk": (26, 28, 34),
    },
    MaskColor.PURPLE: {
        "fr4_mask": (44, 16, 68),
        "copper_mask": (84, 44, 122),
        "silk": (246, 246, 252),
    },
    MaskColor.YELLOW: {
        "fr4_mask": (172, 134, 16),
        "copper_mask": (214, 178, 54),
        "silk": (24, 24, 26),
    },
}

FINISH_PALETTES: Dict[SurfaceFinish, Dict[str, Tuple[int, int, int]]] = {
    SurfaceFinish.ENIG: {
        "base": (224, 186, 94),
        "shadow": (176, 136, 52),
        "highlight": (255, 245, 196),
    },
    SurfaceFinish.HASL: {
        "base": (198, 204, 214),
        "shadow": (146, 152, 164),
        "highlight": (248, 251, 255),
    },
    SurfaceFinish.OSP: {
        "base": (226, 152, 122),
        "shadow": (176, 106, 80),
        "highlight": (255, 218, 198),
    },
}

BARE_FR4_RGB = (158, 172, 116)

SILK_PALETTES: Dict[SilkColor, Tuple[int, int, int]] = {
    SilkColor.WHITE: (245, 247, 250),
    SilkColor.BLACK: (24, 26, 32),
    SilkColor.RED: (212, 46, 46),
    SilkColor.BLUE: (36, 108, 224),
    SilkColor.YELLOW: (244, 198, 52),
}


def _should_invert_silk_tone(mask_color: MaskColor, silk_color: SilkColor) -> bool:
    """Return True when chosen silkscreen ink is darker than the base soldermask."""
    mr, mg, mb = MASK_PALETTES[mask_color]["fr4_mask"]
    sr, sg, sb = SILK_PALETTES[silk_color]
    return (0.299 * sr + 0.587 * sg + 0.114 * sb) < (0.299 * mr + 0.587 * mg + 0.114 * mb)


@dataclass
class PipelineOutput:
    config: ProcessConfig
    segmentation: SegmentationResult
    gold_lines: GoldLineResult
    layers: ManufacturingLayers
    elapsed_ms: float
    top_mask_polarity: Optional[str] = None
    bottom_mask_polarity: Optional[str] = None
    mirrored_back: bool = False
    top_ink_report: Optional[dict] = None
    bottom_ink_report: Optional[dict] = None


def ink_guard_args(
    source: np.ndarray, drawing: np.ndarray, board: BoardGeometry,
    frame: EditFrame, config: ProcessConfig, side: Literal["top", "bottom"],
) -> tuple[np.ndarray, np.ndarray, float, InkGuardMode, list[dict]]:
    """Use the same original-image scale for the review sheet and production."""
    # For a quarter turn the source X direction runs along the board Y axis.
    span_mm = frame[3] * board.height_mm if len(frame) == 5 else frame[2] * board.width_mm
    gray = drawing.copy() if drawing.ndim == 2 else cv2.cvtColor(drawing, cv2.COLOR_RGB2GRAY)
    zones = [zone.model_dump() if isinstance(zone, InkZone) else zone
             for zone in getattr(config, f"{side}_ink_zones")]
    return source, gray, span_mm / gray.shape[1], getattr(config, f"{side}_ink_guard"), zones


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes (PNG/JPG/WEBP/BMP) into clean uint8 RGB."""
    return decode_rgba_bytes(data)[0]


def decode_rgba_bytes(data: bytes) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return white-composited RGB and the original, oriented opacity plane."""
    with Image.open(BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, rgba).convert("RGB")
            return np.asarray(composited, dtype=np.uint8), np.asarray(rgba.getchannel("A"))
        alpha = np.asarray(img.convert("RGBA").getchannel("A")) if "transparency" in img.info else None
        return np.asarray(img.convert("RGB"), dtype=np.uint8), alpha


def decode_shape_mask(data: bytes) -> np.ndarray:
    """Use the silhouette for cutout PNGs, luminance for opaque templates."""
    rgb, alpha = decode_rgba_bytes(data)
    if alpha is not None and np.any(alpha < 128):
        return alpha
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def encode_png_bytes(image: np.ndarray) -> bytes:
    """Encode RGB or RGBA uint8 numpy array to PNG bytes."""
    mode = "RGBA" if image.ndim == 3 and image.shape[2] == 4 else (
        "RGB" if image.ndim == 3 else "L"
    )
    buf = BytesIO()
    Image.fromarray(image, mode=mode).save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def resize_working_image(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize RGB image so its longest side does not exceed max_dim."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return rgb.copy()
    scale = max_dim / float(longest)
    new_w = max(64, int(round(w * scale)))
    new_h = max(64, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def apply_preset_to_config(preset: StylePreset, base: Optional[ProcessConfig] = None) -> ProcessConfig:
    data = (base or ProcessConfig()).model_dump()
    data["preset"] = preset
    for k, v in PRESET_OVERRIDES.get(preset, {}).items():
        data[k] = v
    return ProcessConfig(**data)


def analyze_and_recommend(rgb: np.ndarray) -> Tuple[ProcessConfig, Dict[str, float]]:
    """Run one-click automatic style recognition & SSR Color+ENIG recommendation."""
    small = resize_working_image(rgb, max_dim=720)
    preset, metrics = recommend_auto_config(small)
    cfg = apply_preset_to_config(preset)
    cfg.craft_mode = CraftMode.COLOR_SILK_ENIG
    # New single-image jobs benefit from filtering isolated background flecks.
    # Saved projects retain their explicit settings, including a zero threshold.
    cfg.top_gold_mask_declutter = cfg.bottom_gold_mask_declutter = .15
    cfg.mask_color = MaskColor.WHITE
    cfg.subtractive_style = "unified"
    cfg.enable_copper_silhouette = False
    cfg.surface_finish = SurfaceFinish.ENIG
    cfg.frame_style = FrameStyle.NONE
    if preset == StylePreset.BADGE_CLEAN:
        cfg.color_gold_coverage = 0.50
        cfg.color_gold_lines_strength = 0.45
    elif preset == StylePreset.INK_GOLD:
        cfg.color_gold_coverage = 0.48
        cfg.color_gold_lines_strength = 0.42
    elif preset == StylePreset.PORTRAIT_TONE:
        cfg.color_gold_coverage = 0.40
        cfg.color_gold_lines_strength = 0.30
    else:
        cfg.color_gold_coverage = 0.44
        cfg.color_gold_lines_strength = 0.36
    return cfg, metrics


def _clip_shape_strokes(paths: list[GoldPolyline], board: BoardGeometry,
                        config: ProcessConfig, *, bottom: bool) -> list[GoldPolyline]:
    """Clip actual exported POLY strokes, including the automatic reverse-side emblem."""
    if not paths or board.outline_mm is None:
        return paths
    profile = Polygon(board.outline_mm, board.cutouts_mm)
    for hole in board.holes:
        radius = max(hole.diameter_mm, hole.ring_outer_diameter_mm) / 2
        profile = profile.difference(Point(hole.x_mm, hole.y_mm).buffer(radius))
    if bottom:
        profile = scale_geometry(profile, xfact=-1, origin=(board.width_mm / 2, 0))
    # Reuse a single safe region for the different decorative line widths.
    allowance = config.edge_clearance_mm + max(path.width_mm for path in paths) / 2
    if len(board.outline_mm) > 1500:
        # Dense Gerber facets cause quadratic negative-buffer work. Simplify the
        # decorative clipping stencil only, compensating with an equal extra inset.
        profile = profile.simplify(.025, preserve_topology=True)
        allowance += .025
    safe = profile.buffer(-allowance, 8)
    query = prep(safe)
    result = []
    for path in paths:
        points = path.points_mm
        curve = LineString(np.vstack((points, points[0])) if path.closed else points)
        if query.covers(curve):
            result.append(path)
            continue
        cut = curve.intersection(safe)
        for part in getattr(cut, "geoms", (cut,)):
            if not isinstance(part, LineString) or part.length < path.width_mm:
                continue
            coords = np.asarray(part.coords)
            result.append(replace(path, points_mm=coords[:-1] if part.is_closed else coords,
                                  closed=part.is_closed))
    return result


def _shape_risk(board: BoardGeometry, material: np.ndarray) -> str | None:
    """Flag possible weak webs without changing the imported outline or its holes."""
    if board.outline_mm is None:
        return None
    if board.cutouts_mm:
        outer = Polygon(board.outline_mm).exterior
        windows = [Polygon(ring).exterior for ring in board.cutouts_mm]
        minimum = min(outer.distance(window) for window in windows)
        for index, window in enumerate(windows):
            for previous in windows[:index]:
                minimum = min(minimum, window.distance(previous))
        if minimum < 1.0:
            return (f"开窗与相邻开窗或外框之间仅余 {minimum:.3f} mm 板材。"
                    "请复核铣刀直径、窄桥强度及生产预览。")
    # A narrow neck may also occur within a concave exterior, with no holes.
    if board.px_per_mm >= 4:
        distance = cv2.distanceTransform(np.pad(material, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, _, stats, _ = cv2.connectedComponentsWithStats((distance > .5 * board.px_per_mm).astype(np.uint8))
        if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] > 4 * board.px_per_mm**2) > 1:
            return "轮廓可能包含不足约 1 mm 的窄桥，请复核连接处强度和加工能力。"
    return None


def _raster_frame(board: BoardGeometry, config: ProcessConfig) -> Tuple[np.ndarray, list[GoldPolyline]]:
    paths = artwork_frame_paths(board, config)
    return _raster(paths, board), paths


def _copper_images(layers: ManufacturingLayers, bottom: bool) -> list[EasyEDAImageSpec]:
    value = layers.native_images.get(2 if bottom else 1, [])
    return value if isinstance(value, list) else [value]


def _check_frame_spacing(layers: ManufacturingLayers, config: ProcessConfig) -> None:
    """Measure after all artwork replacements, routing and single-image mirroring."""
    results = []
    edge_results = []
    profile = Polygon(_outline_loops(layers.board)[0])
    is_rounded = layers.board.outline_mm is None and layers.board.corner_radius_mm > 0
    for bottom, lines in ((False, layers.gold_polylines), (True, layers.bottom_gold_polylines)):
        images = _copper_images(layers, bottom)
        label = "背面" if bottom else "正面"
        if is_rounded and images:
            # EPRO export automatically splits rounded-rect IMAGEs into corner-hugging
            # bands whose bounding boxes clear the corner arc; measure actual curve distance.
            edge = None
            for spec in images:
                bnd = CopperArtwork(spec, bottom).boundary
                d = float(profile.exterior.distance(bnd)) if profile.covers(bnd) else 0.0
                edge = d if edge is None else min(edge, d)
        else:
            edge = image_board_gap(profile, images, bottom)
        if edge is not None:
            edge_results.append((label, edge))
        eff_craft = (CraftMode(config.back_craft_mode)
                     if bottom and config.back_craft_mode != "same" else config.craft_mode)
        # Same-layer frame lines are intentionally fused with native copper on export.
        if eff_craft not in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART):
            physical = _mirror_x_polylines(lines, layers.board.width_mm) if bottom else lines
            distance = minimum_clearance(physical, images, bottom)
            if distance is not None:
                results.append((label, distance))
    if edge_results:
        limit = max(config.edge_clearance_mm, MIN_BOARD_GAP)
        valid = all(d >= limit for _, d in edge_results)
        summary = "，".join(f"{side} {distance/.0254:.2f} mil" for side, distance in edge_results)
        advice = "" if valid else " 请改用完整容纳或增大留边。"
        layers.drc_report.checks.append(DRCCheckItem(
            name="板框与铜图外框净距", status="pass" if valid else "warn",
            detail=f"{summary}。本地要求 ≥ {limit/.0254:.2f} mil，含图片空白角。{advice}",
        ))
    if not results:
        return
    limit = required_gap(config)
    summary = "，".join(f"{side} ≥ {math.floor(distance*1000)/1000:.3f} mm" for side, distance in results)
    layers.drc_report.checks.append(DRCCheckItem(
        name="图稿与金框净距", status="pass" if all(d >= limit for _, d in results) else "warn",
        detail=f"{summary}。要求 ≥ {limit:.4f} mm（{limit/.0254:.2f} mil），已扣除金框半线宽。",
    ))


def _finish_shaped_side(layers: ManufacturingLayers, config: ProcessConfig, *,
                        bottom: bool, card: bool = False) -> None:
    """Replace stock card decoration or add an inset rim to existing artwork."""
    if not card and config.frame_style == FrameStyle.NONE:
        return
    board = layers.board
    dx, dy = board.width_mm / board.width_px, board.height_mm / board.height_px
    interior, safe, rings = _geometry_masks(board, config.edge_clearance_mm)
    rim, paths = _raster_frame(board, config)
    if bottom:
        interior, safe, rings, rim = (cv2.flip(mask, 1) for mask in (interior, safe, rings, rim))
        for path in paths:
            path.points_mm[:, 0] = board.width_mm - path.points_mm[:, 0]
    texture = layers.bottom_color_silk_rgba if bottom else layers.top_color_silk_rgba
    silk = layers.bottom_silk if bottom else layers.top_silk
    gold = (rim & safe) | rings
    if card:
        solid = config.back_mode == BackSideMode.SOLID_COPPER_GOLD_FRAME
        plane = safe if solid or config.back_copper_solid else np.zeros_like(safe)
        opened = np.zeros_like(safe)
        if board.shape_mode == BoardShapeMode.ARKNIGHTS_PASS.value and texture is not None and not solid:
            # Rhodes Island Operator Pass technical back (adapts automatically to portrait & landscape!)
            h_px, w_px = interior.shape
            landscape_pass = w_px > h_px
            ph, pw = (w_px, h_px) if landscape_pass else (h_px, w_px)
            bg = np.full((ph, pw, 3), (22, 92, 49), dtype=np.uint8)
            left_band = int(round(pw * 0.21))
            right_edge = int(round(pw * 0.91))
            split_y = int(round(ph * 0.565))
            # White lower nameplate + right-edge white accent + stepped corner transition
            bg[split_y:, left_band:] = (246, 248, 250)
            bg[:, right_edge:] = (246, 248, 250)
            step1 = int(round(ph * 0.525))
            step2 = int(round(ph * 0.545))
            bg[step1:split_y, int(round(pw * 0.85)):] = (246, 248, 250)
            bg[step2:split_y, int(round(pw * 0.78)):] = (246, 248, 250)
            # Bold vertical RHODES ISLAND typography along the emerald strip
            txt_canvas = np.zeros((left_band, split_y, 3), dtype=np.uint8)
            label = (config.back_title.strip() or "RHODES ISLAND").upper()
            if label == "GOLDTRACE EDITION":
                label = "RHODES ISLAND"
            font_scale = max(0.7, left_band / 34.0)
            thick = max(2, int(round(font_scale * 2.6)))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, thick)
            if tw > int(split_y * 0.88):
                font_scale *= (split_y * 0.88) / max(1, tw)
                thick = max(2, int(round(font_scale * 2.4)))
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, thick)
            tx = max(6, int((split_y - tw) * 0.5))
            ty = int((left_band + th) * 0.5)
            cv2.putText(txt_canvas, label, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)
            rotated = cv2.rotate(txt_canvas, cv2.ROTATE_90_CLOCKWISE)
            mask_txt = rotated[:, :, 0] > 64
            bg[:split_y, :left_band][mask_txt] = (255, 255, 255)
            # Crisp horizontal barcode bars on the emerald strip
            y_bar = split_y + int(round(ph * 0.012))
            bar_x0 = int(round(pw * 0.03))
            bar_x1 = int(round(left_band * 0.86))
            pattern = (3, 1, 2, 1, 4, 2, 1, 3, 1, 2, 5, 1, 2, 2, 1, 4)
            step_unit = max(2, int(round(ph * 0.0042)))
            idx_b = 0
            while y_bar + step_unit < int(round(ph * 0.965)):
                bh = pattern[idx_b % len(pattern)] * step_unit
                if idx_b % 2 == 0:
                    bg[y_bar:min(ph, y_bar + bh), bar_x0:bar_x1] = (248, 250, 252)
                y_bar += bh
                idx_b += 1
            if landscape_pass:
                bg = cv2.rotate(bg, cv2.ROTATE_90_COUNTERCLOCKWISE)
                bg = cv2.flip(bg, 1)
            texture[..., :3] = bg
        elif not solid:
            reverse = replace(board, holes=[replace(hole, x_mm=board.width_mm - hole.x_mm) for hole in board.holes])
            emblem = _medallion(reverse, config)
            paths.extend(emblem)
            gold |= _raster(emblem, board) & safe
            if texture is None:
                silk = cv2.threshold(_lettering(reverse, config), 96, 255, cv2.THRESH_BINARY)[1] & safe
    else:
        existing = layers.bottom_gold_surface_mask if bottom else layers.gold_surface_mask
        copper = layers.bottom_copper if bottom else layers.top_copper
        opened = layers.bottom_mask_open if bottom else layers.top_mask_open
        plane = copper & ~existing
        gold |= existing
        paths = [*(layers.bottom_gold_polylines if bottom else layers.gold_polylines), *paths]
    if texture is not None:
        opened = (opened | gold) & interior
        plane &= ~_halo(gold, _moat(config), dx, dy) & ~opened
        printable = interior
        texture[..., 3] = printable
    else:
        opened = (opened | _print_halo(gold, config.solder_mask_expansion_mm, dx, dy)) & interior
        plane &= ~_halo(gold, _moat(config), dx, dy) & ~opened
        printable = interior & ~_print_halo(opened, config.silk_clearance_mm, dx, dy)
    if bottom:
        layers.bottom_gold_surface_mask, layers.bottom_gold_polylines = gold, paths
        layers.bottom_copper, layers.bottom_mask_open = plane | gold, opened
        layers.bottom_silk, layers.bottom_emboss_mask = silk & printable, plane
    else:
        layers.gold_surface_mask, layers.gold_polylines = gold, paths
        layers.top_copper, layers.top_mask_open = plane | gold, opened
        layers.top_silk = silk & printable
        if layers.top_emboss_mask is not None:
            layers.top_emboss_mask = plane
        layers.drc_report.gold_stroke_count = len(paths)


def _apply_custom_gold_overlay(
    layers: ManufacturingLayers,
    work_rgb: np.ndarray,
    gold_mask_u8: np.ndarray,
    config: ProcessConfig,
    craft: CraftMode,
    side: Literal["top", "bottom"],
    extra_polylines: Optional[list[GoldPolyline]] = None,
    spot_mask: Optional[np.ndarray] = None,
) -> None:
    """Replace auto-extracted gold on the given side with an AI/custom high-precision gold mask or uniform POLY strokes."""
    board = layers.board
    h, w = board.height_px, board.width_px
    dx, dy = board.width_mm / w, board.height_mm / h
    interior, safe, rings = _geometry_masks(board, config.edge_clearance_mm)
    if side == "bottom":
        interior = interior[:, ::-1]
        safe = safe[:, ::-1]
        rings = rings[:, ::-1]

    frame_lines = artwork_frame_paths(board, config)
    native = _copper_images(layers, side == "bottom")
    if native and frame_lines and craft not in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART):
        # Only classic multi-layer boards keep decorative lines separate from native copper.
        # In ENIG color-silk and pure-gold modes, same-layer frames fuse cleanly on export.
        frame_lines = _clip_shape_strokes(frame_lines, board, config, bottom=False)
        frame_lines, adjusted = clear_decoration(frame_lines, native, side == "bottom", config)
        if adjusted:
            face = "背面" if side == "bottom" else "正面"
            detail = "仅在靠近图稿处让开装饰线，保留原图线条。" if frame_lines else "没有足够间距，已省略此面的装饰线。"
            layers.drc_report.checks.append(DRCCheckItem(
                name="装饰框局部避让", status="fixed", detail=face + detail,
            ))
    frame_cov = _raster_coverage(frame_lines, board)
    frame_mask = cv2.threshold((frame_cov * 255.0).astype(np.uint8), 103, 255, cv2.THRESH_BINARY)[1] if frame_lines else np.zeros((h, w), np.uint8)
    if side == "bottom":
        # Re-mirror frame around bottom holes cleanly
        frame_mask = frame_mask[:, ::-1]
        frame_cov = frame_cov[:, ::-1]
        for poly in frame_lines:
            poly.points_mm[:, 0] = board.width_mm - poly.points_mm[:, 0]

    all_lines = frame_lines
    relief = gold_mask_u8
    if extra_polylines:
        relief = relief | _raster(extra_polylines, board)
        if spot_mask is None:
            all_lines = [*frame_lines, *extra_polylines]
    exposed = relief if spot_mask is None else spot_mask
    gold = ((exposed | frame_mask) & safe) | rings

    if craft == CraftMode.COLOR_SILK_ENIG:
        # Keep source color intact until both sides are ready for print knockout.
        mask_open = gold & interior
        aligned = work_rgb if work_rgb.shape[:2] == (h, w) else cv2.resize(work_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        color_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        color_rgba[:, :, :3] = aligned
        color_rgba[:, :, 3] = interior
        copper = gold.copy()
        silk = np.zeros((h, w), dtype=np.uint8)
        emboss = np.zeros((h, w), dtype=np.uint8)
    elif craft == CraftMode.PURE_GOLD_LINEART:
        # Pure matte solder mask + pure mirror-gold ENIG artwork (1:1 exact GTS opening)
        mask_open = gold & interior
        color_rgba = None
        copper = gold.copy()
        silk = np.zeros((h, w), dtype=np.uint8)
        emboss = np.zeros((h, w), dtype=np.uint8)
    else:
        # Classic 5-color: keep existing silk/copper-under-mask, replace gold layer cleanly
        mask_open = _halo(gold, config.solder_mask_expansion_mm, dx, dy) & interior
        color_rgba = None
        existing_under = ((layers.bottom_copper if side == "bottom" else layers.top_copper) & ~(
            layers.bottom_mask_open if side == "bottom" else layers.top_mask_open
        ))
        moat = max(config.solder_mask_expansion_mm + 0.05, min(config.min_copper_spacing_mm, 0.10))
        under = existing_under & safe & ~_halo(gold, moat, dx, dy)
        copper = under | gold
        existing_silk = (layers.bottom_silk if (side == "bottom" and layers.bottom_silk is not None)
                         else (np.zeros((h, w), np.uint8) if side == "bottom" else layers.top_silk))
        silk = existing_silk & safe & ~_halo(mask_open, config.silk_clearance_mm, dx, dy)
        emboss = under

    if spot_mask is not None:
        copper = (relief & safe) | gold
        mask_open = gold & interior
        emboss = copper & ~gold
        if craft == CraftMode.CLASSIC_5COLOR:
            all_lines = []

    if side == "top":
        layers.gold_surface_mask = gold
        layers.top_copper = copper
        layers.top_mask_open = mask_open
        layers.top_silk = silk
        layers.top_color_silk_rgba = color_rgba
        layers.top_emboss_mask = emboss
        layers.gold_polylines = all_lines
    else:
        layers.bottom_gold_surface_mask = gold
        layers.bottom_copper = copper
        layers.bottom_mask_open = mask_open
        layers.bottom_silk = silk
        layers.bottom_color_silk_rgba = color_rgba
        layers.bottom_emboss_mask = emboss
        layers.bottom_gold_polylines = all_lines


def _apply_pure_gold_lineart_side(
    layers: ManufacturingLayers,
    config: ProcessConfig,
    side: Literal["top", "bottom"],
) -> None:
    """Pure matte solder mask + pure mirror-gold ENIG lineart (no muddy gray blobs or silk)."""
    board = layers.board
    h, w = board.height_px, board.width_px
    dx, dy = board.width_mm / w, board.height_mm / h
    interior, safe, rings = _geometry_masks(board, config.edge_clearance_mm)
    if side == "bottom":
        interior = interior[:, ::-1]
        safe = safe[:, ::-1]
        rings = rings[:, ::-1]
    frame_mask, frame_lines = _raster_frame(board, config)
    if side == "bottom":
        frame_mask = frame_mask[:, ::-1]
        for poly in frame_lines:
            poly.points_mm[:, 0] = board.width_mm - poly.points_mm[:, 0]
        base_gold = layers.bottom_gold_surface_mask if layers.bottom_gold_surface_mask is not None else np.zeros((h, w), np.uint8)
        gold = ((base_gold | frame_mask) & safe) | rings
        layers.bottom_gold_surface_mask = gold
        layers.bottom_copper = gold.copy()
        layers.bottom_mask_open = gold & interior
        layers.bottom_silk = np.zeros((h, w), dtype=np.uint8)
        layers.bottom_color_silk_rgba = None
        layers.bottom_emboss_mask = np.zeros((h, w), dtype=np.uint8)
        layers.bottom_gold_polylines = [*layers.bottom_gold_polylines, *frame_lines]
    else:
        gold = ((layers.gold_surface_mask | frame_mask) & safe) | rings
        layers.gold_surface_mask = gold
        layers.top_copper = gold.copy()
        layers.top_mask_open = gold & interior
        layers.top_silk = np.zeros((h, w), dtype=np.uint8)
        layers.top_color_silk_rgba = None
        layers.top_emboss_mask = np.zeros((h, w), dtype=np.uint8)
        layers.gold_polylines = [*layers.gold_polylines, *frame_lines]


def _back_source(
    config: ProcessConfig, photo: Optional[np.ndarray], drawing: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Use standalone linework as its own reference, never a generated card back."""
    if config.back_mode == BackSideMode.SINGLE_IMAGE:
        return None
    if photo is not None:
        return photo if config.back_mode in (BackSideMode.AUTO, BackSideMode.CUSTOM_IMAGE) else None
    if drawing is None:
        return None
    return cv2.cvtColor(drawing, cv2.COLOR_GRAY2RGB) if drawing.ndim == 2 else drawing


def _position_back(
    rgb: np.ndarray, aspect: float, position: float, *masks: Optional[np.ndarray],
) -> tuple:
    """Trim only the unused margin, keeping native pixels for tracing and ECC.

    All downstream operations center-crop. Trimming one margin by twice the
    requested shift moves the center by that shift. Already cropped masks and
    board-space edits stay in their respective coordinate systems.
    """
    if position == 0.5:
        return (rgb, *masks)
    height, width = rgb.shape[:2]
    vertical, trim = back_trim(height, width, aspect, position)
    length = height if vertical else width
    if not trim:
        return (rgb, *masks)

    def clip(image: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if image is None:
            return None
        h, w = image.shape[:2]
        if abs(w * height / (h * width) - 1) > 0.01:
            return image
        size = h if vertical else w
        count = min(size - 1, round(trim * size / length))
        interval = slice(count, size) if position > 0.5 else slice(0, size - count)
        return image[interval] if vertical else image[:, interval]

    return (clip(rgb), *(clip(mask) for mask in masks))


def _position_back_layers(
    board: BoardGeometry, config: ProcessConfig, source: np.ndarray, drawing: Optional[np.ndarray],
    *masks: Optional[np.ndarray],
    has_custom_shape: bool, standalone: bool,
) -> tuple:
    if not should_fit_shape(config, bottom=True, has_custom_shape=has_custom_shape, board=board, rgb=source):
        return _position_back(source, board.width_mm / board.height_mm, config.back_crop_position, drawing, *masks)
    positioned, drawing, *layers = fit_artwork(board, config, source, drawing, *masks, bottom=True)
    if standalone:
        # Use the same neutral margins as the ink. Extending RGB edges would
        # make this look like an unrelated photo to the line registration step.
        positioned = _back_source(config, None, drawing)
    return (positioned, drawing, *layers)


def _fit_back_rgb(back_rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    """Aspect-fill center-crop back image to match the board's exact physical ratio."""
    bh, bw = back_rgb.shape[:2]
    scale = max(w / float(bw), h / float(bh))
    nw, nh = max(w, int(round(bw * scale))), max(h, int(round(bh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(back_rgb, (nw, nh), interpolation=interp)
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    return np.ascontiguousarray(resized[y0:y0 + h, x0:x0 + w])


def _apply_mask_pair(
    layers: ManufacturingLayers,
    work_rgb: np.ndarray,
    config: ProcessConfig,
    side: Literal["top", "bottom"],
    relief_raw: Optional[np.ndarray],
    spot_raw: Optional[np.ndarray],
    back_rgb: Optional[np.ndarray] = None,
    *,
    local_lineart: bool = False,
    edit_mask: Optional[np.ndarray] = None,
    pins: Pins = (),
    plan: InkPlan | None = None,
    use_esrgan: bool = True,
) -> Optional[str]:
    bottom = side == "bottom"
    board = layers.board
    h, w = work_rgb.shape[:2]
    mode = config.bottom_gold_mask_mode if bottom else config.top_gold_mask_mode
    polarity = config.bottom_gold_mask_polarity if bottom else config.top_gold_mask_polarity
    threshold = config.bottom_gold_mask_threshold if bottom else config.top_gold_mask_threshold

    def align(mask: np.ndarray, polarity: Literal["auto", "dark_on_light", "light_on_dark"]) -> np.ndarray:
        if not bottom:
            return align_gold_mask_to_artwork(mask, work_rgb, polarity=polarity)
        if back_rgb is not None:
            bh, bw = back_rgb.shape[:2]
            mh, mw = mask.shape[:2]
            back_ratio = bw / float(max(1, bh))
            board_ratio = w / float(max(1, h))
            mask_ratio = mw / float(max(1, mh))
            # If the mask was derived from full back_rgb (not already pre-cropped to board_ratio),
            # align against FULL back_rgb first (so sparse semantic foil masks lock onto full-frame
            # landmarks), then crop the exact same normalized rectangle as _fit_back_rgb.
            if abs(back_ratio - board_ratio) > 0.015 and abs(mask_ratio - board_ratio) > 0.03:
                mask = align_gold_mask_to_artwork(
                    mask, back_rgb, polarity=polarity,
                )
                mh, mw = mask.shape[:2]
                scale_b = max(w / float(bw), h / float(bh))
                nw_b, nh_b = max(w, int(round(bw * scale_b))), max(h, int(round(bh * scale_b)))
                fx0 = ((nw_b - w) // 2) / float(nw_b)
                fy0 = ((nh_b - h) // 2) / float(nh_b)
                fx1 = (((nw_b - w) // 2) + w) / float(nw_b)
                fy1 = (((nh_b - h) // 2) + h) / float(nh_b)
                mx0, mx1 = max(0, int(round(fx0 * mw))), min(mw, int(round(fx1 * mw)))
                my0, my1 = max(0, int(round(fy0 * mh))), min(mh, int(round(fy1 * mh)))
                if mx1 > mx0 + 8 and my1 > my0 + 8:
                    mask = np.ascontiguousarray(mask[my0:my1, mx0:mx1])
            else:
                mask = align_gold_mask_to_artwork(
                    mask, work_rgb, polarity=polarity,
                )
        return mask

    eff_craft = config.craft_mode
    if not bottom and eff_craft == CraftMode.ZERO_SILK_4TONE:
        specs, ras = decompose_4tone_native_images(work_rgb, board, mirror_x=False)
        layers.native_images.update(specs)
        gold = ras["gold"] & _geometry_masks(board, config.edge_clearance_mm)[1]
        layers.gold_surface_mask = gold
        layers.top_copper = ras["copper"]
        layers.top_mask_open = ras["mask_open"]
        layers.top_silk = ras["silk"]
        layers.top_color_silk_rgba = None
        layers.top_emboss_mask = ras["copper"] & ~ras["mask_open"]
        layers.top_gold_aa_alpha = ras["gold_aa"]
        layers.gold_polylines = []
        return "4tone"

    detected = None
    lines = None
    relief = np.zeros((h, w), dtype=np.uint8)
    native_mode = (
        config.vector_engine == "native_image"
        and config.craft_mode in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART)
    )
    if native_mode and (relief_raw is not None or edit_mask is not None):
        raw_ref = back_rgb if back_rgb is not None else work_rgb
        if bottom and back_rgb is None and relief_raw is not None:
            # A generated color background has no landmarks for a standalone drawing.
            raw_ref = relief_raw
        lid_cu, lid_open = (2, 6) if bottom else (1, 5)
        if (eff_craft == CraftMode.COLOR_SILK_ENIG and config.surface_finish == SurfaceFinish.ENIG
                and relief_raw is not None
                and (not bottom or back_rgb is not None) and spot_raw is None
                and getattr(config, f"{side}_color_line_mode") == "registered"):
            spec_cu, rast_cu, aa_cu, detected = registered_gold_image(
                raw_ref, relief_raw, board, config, side, polarity, edit_mask,
                pins=pins, local_lineart=local_lineart, plan=plan, use_esrgan=use_esrgan,
            )
        else:
            spec_cu, rast_cu, aa_cu, detected = build_ultrafine_lineart_native_image(
                relief_raw, raw_ref, layers.board, mirror_x=bottom, polarity=polarity,
                use_esrgan=use_esrgan,
                local_lineart=local_lineart, line_threshold=threshold, edit_mask=edit_mask,
                declutter=config.bottom_gold_mask_declutter if bottom else config.top_gold_mask_declutter,
                plan=plan,
                margin_mm=max(0.32, config.edge_clearance_mm),
            )
        relief = rast_cu
        aa_gold = aa_cu
        spot = None
        if spot_raw is not None:
            spot_pol = config.bottom_spot_gold_mask_polarity if bottom else config.top_spot_gold_mask_polarity
            spec_sp, rast_sp, aa_sp, _ = build_ultrafine_lineart_native_image(
                spot_raw, raw_ref, layers.board, mirror_x=bottom, polarity=spot_pol,
                use_esrgan=use_esrgan,
            )
            spot = rast_sp
            aa_gold = aa_sp
            # A spot beyond a relief stroke still requires copper under the opening.
            copper_specs = [spec for spec in (spec_cu, spec_sp) if spec is not None]
            if copper_specs:
                layers.native_images[lid_cu] = copper_specs
            if spec_sp is not None:
                layers.native_images[lid_open] = spec_sp
        elif spec_cu is not None:
            layers.native_images[lid_cu] = spec_cu
            layers.native_images[lid_open] = spec_cu
        _apply_custom_gold_overlay(layers, work_rgb, relief, config, config.craft_mode, side, [], spot)
        # Blend smooth anti-aliased decorative frame coverage instead of snapping to binary 1.0.
        surface = layers.bottom_gold_surface_mask if bottom else layers.gold_surface_mask
        exposed = spot if spot is not None else relief
        aa_gold = aa_gold.copy()
        frame_lines = layers.bottom_gold_polylines if bottom else layers.gold_polylines
        if frame_lines:
            frame_cov = _raster_coverage(frame_lines, board)
            if bottom:
                # bottom_gold_polylines are already in upright bottom coordinates.
                pass
            aa_gold = np.maximum(aa_gold, frame_cov)
        aa_gold[(exposed != 0) & (surface == 0)] = 0.0
        extra_hard = (exposed == 0) & (surface != 0)
        if frame_lines:
            extra_hard = extra_hard & (frame_cov < 0.05)
        aa_gold[extra_hard] = 1.0
        if bottom:
            layers.bottom_gold_aa_alpha = aa_gold
        else:
            layers.top_gold_aa_alpha = aa_gold
        return detected

    if bottom:
        # Raster linework also clips to the safe area. Use the same upright
        # geometry as the native tracer so asymmetric shapes retain their ink.
        board = _mirror_board_mm_for_upright_bottom(board)
    if relief_raw is not None:
        source = align(relief_raw, polarity)
        if mode == "region_outline":
            lines, detected = extract_region_outline_polylines(
                source, board, config, polarity=polarity, threshold=threshold,
                stroke_width_mm=config.gold_outline_stroke_mm,
            )
        elif mode == "centerline":
            cleaned_mask, detected = process_custom_gold_mask(
                source, board, config, polarity=polarity, threshold=threshold,
                declutter=config.bottom_gold_mask_declutter if bottom else config.top_gold_mask_declutter,
                thicken_mm=config.bottom_gold_mask_thicken_mm if bottom else config.top_gold_mask_thicken_mm,
                bridge_gaps=config.ai_mask_bridge_gaps, fine_slim=config.ai_mask_fine_slim,
                hollow_fills=config.ai_mask_hollow_fills and spot_raw is None,
            )
            lines = extract_centerline_polylines(
                cleaned_mask, board, config, stroke_width_mm=config.gold_outline_stroke_mm,
            )
            if spot_raw is not None:
                relief = cleaned_mask
        else:
            relief, detected = process_custom_gold_mask(
                source, board, config, polarity=polarity, threshold=threshold,
                declutter=config.bottom_gold_mask_declutter if bottom else config.top_gold_mask_declutter,
                thicken_mm=config.bottom_gold_mask_thicken_mm if bottom else config.top_gold_mask_thicken_mm,
                bridge_gaps=config.ai_mask_bridge_gaps, fine_slim=config.ai_mask_fine_slim,
                hollow_fills=config.ai_mask_hollow_fills and spot_raw is None,
            )
    spot = None
    if spot_raw is not None:
        spot_polarity = config.bottom_spot_gold_mask_polarity if bottom else config.top_spot_gold_mask_polarity
        spot, spot_detected = process_custom_gold_mask(
            align(spot_raw, spot_polarity), board, config, polarity=spot_polarity,
            bridge_gaps=False, fine_slim=False, hollow_fills=False,
        )
        if detected is None:
            detected = spot_detected
    _apply_custom_gold_overlay(layers, work_rgb, relief, config, config.craft_mode, side, lines, spot)
    return detected


def _exposed_area_percent(
    board: np.ndarray, copper: np.ndarray, mask_open: np.ndarray, coverage: Optional[np.ndarray],
) -> float:
    """Estimate exposed area from unboosted vector coverage or binary copper and mask."""
    pixels = max(1, cv2.countNonZero(board))
    if coverage is not None and coverage.shape == board.shape:
        area = np.sum(coverage, where=board != 0, dtype=np.float64)
    else:
        area = cv2.countNonZero(copper & mask_open & board)
    return 100.0 * float(area) / pixels


def _side_area_percent(layers: ManufacturingLayers, *, bottom: bool) -> float:
    """Use physical curves for matching copper/opening artwork, including mirrored artwork."""
    mask = layers.board_mask[:, ::-1] if bottom else layers.board_mask
    traces = layers.bottom_gold_polylines if bottom else layers.gold_polylines
    opening = layers.native_images.get(6 if bottom else 5)
    copper = layers.native_images.get(2 if bottom else 1)
    board = layers.board
    if opening and copper and not traces and not any(h.ring_outer_diameter_mm > 0 for h in board.holes):
        opened = opening if isinstance(opening, list) else [opening]
        solids = copper if isinstance(copper, list) else [copper]
        # A single opening wholly covered by the same IMAGE has no overlap ambiguity.
        if len(opened) == 1 and any(opened[0] is solid for solid in solids):
            material_area = cv2.countNonZero(mask) * board.width_mm * board.height_mm / mask.size
            if material_area > 0:
                return 100 * image_area_mm2(opened[0]) / material_area
    if bottom:
        return _exposed_area_percent(mask, layers.bottom_copper, layers.bottom_mask_open, layers.bottom_gold_aa_alpha)
    return _exposed_area_percent(mask, layers.top_copper, layers.top_mask_open, layers.top_gold_aa_alpha)


def _check_final_silk(layers: ManufacturingLayers, config: ProcessConfig) -> None:
    """Check the completed artwork, never the temporary automatic separation."""
    board = layers.board
    dx, dy = board.width_mm / board.width_px, board.height_mm / board.height_px
    has_opening = False
    has_adjacent_layers = False
    conflicts = []
    for side, ink, opened in (
        ("正面", layers.top_silk, layers.top_mask_open),
        ("背面", layers.bottom_silk, layers.bottom_mask_open),
    ):
        if not cv2.countNonZero(opened):
            continue
        has_opening = True
        if ink is not None and cv2.countNonZero(ink):
            has_adjacent_layers = True
            keepout = _halo(opened, config.silk_clearance_mm, dx, dy)
            if cv2.countNonZero(ink & keepout):
                conflicts.append(side)
    # These are vector masters. Do not clip their tips to fix sample-grid contact.
    layers.drc_report.silk_knockout_pixels = 0
    check = next(c for c in layers.drc_report.checks if c.name == "Silkscreen-to-mask knockout")
    check.status = "warn" if conflicts else "pass"
    if conflicts:
        check.detail = "、".join(conflicts) + "字符接近或覆盖开窗。已保留原线稿，请复核间距。"
    elif has_adjacent_layers and config.silk_clearance_mm < .03:
        check.status = "warn"
        check.detail = "字符避让距离设定小于 0.03 mm，请复核开窗边缘。"
    elif has_opening:
        check.detail = f"最终图层按 {config.silk_clearance_mm:g} mm 采样检查，未发现字符与开窗冲突。"
    else:
        check.detail = "正反面均无阻焊开窗，字符无需避让。"


def _mirrored_ring(path: list) -> list:
    """Reflect one closed native IMAGE path and reverse its winding.

    Outside rings must stay positive and holes negative. Walking backwards
    swaps the two controls of each cubic and preserves compact multi-point Ls.
    """
    commands = [i for i, token in enumerate(path) if isinstance(token, str)]
    end = len(path) - 2
    result = [-path[end], path[end + 1]]
    for command in reversed(commands):
        result.append(path[command])
        for point in range(end - 2, command, -2):
            result.extend((-path[point], path[point + 1]))
        end = command - 2
        result.extend((-path[end], path[end + 1]))
    return result


def _mirror_front_layers(layers: ManufacturingLayers) -> None:
    """Register the two faces physically, after all front edits and keepouts.

    Raster layers are outside views. Their mirrored views share finished pixels.
    EasyEDA reads bottom IMAGEs leftwards from their right anchor, while Gerber
    converts outside-view rasters and POLYs into a common drilling frame itself.
    """
    def flipped(pixels: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return None if pixels is None else pixels[:, ::-1]

    layers.bottom_copper = flipped(layers.top_copper)
    layers.bottom_mask_open = flipped(layers.top_mask_open)
    layers.bottom_silk = flipped(layers.top_silk)
    layers.bottom_gold_surface_mask = flipped(layers.gold_surface_mask)
    layers.bottom_emboss_mask = flipped(layers.top_emboss_mask)
    layers.bottom_color_silk_rgba = flipped(layers.top_color_silk_rgba)
    layers.bottom_gold_aa_alpha = flipped(layers.top_gold_aa_alpha)
    layers.bottom_silk_aa_alpha = flipped(layers.top_silk_aa_alpha)
    layers.bottom_gold_polylines = _mirror_x_polylines(layers.gold_polylines, layers.board.width_mm)

    # The same curve object may serve copper, mask and the line editor. Keep
    # those identities so editable exports still group the matching contours.
    mirrored: dict[int, EasyEDAImageSpec] = {}

    def reverse(spec: EasyEDAImageSpec) -> EasyEDAImageSpec:
        if id(spec) not in mirrored:
            mirrored[id(spec)] = replace(
                spec, start_x=round(spec.start_x + spec.width, 6),
                paths=[_mirrored_ring(path) for path in spec.paths],
            )
        return mirrored[id(spec)]

    for front, back in ((1, 2), (3, 4), (5, 6)):
        images = layers.native_images.get(front)
        if images is not None:
            layers.native_images[back] = ([reverse(spec) for spec in images]
                                          if isinstance(images, list) else reverse(images))
    if "top" in layers.lineart_specs:
        line = layers.lineart_specs["top"]
        layers.lineart_specs["bottom"] = None if line is None else reverse(line)


def _finish_color_print(layers: ManufacturingLayers, config: ProcessConfig, *, mirror: bool = False) -> None:
    """Keep the original RGB. Derive the print mask after all artwork edits."""
    board = layers.board
    dx, dy = board.width_mm / board.width_px, board.height_mm / board.height_px
    removed = 0
    if layers.top_color_silk_rgba is None and layers.bottom_color_silk_rgba is None:
        return
    if config.surface_finish == SurfaceFinish.OSP:
        # Color faces have no openings. Check any ordinary opposite face
        # against its final materials instead of reporting a color knockout.
        _check_final_silk(layers, config)
        return
    fitted_sides = []
    for bottom, rgba, opened in ((False, layers.top_color_silk_rgba, layers.top_mask_open),
                                 (True, layers.bottom_color_silk_rgba, layers.bottom_mask_open)):
        if rgba is None:
            continue
        native = layers.native_images.get(6 if bottom else 5)
        if native:
            coverage = fitted_coverage(layers, bottom, (board.width_px, board.height_px))
            if bottom:
                layers.bottom_gold_aa_alpha = coverage
            else:
                layers.top_gold_aa_alpha = coverage
        if native and config.color_ink_mode == "fitted":
            fitted_sides.append("背面" if bottom else "正面")
            print_alpha = np.rint(rgba[..., 3] * (1 - coverage)).astype(np.uint8)
            removed += int(np.count_nonzero(rgba[..., 3] != print_alpha))
            rgba[..., 3] = print_alpha
        else:
            knockout = _halo(opened, config.silk_clearance_mm, dx, dy) != 0
            removed += int(np.count_nonzero(knockout & (rgba[..., 3] != 0)))
            rgba[..., 3][knockout] = 0
    if mirror:
        removed *= 2
        if fitted_sides:
            fitted_sides.append("背面")
    layers.drc_report.silk_knockout_pixels = removed
    for check in layers.drc_report.checks:
        if check.name == "Silkscreen-to-mask knockout":
            if fitted_sides:
                sides = "、".join(fitted_sides)
                check.detail = f"{sides}彩印按开窗覆盖率贴合，未额外留白。请复核半透明边缘及实际印刷对位公差。"
            else:
                check.detail = f"彩印避让设定为 {config.silk_clearance_mm:g} mm，向外取整可能增加白边。"
            check.status = "warn" if fitted_sides or config.silk_clearance_mm < 0.03 else "pass"


def _paint_color(texture: np.ndarray, artwork: np.ndarray) -> None:
    """Recolor underneath the untouched copper, printed in the upright board frame."""
    height, width = texture.shape[:2]
    source = texture[..., :3]
    art = cv2.resize(artwork, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
    flat, shade = art[..., 3] == 255, art[..., 3] == 200
    if shade.any():
        luminance = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)[shade].astype(np.float32)
        factor = .35 + .9 * luminance[:, None] / 255
        source[shade] = np.rint(art[..., :3][shade] * factor).clip(0, 255).astype(np.uint8)
    source[flat] = art[..., :3][flat]


def _print_only_back(
    layers: ManufacturingLayers, config: ProcessConfig, front_rgb: np.ndarray, back_rgb: Optional[np.ndarray],
) -> None:
    """Print a positioned rear photo or the card's lettering without metallic decoration."""
    board = layers.board
    if back_rgb is not None:
        image = _fit_back_rgb(back_rgb, board.width_px, board.height_px)
    else:
        image = np.full_like(front_rgb, _background(front_rgb))
        if config.back_mode in (BackSideMode.AUTO_CARD_BACK, BackSideMode.CUSTOM_IMAGE):
            ink = _lettering(board, config)
            glyph = ink != 0
            amount = ink[glyph, None] / 255
            image[glyph] = np.rint(image[glyph] * (1 - amount) + 255 * amount)
    layers.bottom_color_silk_rgba = np.dstack((image, layers.board_mask[:, ::-1]))
    layers.bottom_silk = np.zeros_like(layers.board_mask)
    layers.bottom_gold_surface_mask = np.zeros_like(layers.board_mask)


def process_artwork(
    rgb: np.ndarray,
    config: ProcessConfig,
    mode: Literal["preview", "export"] = "preview",
    back_rgb: Optional[np.ndarray] = None,
    top_gold_mask_raw: Optional[np.ndarray] = None,
    bottom_gold_mask_raw: Optional[np.ndarray] = None,
    *,
    source_alpha: Optional[np.ndarray] = None,
    custom_shape_mask: Optional[np.ndarray] = None,
    top_silk_fill_mask: Optional[np.ndarray] = None,
    bottom_silk_fill_mask: Optional[np.ndarray] = None,
    top_spot_gold_mask: Optional[np.ndarray] = None,
    bottom_spot_gold_mask: Optional[np.ndarray] = None,
    top_local_lineart: bool = False,
    bottom_local_lineart: bool = False,
    top_edits: Optional[np.ndarray] = None,
    bottom_edits: Optional[np.ndarray] = None,
    top_edit_frame: Optional[EditFrame] = None,
    bottom_edit_frame: Optional[EditFrame] = None,
    top_artwork: Optional[np.ndarray] = None,
    bottom_artwork: Optional[np.ndarray] = None,
) -> PipelineOutput:
    """Compatibility entry point for existing artwork and raw mask callers."""
    return run_pipeline(
        rgb, config, mode, back_rgb, top_gold_mask_raw, bottom_gold_mask_raw,
        source_alpha=source_alpha, custom_shape_mask=custom_shape_mask,
        top_silk_fill_mask=top_silk_fill_mask, bottom_silk_fill_mask=bottom_silk_fill_mask,
        top_spot_gold_mask=top_spot_gold_mask, bottom_spot_gold_mask=bottom_spot_gold_mask,
        top_local_lineart=top_local_lineart, bottom_local_lineart=bottom_local_lineart,
        top_edits=top_edits, bottom_edits=bottom_edits,
        top_edit_frame=top_edit_frame, bottom_edit_frame=bottom_edit_frame,
        top_artwork=top_artwork, bottom_artwork=bottom_artwork,
    )


def run_pipeline(
    rgb: np.ndarray,
    config: ProcessConfig,
    mode: Literal["preview", "export"] = "preview",
    back_rgb: Optional[np.ndarray] = None,
    top_gold_mask: Optional[np.ndarray] = None,
    bottom_gold_mask: Optional[np.ndarray] = None,
    *,
    top_spot_gold_mask: Optional[np.ndarray] = None,
    bottom_spot_gold_mask: Optional[np.ndarray] = None,
    source_alpha: Optional[np.ndarray] = None,
    custom_shape_mask: Optional[np.ndarray] = None,
    top_silk_fill_mask: Optional[np.ndarray] = None,
    bottom_silk_fill_mask: Optional[np.ndarray] = None,
    top_local_lineart: bool = False,
    bottom_local_lineart: bool = False,
    top_edits: Optional[np.ndarray] = None,
    bottom_edits: Optional[np.ndarray] = None,
    top_edit_frame: Optional[EditFrame] = None,
    bottom_edit_frame: Optional[EditFrame] = None,
    top_artwork: Optional[np.ndarray] = None,
    bottom_artwork: Optional[np.ndarray] = None,
) -> PipelineOutput:
    """Process each side in its own viewing orientation.

    A spot mask adds copper and replaces relief openings, leaving the frame
    and plated rings exposed. An omitted spot mask preserves legacy behavior.
    """
    t0 = time.perf_counter()
    single_image = config.back_mode == BackSideMode.SINGLE_IMAGE
    if single_image:
        # Hide the independent rear design for this run only. Its saved masks
        # must not affect the resolution, vector engine or placement of the front.
        config = config.model_copy(update={"back_craft_mode": "same"})
        back_rgb = bottom_gold_mask = bottom_spot_gold_mask = bottom_silk_fill_mask = None
        bottom_edits = bottom_artwork = None
        bottom_local_lineart = False
    eff_back_craft = (config.craft_mode if config.back_craft_mode == "same"
                      else CraftMode(config.back_craft_mode))
    print_top = config.color_print_only()
    print_back = config.color_print_only(bottom=True)
    if print_top or print_back or config.craft_mode == eff_back_craft == CraftMode.MASK_SILK_ONLY:
        # An annular PAD opens both faces, even when only one uses color ink.
        config = config.model_copy(update={"hole_gold_ring": False})
    # Keep "auto" in saved settings so switching board profiles is reversible.
    back_mode = config.back_mode
    mirrored_back = single_image or (
        back_mode == BackSideMode.AUTO and config.board_shape != BoardShapeMode.ROUNDED_RECT
        and all(item is None for item in (back_rgb, bottom_gold_mask, bottom_spot_gold_mask,
                                          bottom_silk_fill_mask, bottom_edits, bottom_artwork))
    )
    mirror_layers = mirrored_back and config.back_craft_mode == "same"
    if back_mode in (BackSideMode.AUTO, BackSideMode.SINGLE_IMAGE):
        back_mode = (BackSideMode.CUSTOM_IMAGE if back_rgb is not None or mirrored_back
                     else BackSideMode.AUTO_CARD_BACK)
    # Keep linework in the project for ENIG, but avoid tracing or resampling
    # dormant masks. An independent mirrored silk face may still need them.
    if print_top and (not mirrored_back or print_back):
        top_gold_mask = top_spot_gold_mask = top_silk_fill_mask = top_edits = None
        top_local_lineart = False
    if print_back:
        bottom_gold_mask = bottom_spot_gold_mask = bottom_silk_fill_mask = bottom_edits = None
        bottom_local_lineart = False
    if top_local_lineart or bottom_local_lineart or top_edits is not None or bottom_edits is not None:
        config = config.model_copy(update={"vector_engine": "native_image"})
    if back_mode != BackSideMode.CUSTOM_IMAGE and back_rgb is not None:
        # Keep the uploaded back in the studio session while viewing its automatic alternative.
        back_rgb = bottom_gold_mask = bottom_spot_gold_mask = bottom_edits = bottom_silk_fill_mask = None
        bottom_artwork = None
    orig_front_shape = rgb.shape[:2]
    orig_back_shape = back_rgb.shape[:2] if (back_rgb is not None and not mirrored_back) else None
    # A standalone back drawing is also artwork. Route it through the same
    # material separation as a photo, never through the metallic card-back path.
    drawing_only = (not mirrored_back and back_rgb is None
                    and eff_back_craft in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY))
    if drawing_only and bottom_gold_mask is None:
        bottom_gold_mask = bottom_spot_gold_mask
    back_source = _back_source(config, back_rgb, bottom_gold_mask)
    high_res_native = (
        config.vector_engine == "native_image"
        or print_top or print_back
        or config.craft_mode in (CraftMode.ZERO_SILK_4TONE, CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY)
    )
    # Use identical source pixels for the embedded color OBJ and the studio proof.
    native_color = high_res_native and CraftMode.COLOR_SILK_ENIG in (config.craft_mode, eff_back_craft)
    preview_grid = mode == "preview" and not native_color
    max_dim = (1600 if high_res_native else 1280) if preview_grid else 1920
    work_rgb = resize_working_image(rgb, max_dim=max_dim)
    # When a high-res AI gold mask (>=512px) is supplied with a small/low-res source image
    # (e.g. 250x250 avatar or 550px screenshot), upscale work_rgb so the board pitch stays
    # fine (~16-20 px/mm) and 0.13 mm ENIG lines are never quantized into chunky pixels.
    ai_mask_max = max(
        (max(mask.shape[:2]) for mask in (top_gold_mask, bottom_gold_mask, top_spot_gold_mask, bottom_spot_gold_mask)
         if mask is not None),
        default=0,
    )
    target_min = (1600 if high_res_native else 1280) if preview_grid else 1800
    if ai_mask_max >= 512 and max(work_rgb.shape[:2]) < target_min:
        uh, uw = work_rgb.shape[:2]
        uscale = float(target_min) / float(max(uh, uw))
        work_rgb = cv2.resize(
            work_rgb,
            (int(round(uw * uscale)), int(round(uh * uscale))),
            interpolation=cv2.INTER_LANCZOS4,
        )
    h, w = work_rgb.shape[:2]
    source_opacity = source_alpha
    # A custom profile defines the aspect ratio. Keep the previous template's
    # height in the session so switching back restores its original framing.
    if config.board_shape == BoardShapeMode.CUSTOM_MASK and custom_shape_mask is not None:
        if custom_shape_mask.dtype == np.float64:
            mw, mh = outline_size(custom_shape_mask)
        else:
            mh, mw = custom_shape_mask.shape[:2]
        height_mm = config.board_width_mm * mh / mw
        if not 5 <= height_mm <= 300:
            raise ValueError("轮廓长宽比过大，请裁去多余空白或调整板宽。")
        config = config.model_copy(update={"board_height_mm": height_mm})
    if config.board_shape == BoardShapeMode.CIRCLE_BADGE:
        config = config.model_copy(update={"board_height_mm": config.board_width_mm})
    elif config.board_shape in (BoardShapeMode.WORK_BADGE, BoardShapeMode.CHAMFER_CARD):
        config = config.model_copy(update={"board_height_mm": config.board_width_mm / BADGE_ASPECT})
    if config.board_height_mm > 0:
        ratio = config.board_width_mm / config.board_height_mm
        longest = max(h, w)
        w = max(1, round(longest * min(1.0, ratio)))
        h = max(1, round(longest / max(1.0, ratio)))
        # A fixed rectangle has no image-dependent geometry. Defer its
        # sampling until we know whether this side should be turned or fitted.
        if config.board_shape != BoardShapeMode.ROUNDED_RECT:
            work_rgb = _fit_back_rgb(rgb, w, h)
            if source_alpha is not None:
                source_alpha = _fit_back_rgb(source_alpha, w, h)

    if config.board_shape == BoardShapeMode.ROUNDED_RECT:
        # Keep the physical size invariant when preview/export use different pixel grids.
        height_mm = config.board_height_mm or config.board_width_mm * rgb.shape[0] / rgb.shape[1]
        board = build_board_geometry(w, h, config.model_copy(update={"board_height_mm": height_mm}))
        artwork_config = config
    else:
        # Preview and manufacturing resolutions differ. Always route from the same
        # original artwork on a stable 1024-pixel grid, with exact physical height.
        height_mm = config.board_height_mm or config.board_width_mm * rgb.shape[0] / rgb.shape[1]
        shape_config = config.model_copy(update={"board_height_mm": height_mm})
        if config.board_shape in (BoardShapeMode.OPEN_FRAME, BoardShapeMode.PORTRAIT_FRAME,
                                  BoardShapeMode.AUTO_SILHOUETTE, BoardShapeMode.POPOUT_FRAME,
                                  BoardShapeMode.STANDEE) or (
                config.board_shape == BoardShapeMode.CUSTOM_MASK and custom_shape_mask is None):
            scale = 1024 / max(config.board_width_mm, height_mm)
            sw, sh = max(1, round(config.board_width_mm * scale)), max(1, round(height_mm * scale))
            original = _fit_back_rgb(rgb, sw, sh)
            opacity = _fit_back_rgb(source_opacity, sw, sh) if source_opacity is not None else None
            geometry = build_shaped_board_geometry(original, shape_config, alpha=opacity, lineart_mask=top_gold_mask)
            board = replace(geometry, width_px=w, height_px=h, px_per_mm=w / config.board_width_mm)
        else:
            board = build_shaped_board_geometry(work_rgb, shape_config, custom_shape_mask=custom_shape_mask, lineart_mask=top_gold_mask)
        artwork_config = config.model_copy(update={"frame_style": FrameStyle.NONE})
    # For silhouette-cutout shapes without source transparency, cleanly composite the
    # AI-matted (+ lineart-fused) character onto the board's rim color and prune stray
    # background strokes outside the matte so the die-cut border stays spotless.
    raw_top_for_matte = top_gold_mask
    if (
        config.board_shape in (BoardShapeMode.AUTO_SILHOUETTE, BoardShapeMode.STANDEE, BoardShapeMode.POPOUT_FRAME)
        and (source_opacity is None or (source_opacity < 128).mean() < 0.04)
    ):
        try:
            from .anime_matting import composite_clean_background, extract_character_matte
            from .shapes import lineart_subject_mask

            matte_src = original if "original" in locals() else rgb
            src_matte = extract_character_matte(matte_src, alpha=None)
            ink_subj = (
                lineart_subject_mask(raw_top_for_matte, matte_src.shape[:2])
                if raw_top_for_matte is not None else None
            )
            eff_matte = src_matte
            if eff_matte is not None and ink_subj is not None:
                mh, mw = eff_matte.shape[:2]
                pad = max(3, int(round(0.012 * min(mh, mw))))
                k_p = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
                ink_allow = cv2.dilate((ink_subj > 0).astype(np.uint8), k_p).astype(np.float32)
                # Strip lineless flames outside ink_allow while recovering dark drawn skirt folds.
                recovered = np.where(
                    (ink_subj > 0) & (eff_matte >= 0.10),
                    np.clip((eff_matte - 0.08) / 0.25, 0.55, 1.0),
                    0.0,
                ).astype(np.float32)
                fused_m = np.maximum(eff_matte * ink_allow, recovered)
                if float((fused_m >= 0.42).mean()) >= 0.04:
                    eff_matte = fused_m
                else:
                    eff_matte = (ink_subj > 0).astype(np.float32)
            elif eff_matte is None and ink_subj is not None:
                eff_matte = (ink_subj > 0).astype(np.float32)
            if eff_matte is not None:
                if config.board_shape == BoardShapeMode.POPOUT_FRAME:
                    mh, mw = eff_matte.shape[:2]
                    panel_keep = np.zeros((mh, mw), dtype=np.float32)
                    x0, y0 = int(round(0.10 * mw)), int(round(0.14 * mh))
                    x1, y1 = int(round(0.90 * mw)), int(round(0.96 * mh))
                    rad = max(4, int(round(min(mw, mh) * 4.0 / max(board.width_mm, board.height_mm))))
                    cv2.rectangle(panel_keep, (x0 + rad, y0), (x1 - rad, y1), 1.0, -1)
                    cv2.rectangle(panel_keep, (x0, y0 + rad), (x1, y1 - rad), 1.0, -1)
                    for cx_p, cy_p in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad),
                                       (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)):
                        cv2.circle(panel_keep, (cx_p, cy_p), rad, 1.0, -1)
                    eff_matte = np.maximum(eff_matte, panel_keep)
                rim_bg = (
                    (255, 255, 255)
                    if config.craft_mode == CraftMode.COLOR_SILK_ENIG
                    else MASK_PALETTES[config.mask_color]["fr4_mask"]
                )
                rgb = composite_clean_background(rgb, eff_matte, rim_bg)
                work_rgb = composite_clean_background(work_rgb, eff_matte, rim_bg)
                # Pre-sharpen unmodified original BEFORE rim-masking so ESRGAN cache always hits!
                if (
                    config.vector_engine == "native_image"
                    and top_gold_mask is not None
                    and not top_local_lineart
                    and config.top_ink_guard == "off"
                    and max(top_gold_mask.shape[:2]) < 2200
                ):
                    top_gold_mask = sharpen_4x_anime(top_gold_mask)
                if top_gold_mask is not None:
                    gm = top_gold_mask.copy()
                    gh, gw = gm.shape[:2]
                    gm_matte = (cv2.resize(eff_matte, (gw, gh), interpolation=cv2.INTER_LINEAR)
                                if eff_matte.shape[:2] != (gh, gw) else eff_matte)
                    pad_px = max(2, int(round(0.45 * gw / max(board.width_mm, 1.0))))
                    k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
                    keep_ink = cv2.dilate((gm_matte >= 0.25).astype(np.uint8), k_pad) > 0
                    if config.top_gold_mask_polarity == "light_on_dark":
                        is_light_ink = True
                    elif config.top_gold_mask_polarity == "dark_on_light":
                        is_light_ink = False
                    else:
                        g_probe = gm if gm.ndim == 2 else cv2.cvtColor(gm, cv2.COLOR_RGB2GRAY)
                        is_light_ink = float(np.median(g_probe[::4, ::4])) < 128.0
                    bg_fill = 0 if is_light_ink else 255
                    gm[~keep_ink] = bg_fill
                    top_gold_mask = gm
        except Exception:
            pass
    # Pre-sharpen unmodified original masks ONCE before fit_artwork()/_position_back_layers()
    # so Real-ESRGAN always hits the original cached 4x master in < 1 ms (never re-runs on resampled crops!).
    if config.vector_engine == "native_image":
        if (
            top_gold_mask is not None
            and not top_local_lineart
            and config.top_ink_guard == "off"
            and max(top_gold_mask.shape[:2]) < 2200
        ):
            top_gold_mask = sharpen_4x_anime(top_gold_mask)
        if (
            bottom_gold_mask is not None
            and not bottom_local_lineart
            and config.bottom_ink_guard == "off"
            and max(bottom_gold_mask.shape[:2]) < 2200
        ):
            bottom_gold_mask = sharpen_4x_anime(bottom_gold_mask)
    has_custom_shape = custom_shape_mask is not None
    # Brush masks belong to the image as it was framed at edit time. Position
    # them before either original is cropped. Material labels retain board coordinates.
    front_pins: Pins = ()
    rear_pins: Pins = ()
    top_ink_report = bottom_ink_report = None
    front_plan = rear_plan = None
    dims = (board.width_mm, board.height_mm)
    guard_top = config.top_ink_guard != "off" and top_gold_mask is not None and not top_local_lineart
    guard_bottom = (config.bottom_ink_guard != "off" and back_rgb is not None
                    and bottom_gold_mask is not None and not bottom_local_lineart and not mirrored_back)
    if guard_top or guard_bottom:
        from .source_guard import guard_ink
    if guard_top or config.top_color_line_pins or (top_edits is not None and top_edit_frame is not None):
        current = artwork_frame(board, config, rgb, bottom=False, alpha=source_opacity,
                                has_custom_shape=has_custom_shape)
        if guard_top:
            args = ink_guard_args(rgb, top_gold_mask, board, current, config, "top")
            top_gold_mask, top_ink_report = guard_ink(*args)
            front_plan = make_plan(current, dims, args[-1], top_ink_report)
        front_pins = board_pins(config.top_color_line_pins, current, board)
        if top_edits is not None and top_edit_frame is not None:
            top_edits = project_line_edits(top_edits, top_edit_frame, current, board)
    if back_source is not None and (guard_bottom or config.bottom_color_line_pins or
                                    (bottom_edits is not None and bottom_edit_frame is not None)):
        current = artwork_frame(board, config, back_source, bottom=True,
                                has_custom_shape=has_custom_shape)
        if guard_bottom:
            args = ink_guard_args(back_source, bottom_gold_mask, board, current, config, "bottom")
            bottom_gold_mask, bottom_ink_report = guard_ink(*args)
            rear_plan = make_plan(current, dims, args[-1], bottom_ink_report)
        rear_pins = board_pins(config.bottom_color_line_pins, current, board)
        if bottom_edits is not None and bottom_edit_frame is not None:
            bottom_edits = project_line_edits(bottom_edits, bottom_edit_frame, current, board)
    if should_fit_shape(config, has_custom_shape=has_custom_shape, board=board, rgb=rgb):
        rgb, top_gold_mask, top_spot_gold_mask, top_silk_fill_mask = fit_artwork(
            board, config, rgb, top_gold_mask, top_spot_gold_mask, top_silk_fill_mask,
            alpha=source_opacity,
        )
        work_rgb = _fit_back_rgb(rgb, w, h)
    elif config.board_shape == BoardShapeMode.ROUNDED_RECT and config.board_height_mm > 0:
        work_rgb = _fit_back_rgb(rgb, w, h)
    has_top_mask = top_gold_mask is not None or top_spot_gold_mask is not None or top_edits is not None
    # A native separation replaces the automatic strokes entirely.
    native_crafts = (CraftMode.ZERO_SILK_4TONE, CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY)
    replace_strokes = (print_top or config.craft_mode in native_crafts or
                       (has_top_mask and config.craft_mode != CraftMode.CLASSIC_5COLOR))
    if mode == "preview" and (print_top or config.craft_mode in native_crafts):
        _z_u8 = np.zeros((h, w), dtype=np.uint8)
        _z_f32 = np.zeros((h, w), dtype=np.float32)
        seg = SegmentationResult(
            gold_fill_mask=_z_u8.copy(),
            silk_mask=_z_u8.copy(),
            copper_under_mask=_z_u8.copy(),
            bare_fr4_mask=_z_u8.copy(),
            saliency_map=_z_f32,
            skin_guard_map=_z_f32,
            smoothed_rgb=work_rgb,
            detected_style="native_preview",
        )
    else:
        seg = segment_image_to_layers(work_rgb, config, board.px_per_mm)
        if print_top:
            # Retain saliency and style analysis but do not turn original colors
            # into copper, white characters, or exposed substrate.
            for mask in (seg.gold_fill_mask, seg.copper_under_mask, seg.silk_mask, seg.bare_fr4_mask):
                mask.fill(0)
    trace_config = config.model_copy(update={"enable_gold_lines": False}) if replace_strokes else config
    gold = extract_gold_lines(work_rgb, seg, trace_config, board)
    drc_config = (config.model_copy(update={"back_copper_solid": False, "back_mask_window": False})
                  if print_back else config)
    layers = compose_and_enforce_drc(seg, gold, drc_config, board)

    top_pol: Optional[str] = None
    bot_pol: Optional[str] = None

    # Front Side synthesis
    if print_top:
        layers.top_color_silk_rgba = np.dstack((work_rgb, layers.board_mask))
    elif config.craft_mode in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
        specs_top, ras_top, top_pol = build_subtractive_noncolor_layers(
            rgb,
            board,
            lineart_rgb=top_gold_mask,
            with_enig=(config.craft_mode == CraftMode.MASK_SILK_ENIG),
            unified=config.subtractive_style == "unified",
            regions=config.subtractive_style == "regions",
            white_mask=config.mask_color == MaskColor.WHITE,
            lineart_specs=layers.lineart_specs,
            fill_level=config.subtractive_fill_level,
            enable_copper_silhouette=config.enable_copper_silhouette,
            mirror_x=False,
            polarity=config.top_gold_mask_polarity,
            invert_silk_tone=_should_invert_silk_tone(config.mask_color, config.silk_color),
            silk_fill_mask=top_silk_fill_mask,
            local_lineart=top_local_lineart, line_threshold=config.top_gold_mask_threshold,
            declutter=config.top_gold_mask_declutter,
            plan=front_plan,
            edit_mask=top_edits,
            material_edits=front_materials(board, config, top_artwork, top_gold_mask),
            margin_mm=max(0.45, config.edge_clearance_mm),
            preview_fast=(mode == "preview"),
        )
        layers.native_images.update(specs_top)
        layers.gold_surface_mask = ras_top["gold"]
        layers.top_copper = ras_top["copper"]
        layers.top_mask_open = ras_top["mask_open"]
        layers.top_silk = ras_top["silk"]
        layers.top_color_silk_rgba = None
        layers.top_emboss_mask = ras_top["copper"] & ~ras_top["mask_open"]
        layers.top_gold_aa_alpha = ras_top["gold_aa"]
        layers.top_silk_aa_alpha = ras_top["silk_aa"]
        layers.gold_polylines = []
    elif config.craft_mode == CraftMode.ZERO_SILK_4TONE:
        specs_top, ras_top = decompose_4tone_native_images(rgb, board, mirror_x=False, use_esrgan=True)
        layers.native_images.update(specs_top)
        layers.gold_surface_mask = ras_top["gold"]
        layers.top_copper = ras_top["copper"]
        layers.top_mask_open = ras_top["mask_open"]
        layers.top_silk = ras_top["silk"]
        layers.top_color_silk_rgba = None
        layers.top_emboss_mask = ras_top["copper"] & ~ras_top["mask_open"]
        layers.top_gold_aa_alpha = ras_top["gold_aa"]
        layers.gold_polylines = []
        top_pol = "4tone"
    elif has_top_mask:
        if config.vector_engine == "native_image" and config.craft_mode in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART):
            top_pol = _apply_mask_pair(
                layers, work_rgb, config, "top", top_gold_mask, top_spot_gold_mask,
                back_rgb=rgb, local_lineart=top_local_lineart, edit_mask=top_edits, pins=front_pins,
                plan=front_plan, use_esrgan=True,
            )
        else:
            top_pol = _apply_mask_pair(layers, work_rgb, config, "top", top_gold_mask, top_spot_gold_mask,
                                       use_esrgan=True)
    elif config.craft_mode == CraftMode.COLOR_SILK_ENIG:
        layers = apply_color_silk_top(work_rgb, seg, gold, layers, artwork_config)
    elif config.craft_mode == CraftMode.PURE_GOLD_LINEART:
        _apply_pure_gold_lineart_side(layers, config, side="top")
    elif artwork_config.frame_style != FrameStyle.NONE:
        frame_mask, frame_lines = _raster_frame(board, config)
        frame_mask &= layers.board_mask
        layers.gold_surface_mask = layers.gold_surface_mask | frame_mask
        layers.top_copper = layers.top_copper | frame_mask
        layers.top_mask_open = layers.top_mask_open | frame_mask
        layers.top_silk = layers.top_silk & ~frame_mask
        layers.gold_polylines = [*layers.gold_polylines, *frame_lines]

    if board.outline_mm is not None and not print_top and not has_top_mask and config.craft_mode not in (
        CraftMode.PURE_GOLD_LINEART, CraftMode.ZERO_SILK_4TONE, CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY,
    ):
        _finish_shaped_side(layers, config, bottom=False)

    # Back Side synthesis (supports independent craft mode & custom AI gold mask!)
    if back_source is not None:
        back_source, bottom_gold_mask, bottom_spot_gold_mask, bottom_silk_fill_mask = _position_back_layers(
            board, config, back_source, bottom_gold_mask, bottom_spot_gold_mask, bottom_silk_fill_mask,
            has_custom_shape=has_custom_shape, standalone=back_rgb is None,
        )
        if back_rgb is not None or drawing_only:
            back_rgb = back_source
    back_cfg = config.model_copy(update={
        "back_mode": back_mode,
        "craft_mode": eff_back_craft,
        "mask_color": (MaskColor.WHITE if eff_back_craft == CraftMode.COLOR_SILK_ENIG
                       else (config.back_mask_color if config.back_craft_mode != "same" else config.mask_color)),
    })
    if mirrored_back and not mirror_layers:
        # A different rear process needs its own material separation. Reuse
        # already positioned sources and edits, with no second fit or AI pass.
        back_rgb = rgb[:, ::-1]
        bottom_gold_mask = None if top_gold_mask is None else top_gold_mask[:, ::-1]
        bottom_spot_gold_mask = None if top_spot_gold_mask is None else top_spot_gold_mask[:, ::-1]
        bottom_silk_fill_mask = None if top_silk_fill_mask is None else top_silk_fill_mask[:, ::-1]
        bottom_edits = None if top_edits is None else top_edits[:, ::-1]
        rear_pins = tuple((board.width_mm - x, y, board.width_mm - s, t) for x, y, s, t in front_pins)
        rear_plan = front_plan.mirror(board.width_mm) if front_plan else None
        bottom_local_lineart = top_local_lineart
        for field in ("gold_mask_mode", "gold_mask_polarity", "gold_mask_threshold",
                      "gold_mask_declutter", "gold_mask_thicken_mm", "spot_gold_mask_polarity",
                      "color_line_mode", "color_line_density", "color_line_width_mm", "ink_guard"):
            setattr(back_cfg, "bottom_" + field, getattr(config, "top_" + field))
    has_back_mask = bottom_gold_mask is not None or bottom_spot_gold_mask is not None or bottom_edits is not None
    automatic_card = (
        config.board_shape in (BoardShapeMode.WORK_BADGE, BoardShapeMode.CHAMFER_CARD)
        and back_mode == BackSideMode.AUTO_CARD_BACK and back_rgb is None and not has_back_mask
        and eff_back_craft in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY)
    )
    if automatic_card:
        # The card design is already in upright board coordinates. Bypass artwork
        # fitting and the generic metallic compass, then trace the material map once.
        back_rgb = np.full((54, 86, 3), 255, np.uint8)
    replace_back = mirror_layers or print_back or (back_rgb is not None and (
        eff_back_craft in native_crafts or
        (has_back_mask and eff_back_craft in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART))
    ))
    if not replace_back and board.outline_mm is None:
        layers = apply_back_side(work_rgb, layers, back_cfg, back_rgb=back_rgb)
    elif not replace_back:
        layers = apply_back_side(work_rgb, replace(layers, board=replace(board, back_view=True)),
                                 back_cfg.model_copy(update={"frame_style": FrameStyle.NONE}), back_rgb=back_rgb)
        layers.board = board

    if mirror_layers:
        bot_pol = top_pol
    elif print_back:
        _print_only_back(layers, back_cfg, work_rgb, back_rgb)
    elif eff_back_craft in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY) and back_rgb is not None:
        eff_bot_mask = config.back_mask_color if config.back_craft_mode != "same" else config.mask_color
        eff_bot_silk = config.back_silk_color if config.back_craft_mode != "same" else config.silk_color
        specs_bot, ras_bot, bot_pol = build_subtractive_noncolor_layers(
            back_rgb,
            board,
            lineart_rgb=bottom_gold_mask,
            with_enig=(eff_back_craft == CraftMode.MASK_SILK_ENIG),
            unified=not automatic_card and config.subtractive_style == "unified",
            regions=not automatic_card and config.subtractive_style == "regions",
            white_mask=eff_bot_mask == MaskColor.WHITE,
            lineart_specs=layers.lineart_specs,
            fill_level=0.0 if drawing_only else config.subtractive_fill_level,
            enable_copper_silhouette=config.enable_copper_silhouette and not drawing_only,
            mirror_x=True,
            polarity=back_cfg.bottom_gold_mask_polarity,
            invert_silk_tone=_should_invert_silk_tone(eff_bot_mask, eff_bot_silk),
            silk_fill_mask=bottom_silk_fill_mask,
            local_lineart=bottom_local_lineart, line_threshold=back_cfg.bottom_gold_mask_threshold,
            declutter=back_cfg.bottom_gold_mask_declutter,
            plan=rear_plan,
            edit_mask=bottom_edits,
            material_edits=(build_card_back(board, back_cfg, bottom_artwork) if automatic_card
                            else bottom_artwork[..., 3] if bottom_artwork is not None else None),
            margin_mm=max(0.45, config.edge_clearance_mm),
            preview_fast=(mode == "preview"),
        )
        layers.native_images.update(specs_bot)
        layers.bottom_gold_surface_mask = ras_bot["gold"]
        layers.bottom_copper = ras_bot["copper"]
        layers.bottom_mask_open = ras_bot["mask_open"]
        layers.bottom_silk = ras_bot["silk"]
        layers.bottom_color_silk_rgba = None
        layers.bottom_emboss_mask = ras_bot["copper"] & ~ras_bot["mask_open"]
        layers.bottom_gold_aa_alpha = ras_bot["gold_aa"]
        layers.bottom_silk_aa_alpha = ras_bot["silk_aa"]
        layers.bottom_gold_polylines = []
    elif eff_back_craft == CraftMode.ZERO_SILK_4TONE and back_rgb is not None:
        specs_bot, ras_bot = decompose_4tone_native_images(back_rgb, board, mirror_x=True, use_esrgan=True)
        layers.native_images.update(specs_bot)
        layers.bottom_gold_surface_mask = ras_bot["gold"]
        layers.bottom_copper = ras_bot["copper"]
        layers.bottom_mask_open = ras_bot["mask_open"]
        layers.bottom_silk = ras_bot["silk"]
        layers.bottom_color_silk_rgba = None
        layers.bottom_emboss_mask = ras_bot["copper"] & ~ras_bot["mask_open"]
        layers.bottom_gold_aa_alpha = ras_bot["gold_aa"]
        layers.bottom_gold_polylines = []
        bot_pol = "4tone"
    elif has_back_mask:
        back_work = _fit_back_rgb(back_rgb, w, h) if back_rgb is not None else (
            layers.bottom_color_silk_rgba[:, :, :3].copy() if layers.bottom_color_silk_rgba is not None
            else np.full((h, w, 3), MASK_PALETTES[back_cfg.mask_color]["fr4_mask"], dtype=np.uint8)
        )
        bot_pol = _apply_mask_pair(
            layers, back_work, back_cfg, "bottom", bottom_gold_mask, bottom_spot_gold_mask, back_rgb,
            local_lineart=bottom_local_lineart, edit_mask=bottom_edits, pins=rear_pins,
            plan=rear_plan, use_esrgan=True,
        )
    elif eff_back_craft == CraftMode.PURE_GOLD_LINEART and back_mode == BackSideMode.CUSTOM_IMAGE and back_rgb is not None:
        _apply_pure_gold_lineart_side(layers, back_cfg, side="bottom")
    elif board.outline_mm is not None and back_mode != BackSideMode.BACKLIT_WINDOW:
        custom = back_mode == BackSideMode.CUSTOM_IMAGE and back_rgb is not None
        _finish_shaped_side(layers, back_cfg, bottom=True, card=not custom)

    if not mirror_layers and eff_back_craft == CraftMode.MASK_SILK_ONLY and back_rgb is None and not has_back_mask:
        # The automatic collector back normally draws a metal frame and a compass.
        # In silk-only mode print those decorations instead of reopening the mask.
        if layers.bottom_gold_surface_mask is not None:
            layers.bottom_silk |= layers.bottom_gold_surface_mask
        layers.bottom_gold_polylines = []
        layers.bottom_gold_surface_mask = np.zeros_like(layers.board_mask)
        layers.bottom_mask_open = np.zeros_like(layers.board_mask)

    # The EPRO writer emits plated rings as through-hole PADs, independently
    # of the artwork IMAGEs. Include them in ordinary previews and area totals.
    if any(hole.plated_gold_ring for hole in board.holes):
        rings = _geometry_masks(board, config.edge_clearance_mm)[2]
        if config.craft_mode in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
            layers.top_copper |= rings
            layers.top_mask_open |= rings
            layers.gold_surface_mask |= rings
            layers.top_gold_aa_alpha[rings != 0] = 1.0
        if back_rgb is not None and eff_back_craft in (CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY):
            rings = rings[:, ::-1]
            layers.bottom_copper |= rings
            layers.bottom_mask_open |= rings
            layers.bottom_gold_surface_mask |= rings
            layers.bottom_gold_aa_alpha[rings != 0] = 1.0
    report = layers.drc_report
    if board.outline_mm is not None:
        layers.gold_polylines = _clip_shape_strokes(layers.gold_polylines, board, config, bottom=False)
        layers.bottom_gold_polylines = _clip_shape_strokes(layers.bottom_gold_polylines, board, config, bottom=True)
        report.gold_stroke_count = len(layers.gold_polylines)
        warning = _shape_risk(board, layers.board_mask)
        if warning:
            report.checks.append(DRCCheckItem(name="异形板窄桥", status="warn", detail=warning))
    if layers.top_color_silk_rgba is not None and top_artwork is not None:
        _paint_color(layers.top_color_silk_rgba, top_artwork)
    if layers.bottom_color_silk_rgba is not None and bottom_artwork is not None:
        _paint_color(layers.bottom_color_silk_rgba, bottom_artwork)
    if config.mono_shading_mode != "none":
        apply_mono_shading_to_layers(layers, work_rgb, config, bottom=False, vectorize=(mode == "export"))
        if back_rgb is not None and not mirror_layers and not automatic_card:
            apply_mono_shading_to_layers(
                layers, _fit_back_rgb(back_rgb, w, h), config, bottom=True, vectorize=(mode == "export"),
            )
    _finish_color_print(layers, config, mirror=mirror_layers)
    if mirror_layers:
        _mirror_front_layers(layers)
    report.top_enig_area_pct = _side_area_percent(layers, bottom=False)
    report.bottom_enig_area_pct = _side_area_percent(layers, bottom=True)
    report.total_enig_area_pct = round(report.top_enig_area_pct + report.bottom_enig_area_pct, 2)
    is_enig = config.surface_finish == SurfaceFinish.ENIG
    area_note = "沉金券按 20% 预警，实际以订单审核为准。" if is_enig else "当前表面处理未选择沉金。"
    report.jlcpcb_promo_eligible = (
        report.jlcpcb_promo_eligible and min(board.width_mm, board.height_mm) >= 10
        and 0.8 <= config.board_thickness_mm <= 1.6
        and (config.surface_finish == SurfaceFinish.OSP or (is_enig and report.total_enig_area_pct <= 20))
    )
    report.checks.append(DRCCheckItem(
        name="双面露铜面积估算",
        status="warn" if is_enig and report.total_enig_area_pct > 20.0 else "pass",
        detail=(f"正面 {report.top_enig_area_pct:.2f}% + 背面 {report.bottom_enig_area_pct:.2f}%"
                f" ≈ {report.total_enig_area_pct:.2f}%。以单面板面积为基准。{area_note}"),
    ))
    if config.craft_mode != CraftMode.MASK_SILK_ONLY or eff_back_craft != CraftMode.MASK_SILK_ONLY:
        if config.surface_finish == SurfaceFinish.OSP and report.total_enig_area_pct > 0:
            report.checks.append(DRCCheckItem(name="表面处理", status="warn", detail="OSP 开窗不会呈现金色。"))
    if config.board_thickness_mm < 0.8 or config.board_thickness_mm > 1.6:
        report.checks.append(DRCCheckItem(name="板厚", status="warn", detail="当前板厚超出常规双层打样券的 0.8–1.6 mm 范围。"))
    if print_top or layers.native_images:
        # Earlier rule checks apply to the automatic separation, before native
        # IMAGE replacement. Never claim its line widths were measured here.
        preliminary = {"Minimum ENIG gold trace width", "Minimum copper spacing and gold framing",
                       "Micro-island and sliver cleanup"}
        if print_top and print_back:
            preliminary.add("Board-edge copper keepout")
        report.checks = [item for item in report.checks if item.name not in preliminary]
    if layers.native_images:
        _check_frame_spacing(layers, config)
        if layers.top_color_silk_rgba is None and layers.bottom_color_silk_rgba is None:
            _check_final_silk(layers, config)
        report.checks.append(DRCCheckItem(
            name="原生矢量图形", status="warn",
            detail="已生成矢量图层。细线宽度、最小间距、板边及孔位请在嘉立创 EDA 中复核并运行 DRC。",
        ))
    low_res_parts = []
    for label, shape in (("正面", orig_front_shape), ("背面", orig_back_shape)):
        if shape is not None:
            sh, sw = shape
            if min(sh, sw) < 500 or max(sh, sw) < 720:
                low_res_parts.append(f"{label} {sw}×{sh} px")
    if low_res_parts:
        report.checks.append(DRCCheckItem(
            name="原图分辨率检查", status="warn",
            detail=f"检测到低分辨率原图（{'，'.join(low_res_parts)}），可能导致彩印模糊或线稿粗糙，建议替换为短边 ≥ 600 px 的完整原图。",
        ))
    report.passed = all(check.status != "warn" for check in report.checks[1:])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PipelineOutput(
        config=config,
        segmentation=seg,
        gold_lines=gold,
        layers=layers,
        elapsed_ms=elapsed_ms,
        top_mask_polarity=top_pol,
        bottom_mask_polarity=bot_pol,
        mirrored_back=mirrored_back,
        top_ink_report=top_ink_report,
        bottom_ink_report=top_ink_report if mirrored_back else bottom_ink_report,
    )


def _apply_metal_sheen(
    rgb: np.ndarray,
    gold_mask: np.ndarray,
    finish: SurfaceFinish,
    lx: float,
    ly: float,
    baked_lighting: bool = True,
    aa_alpha: Optional[np.ndarray] = None,
) -> None:
    gold = gold_mask > 0
    has_aa = aa_alpha is not None and aa_alpha.shape == gold.shape and bool(np.any(aa_alpha > 0))
    if not np.any(gold) and not has_aa:
        return
    h, w = gold.shape
    fin_pal = FINISH_PALETTES[finish]
    base_c = np.array(fin_pal["base"], dtype=np.float32)

    if not baked_lighting:
        if has_aa:
            a = np.clip(aa_alpha, 0.0, 1.0)[..., None]
            rgb[:] = rgb * (1.0 - a) + base_c * a
        else:
            rgb[gold] = base_c
        return

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / max(1.0, float(w))) - 0.5
    yn = (yy / max(1.0, float(h))) - 0.5
    proj = xn * lx + yn * ly
    sheen = 0.5 + 0.5 * np.cos(proj * 3.2)
    spec = np.power(np.clip(sheen, 0.0, 1.0), 2.0)

    gold_f = cv2.GaussianBlur(aa_alpha.astype(np.float32) if has_aa else gold.astype(np.float32), (0, 0), 0.5)
    gx_g = cv2.Sobel(gold_f, cv2.CV_32F, 1, 0, ksize=3)
    gy_g = cv2.Sobel(gold_f, cv2.CV_32F, 0, 1, ksize=3)
    bevel = np.clip((gx_g * lx + gy_g * ly) * 0.14, -0.06, 0.18)

    shadow_c = np.array(fin_pal["shadow"], dtype=np.float32)
    hi_c = np.array(fin_pal["highlight"], dtype=np.float32)

    t = np.clip(0.32 + spec * 0.56 + bevel, 0.0, 1.0)
    low_mask = t < 0.45
    t_low = np.clip(t / 0.45, 0.0, 1.0)[..., None]
    t_hi = np.clip((t - 0.45) / 0.55, 0.0, 1.0)[..., None]
    gold_rgb_low = shadow_c * (1.0 - t_low) + base_c * t_low
    gold_rgb_hi = base_c * (1.0 - t_hi) + hi_c * t_hi
    gold_rgb = np.where(low_mask[..., None], gold_rgb_low, gold_rgb_hi)
    if has_aa:
        coverage = np.clip(aa_alpha, 0.0, 1.0)[..., None]
    else:
        coverage = cv2.GaussianBlur(gold.astype(np.float32), (0, 0), 0.45)
        coverage = np.where(gold, np.maximum(coverage, 0.88), coverage * 0.65)[..., None]
    rgb[:] = rgb * (1.0 - coverage) + gold_rgb * coverage


_PREVIEW_COVERAGE_LOCK = threading.Lock()


def _preview_coverage(
    layers: ManufacturingLayers, bottom: bool, *, metal: bool,
) -> Optional[np.ndarray]:
    """Integrate native contours without expanding their edges onto adjacent pixels."""
    if metal:
        layer_id = 6 if bottom else 5
        fallback = layers.bottom_gold_aa_alpha if bottom else layers.top_gold_aa_alpha
    else:
        layer_id = 4 if bottom else 3
        fallback = layers.bottom_silk_aa_alpha if bottom else layers.top_silk_aa_alpha
    if fallback is not None and fallback.shape != layers.board_mask.shape:
        fallback = None
    with _PREVIEW_COVERAGE_LOCK:
        cached = layers.preview_coverage.get(layer_id)
    if cached is not None:
        return cached

    color = layers.bottom_color_silk_rgba if bottom else layers.top_color_silk_rgba
    images = layers.native_images.get(layer_id)
    # The colour-print workflow already computed exact coverage for the print knockout.
    if color is not None or not images:
        return fallback
    specs = images if isinstance(images, list) else [images]
    board = layers.board
    size = (board.width_px, board.height_px)
    if metal:
        # Separate copper and opening drawings (e.g. four-tone artwork) can expose
        # bare substrate. Only use the opening alone if copper follows every path.
        copper = layers.native_images.get(2 if bottom else 1, [])
        solids = copper if isinstance(copper, list) else [copper]
        if not all(any(spec is solid for solid in solids) for spec in specs):
            return fallback
        coverage = fitted_coverage(layers, bottom, size)
    else:
        extent = (round(board.width_mm * MM_TO_MIL, 3), round(board.height_mm * MM_TO_MIL, 3))
        coverage = np.zeros(layers.board_mask.shape, np.float32)
        for spec in specs:
            np.maximum(coverage, image_coverage(spec, extent, size, bottom), out=coverage)
    if fallback is not None and fallback.shape == coverage.shape:
        coverage = np.maximum(coverage, np.clip(fallback, 0.0, 1.0))
    with _PREVIEW_COVERAGE_LOCK:
        layers.preview_coverage[layer_id] = coverage
    return coverage


def render_pcb_preview(
    layers: ManufacturingLayers,
    config: ProcessConfig,
    light_angle_deg: float = 35.0,
    side: Literal["top", "bottom"] = "top",
    baked_lighting: bool = True,
) -> np.ndarray:
    """Render a physically-inspired RGBA preview of the Top or Bottom PCB face."""
    h, w = layers.board_mask.shape
    rad = math.radians(light_angle_deg)
    lx, ly = math.cos(rad), math.sin(rad)

    is_bottom = side == "bottom"
    eff_craft = (config.craft_mode if (not is_bottom or config.back_craft_mode == "same")
                 else CraftMode(config.back_craft_mode))
    eff_mask_color = (config.back_mask_color if (is_bottom and config.back_craft_mode != "same")
                      else config.mask_color)

    board_alpha = layers.board_mask[:, ::-1] if is_bottom else layers.board_mask
    color_rgba = layers.bottom_color_silk_rgba if is_bottom else layers.top_color_silk_rgba
    gold_mask = (layers.bottom_gold_surface_mask if (is_bottom and layers.bottom_gold_surface_mask is not None)
                 else (np.zeros((h, w), np.uint8) if is_bottom else layers.gold_surface_mask))
    gold_aa = _preview_coverage(layers, is_bottom, metal=True) if baked_lighting else None
    emboss_mask = layers.bottom_emboss_mask if is_bottom else layers.top_emboss_mask

    canvas = np.zeros((h, w, 4), dtype=np.uint8)

    # Branch 1: JLCPCB Color Silkscreen + ENIG SSR Mode
    if eff_craft == CraftMode.COLOR_SILK_ENIG and color_rgba is not None:
        # Routed edges and drills use board_alpha independently of the ink.
        base = preview_underlay(layers, config, is_bottom)
        rgb = np.asarray(base.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

        if baked_lighting and emboss_mask is not None and np.any(emboss_mask):
            ef = cv2.GaussianBlur((emboss_mask > 0).astype(np.float32), (0, 0), 1.0)
            gx_e = cv2.Sobel(ef, cv2.CV_32F, 1, 0, ksize=3)
            gy_e = cv2.Sobel(ef, cv2.CV_32F, 0, 1, ksize=3)
            relief = np.clip((gx_e * lx + gy_e * ly) * 10.0, -10.0, 10.0)
            not_gold = (gold_mask == 0)
            for c in range(3):
                rgb[:, :, c] = np.clip(rgb[:, :, c] + relief * not_gold, 0.0, 255.0)

        # The 3D shader supplies its own metal through the separate coverage map.
        if baked_lighting:
            _apply_metal_sheen(rgb, gold_mask, config.surface_finish, lx, ly, aa_alpha=gold_aa)
            board_f = cv2.GaussianBlur((board_alpha > 0).astype(np.float32), (0, 0), 1.3)
            gx_b = cv2.Sobel(board_f, cv2.CV_32F, 1, 0, ksize=3)
            gy_b = cv2.Sobel(board_f, cv2.CV_32F, 0, 1, ksize=3)
            edge_shade = np.clip((gx_b * lx + gy_b * ly) * 22.0, -18.0, 22.0)
            for c in range(3):
                rgb[:, :, c] = np.clip(rgb[:, :, c] + edge_shade, 0.0, 255.0)

        canvas[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        canvas[:, :, 3] = board_alpha
        return canvas

    # Branch 2: Pure Mirror-Gold Lineart OR Classic 5-Color Mode
    mask_pal = MASK_PALETTES[eff_mask_color]
    copper = layers.bottom_copper if is_bottom else layers.top_copper
    mask_open = layers.bottom_mask_open if is_bottom else layers.top_mask_open
    silk_layer = (layers.bottom_silk if (is_bottom and layers.bottom_silk is not None)
                  else (np.zeros((h, w), np.uint8) if is_bottom else layers.top_silk))

    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[:, :] = np.array(mask_pal["fr4_mask"], dtype=np.float32)

    if eff_craft != CraftMode.PURE_GOLD_LINEART:
        copper_under = (copper > 0) & (mask_open == 0)
        rgb[copper_under] = np.array(mask_pal["copper_mask"], dtype=np.float32)

        if baked_lighting:
            # Metal already has its own continuous bevel. Avoid a second, binary
            # contour around it when shading copper beneath the solder mask.
            relief_mask = copper_under if gold_aa is not None else copper > 0
            copper_f = cv2.GaussianBlur(relief_mask.astype(np.float32), (0, 0), 1.0)
            gx_c = cv2.Sobel(copper_f, cv2.CV_32F, 1, 0, ksize=3)
            gy_c = cv2.Sobel(copper_f, cv2.CV_32F, 0, 1, ksize=3)
            relief = np.clip((gx_c * lx + gy_c * ly) * 12.0, -12.0, 12.0)
            for c in range(3):
                rgb[:, :, c] = np.clip(rgb[:, :, c] + relief * (mask_open == 0), 0.0, 255.0)

        bare_fr4 = (mask_open > 0) & (copper == 0)
        rgb[bare_fr4] = np.array(BARE_FR4_RGB, dtype=np.float32)

        eff_silk_color = (config.back_silk_color if (is_bottom and config.back_craft_mode != "same")
                          else config.silk_color)
        silk_rgb = np.array(
            SILK_PALETTES[eff_silk_color] if eff_craft in (
                CraftMode.MASK_SILK_ENIG, CraftMode.MASK_SILK_ONLY, CraftMode.ZERO_SILK_4TONE,
            ) else mask_pal["silk"],
            dtype=np.float32,
        )
        silk_aa = _preview_coverage(layers, is_bottom, metal=False)
        if silk_aa is not None and np.any(silk_aa > 0):
            sa = np.clip(silk_aa, 0.0, 1.0)[..., None]
            rgb[:] = rgb * (1.0 - sa) + silk_rgb * sa
        else:
            silk = silk_layer > 0
            rgb[silk] = silk_rgb

    if baked_lighting:
        # The WebGL albedo omits the metal, which the shader adds from its own map.
        _apply_metal_sheen(rgb, gold_mask, config.surface_finish, lx, ly, aa_alpha=gold_aa)
        board_f = cv2.GaussianBlur((board_alpha > 0).astype(np.float32), (0, 0), 1.4)
        gx_b = cv2.Sobel(board_f, cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(board_f, cv2.CV_32F, 0, 1, ksize=3)
        edge_shade = np.clip((gx_b * lx + gy_b * ly) * 24.0, -20.0, 24.0)
        for c in range(3):
            rgb[:, :, c] = np.clip(rgb[:, :, c] + edge_shade, 0.0, 255.0)

    canvas[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    canvas[:, :, 3] = board_alpha
    return canvas


def render_pbr_metal_for_side(layers: ManufacturingLayers, side: Literal["top", "bottom"]) -> np.ndarray:
    """Return packed RGB uint8 metal/emboss/board-cutout texture for WebGL2 3D PBR shader."""
    aa = _preview_coverage(layers, side == "bottom", metal=True)
    if side == "bottom":
        board_mask = layers.board_mask[:, ::-1]
        gold = layers.bottom_gold_surface_mask if layers.bottom_gold_surface_mask is not None else np.zeros_like(board_mask)
        emboss = layers.bottom_emboss_mask if layers.bottom_emboss_mask is not None else (
            (layers.bottom_copper > 0) & (layers.bottom_mask_open == 0)
        ).astype(np.uint8) * 255
    else:
        board_mask = layers.board_mask
        gold = layers.gold_surface_mask
        emboss = layers.top_emboss_mask if layers.top_emboss_mask is not None else (
            (layers.top_copper > 0) & (layers.top_mask_open == 0)
        ).astype(np.uint8) * 255
    if aa is not None:
        gold = np.rint(aa * 255).clip(0, 255).astype(np.uint8)
    return render_pbr_metal_map(gold, emboss, board_mask, antialiased=aa is not None)


def _ink_preview(
    mask: np.ndarray, coverage: Optional[np.ndarray],
    background: tuple[int, int, int], foreground: tuple[int, int, int],
) -> np.ndarray:
    """Use the same fractional edges while the higher-resolution proof is loading."""
    palette = np.rint(np.linspace(background, foreground, 256)).astype(np.uint8)
    if coverage is None or not np.any(coverage):
        return palette[(mask > 0).astype(np.uint8) * 255]
    levels = np.rint(coverage * 255).clip(0, 255).astype(np.uint8)
    return palette[levels]


def render_layer_view(
    output: PipelineOutput,
    view: str,
    light_angle_deg: float = 35.0,
    side: Literal["top", "bottom"] = "top",
) -> np.ndarray:
    """Render an RGBA (or RGB for pbr_metal) image for any studio inspection view."""
    layers = output.layers
    seg = output.segmentation
    h, w = layers.board_mask.shape
    is_bottom = side == "bottom"
    alpha = layers.board_mask[:, ::-1] if is_bottom else layers.board_mask

    if view == "composite":
        return render_pcb_preview(layers, output.config, light_angle_deg=light_angle_deg, side=side, baked_lighting=True)
    if view == "pbr_albedo":
        return render_pcb_preview(layers, output.config, light_angle_deg=light_angle_deg, side=side, baked_lighting=False)
    if view == "pbr_metal":
        return render_pbr_metal_for_side(layers, side=side)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha

    if view == "top_copper":
        copper = layers.bottom_copper if is_bottom else layers.top_copper
        rgba[:, :, :3] = (18, 22, 28)
        rgba[copper > 0, :3] = (232, 168, 72)
    elif view == "top_mask":
        mask_open = layers.bottom_mask_open if is_bottom else layers.top_mask_open
        rgba[:, :, :3] = (16, 20, 32)
        rgba[mask_open > 0, :3] = (130, 108, 255)
    elif view == "top_silk":
        color_rgba = layers.bottom_color_silk_rgba if is_bottom else layers.top_color_silk_rgba
        if color_rgba is not None:
            rgba[:, :, :3] = (22, 24, 30)
            a_f = color_rgba[:, :, 3:4].astype(np.float32) / 255.0
            blended = rgba[:, :, :3].astype(np.float32) * (1.0 - a_f) + color_rgba[:, :, :3].astype(np.float32) * a_f
            rgba[:, :, :3] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            silk = (layers.bottom_silk if (is_bottom and layers.bottom_silk is not None)
                    else (np.zeros((h, w), np.uint8) if is_bottom else layers.top_silk))
            rgba[:, :, :3] = _ink_preview(
                silk, _preview_coverage(layers, is_bottom, metal=False), (20, 24, 30), (246, 248, 252),
            )
    elif view == "gold_vectors":
        px_per_mm = layers.board.px_per_mm
        polylines = layers.bottom_gold_polylines if is_bottom else layers.gold_polylines
        gold_surf = (layers.bottom_gold_surface_mask if (is_bottom and layers.bottom_gold_surface_mask is not None)
                     else (np.zeros((h, w), np.uint8) if is_bottom else layers.gold_surface_mask))
        bgr_canvas = _ink_preview(
            gold_surf, _preview_coverage(layers, is_bottom, metal=True), (22, 16, 14), (80, 188, 242),
        )
        for poly in polylines:
            pts = np.round(poly.points_mm * px_per_mm).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) < 2:
                continue
            thickness = max(1, int(round(poly.width_mm * px_per_mm)))
            color_bgr = (92, 218, 255) if poly.tier == "primary" else (112, 160, 236)
            cv2.polylines(bgr_canvas, [pts], isClosed=poly.closed, color=color_bgr, thickness=thickness, lineType=cv2.LINE_AA)
        rgba[:, :, :3] = cv2.cvtColor(bgr_canvas, cv2.COLOR_BGR2RGB)
    elif view == "saliency":
        sal_u8 = np.clip(seg.saliency_map * 255.0, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(sal_u8, cv2.COLORMAP_INFERNO)
        rgba[:, :, :3] = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    elif view == "drc_overlay":
        comp = render_pcb_preview(layers, output.config, light_angle_deg=light_angle_deg, side=side)
        rgba[:, :, :3] = (comp[:, :, :3].astype(np.float32) * 0.55).astype(np.uint8)
        gold_surf = (layers.bottom_gold_surface_mask if (is_bottom and layers.bottom_gold_surface_mask is not None)
                     else (np.zeros((h, w), np.uint8) if is_bottom else layers.gold_surface_mask))
        rgba[gold_surf > 0, :3] = (255, 214, 88)
        cnts, _ = cv2.findContours(alpha, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        cv2.drawContours(bgr, cnts, -1, (80, 255, 130), 2)
        rgba[:, :, :3] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif view == "bottom_copper":
        rgba[:, :, :3] = (18, 22, 28)
        rgba[layers.bottom_copper > 0, :3] = (72, 168, 214)
    else:
        return render_pcb_preview(layers, output.config, light_angle_deg=light_angle_deg, side=side)

    return rgba
