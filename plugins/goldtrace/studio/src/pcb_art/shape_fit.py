"""Fit artwork and its source-space masks to the routed board in one transform."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import blake2b
from threading import Lock
from typing import Literal

import cv2
import numpy as np

from .drc import _geometry_masks
from .color_craft import artwork_frame_paths
from .frame_clearance import RESERVE, required_gap
from .models import BoardGeometry, BoardShapeMode, CraftMode, FrameStyle, ProcessConfig
from .semantic_select import subject_mask
from .shapes import flat_background_mask


def _native_copper(config: ProcessConfig, bottom: bool) -> bool:
    craft = config.craft_mode
    if bottom and config.back_craft_mode != "same":
        craft = CraftMode(config.back_craft_mode)
    return (config.vector_engine == "native_image"
            and craft in (CraftMode.COLOR_SILK_ENIG, CraftMode.PURE_GOLD_LINEART, CraftMode.MASK_SILK_ENIG)
            and not config.color_print_only(bottom=bottom))


def _framed(config: ProcessConfig, bottom: bool) -> bool:
    # Ordinary white-board ENIG creates its own material artwork without
    # separate frame polylines. The original contour still needs edge room.
    craft = config.back_craft_mode if bottom and config.back_craft_mode != "same" else config.craft_mode
    return (config.frame_style != FrameStyle.NONE and craft != CraftMode.MASK_SILK_ENIG
            and _native_copper(config, bottom))


def should_fit_shape(config: ProcessConfig, *, bottom: bool = False,
                     has_custom_shape: bool = True, board: BoardGeometry | None = None,
                     rgb: np.ndarray | None = None) -> bool:
    if config.shape_fit == "cover":
        return False
    if config.board_shape == BoardShapeMode.ROUNDED_RECT:
        if config.shape_fit == "contain":
            return True
        if board is None or rgb is None:
            return False
        # A mild crop preserves existing card layouts and their back-position
        # adjustments. Losing over a quarter of a picture can remove a face
        # entirely. Compare each source to the *actual* board independently.
        height, width = rgb.shape[:2]
        ratio = width * board.height_mm / (height * board.width_mm)
        return min(ratio, 1 / ratio) < .75
    # A profile traced from the front already fits that image. An independent
    # drawing on the reverse still needs to fit the mirrored usable area.
    if bottom:
        return True
    if config.board_shape == BoardShapeMode.CUSTOM_MASK:
        return has_custom_shape
    return config.board_shape in (
        BoardShapeMode.CIRCLE_BADGE, BoardShapeMode.GOTHIC_ARCH,
        BoardShapeMode.ARKNIGHTS_PASS, BoardShapeMode.TORII_GATE, BoardShapeMode.WORK_BADGE,
        BoardShapeMode.CHAMFER_CARD,
    )


def _resolve_focus_rect(config: ProcessConfig, bottom: bool) -> tuple[float, float, float, float] | None:
    """Return explicit focus rect or compact bounding box of keep zones."""
    side = "bottom" if bottom else "top"
    raw = getattr(config, f"{side}_focus_rect", None)
    if raw is not None and len(raw) == 4:
        x0, y0, x1, y1 = (float(v) for v in raw)
        if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
            return (x0, y0, x1, y1)
    zones = getattr(config, f"{side}_ink_zones", None) or []
    keep_rects = []
    for z in zones:
        kind = z.get("kind") if isinstance(z, dict) else getattr(z, "kind", None)
        rect = z.get("rect") if isinstance(z, dict) else getattr(z, "rect", None)
        if kind == "keep" and rect and len(rect) == 4:
            x0, y0, x1, y1 = (float(v) for v in rect)
            if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
                keep_rects.append((x0, y0, x1, y1))
    if not keep_rects:
        return None
    bx0 = min(r[0] for r in keep_rects)
    by0 = min(r[1] for r in keep_rects)
    bx1 = max(r[2] for r in keep_rects)
    by1 = max(r[3] for r in keep_rects)
    if (bx1 - bx0) * (by1 - by0) <= 0.45:
        return (bx0, by0, bx1, by1)
    return None


def _importance(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    focus_rect: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Prefer a supplied cutout. Otherwise weight contrast to the border and local detail."""
    h, w = rgb.shape[:2]
    size = max(2, round(160 * w / max(w, h))), max(2, round(160 * h / max(w, h)))
    if alpha is not None:
        opacity = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        if .002 < opacity.mean() < .965:
            out = opacity
            if focus_rect is not None:
                fx0, fy0, fx1, fy1 = focus_rect
                sh, sw = out.shape
                ix0, ix1 = max(0, int(np.floor(fx0 * sw))), min(sw, int(np.ceil(fx1 * sw)))
                iy0, iy1 = max(0, int(np.floor(fy0 * sh))), min(sh, int(np.ceil(fy1 * sh)))
                if ix1 > ix0 and iy1 > iy0:
                    boost = np.zeros_like(out)
                    boost[iy0:iy1, ix0:ix1] = 1.0
                    boost = cv2.GaussianBlur(boost, (0, 0), max(1.0, 0.04 * min(sw, sh)))
                    out = out * (1.0 + 2.5 * boost) + 0.45 * boost
            return out

    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))
    contrast = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    detail = np.abs(lab[:, :, 0] - cv2.GaussianBlur(lab[:, :, 0], (0, 0), 2))
    salience = np.clip((contrast - 8) / 48, 0, 1) + np.minimum(detail / 22, 1.0)
    y, x = np.indices(salience.shape, dtype=np.float32)
    # In dense illustrations the background may be just as textured as the subject.
    # Favor the upper central detail without pinning sparse, off-center subjects there.
    busy = np.mean(salience > .2) > .4
    anchor = .32 if busy else .46
    distance = ((x + .5) / size[0] - .5)**2 + ((y + .5) / size[1] - anchor)**2
    if salience.mean() < .005:
        out = np.exp(-12 * distance)
    elif busy:
        out = salience * (.03 + np.exp(-14 * distance))
    else:
        out = salience * (.5 + np.exp(-7 * distance))
    if focus_rect is not None:
        fx0, fy0, fx1, fy1 = focus_rect
        sh, sw = out.shape
        ix0, ix1 = max(0, int(np.floor(fx0 * sw))), min(sw, int(np.ceil(fx1 * sw)))
        iy0, iy1 = max(0, int(np.floor(fy0 * sh))), min(sh, int(np.ceil(fy1 * sh)))
        if ix1 > ix0 and iy1 > iy0:
            boost = np.zeros_like(out)
            boost[iy0:iy1, ix0:ix1] = 1.0
            boost = cv2.GaussianBlur(boost, (0, 0), max(1.0, 0.04 * min(sw, sh)))
            out = out * (1.0 + 2.5 * boost) + 0.45 * boost
    return out


@dataclass(frozen=True)
class _Placement:
    # Coordinates in physical board fractions, independent of preview pixel resolution.
    x: float
    y: float
    width: float
    height: float
    header: float = 0.
    clockwise: bool = False


# The fixed-geometry containment search uses only the shape, clearances and
# input dimensions. Keep a short list of results, never artwork or pixel masks.
_CONTAINMENT: OrderedDict[bytes, _Placement] = OrderedDict()
_CONTAINMENT_LOCK = Lock()


def _containment_key(board: BoardGeometry, config: ProcessConfig, source_shape: tuple[int, int],
                     bottom: bool) -> bytes:
    geometry = (board.width_mm, board.height_mm, board.corner_radius_mm, board.shape_mode,
                board.holes, getattr(board, "back_view", False), bottom, source_shape)
    digest = blake2b(repr(geometry).encode(), digest_size=24)
    # Pin moves, line styling and colours do not affect the usable rectangle.
    focus = _resolve_focus_rect(config, bottom)
    rules = (config.board_shape, config.shape_auto_rotate, config.shape_margin_mm,
             config.edge_clearance_mm, _native_copper(config, bottom), _framed(config, bottom), focus)
    digest.update(repr(rules).encode())
    if _framed(config, bottom):
        frame = (config.frame_style, config.min_copper_spacing_mm, config.min_copper_width_mm,
                 config.hole_margin_mm, config.solder_mask_expansion_mm, config.silk_clearance_mm)
        digest.update(repr(frame).encode())
    for loop in (board.outline_mm, *board.cutouts_mm):
        if loop is None:
            digest.update(b"none")
        else:
            digest.update(repr((loop.shape, loop.dtype)).encode())
            digest.update(np.ascontiguousarray(loop))
    return digest.digest()


# Upright board fractions x, y, width, height, with a clockwise angle only
# when needed. Four-coordinate anchors from earlier projects remain valid.
EditFrame = tuple[float, float, float, float] | tuple[float, float, float, float, Literal[90]]


def back_trim(height: int, width: int, aspect: float, position: float) -> tuple[bool, int]:
    """Use the same integer crop for the image, its masks and the brush registration."""
    vertical = width / height < aspect
    excess = height - width / aspect if vertical else width - height * aspect
    length = height if vertical else width
    return vertical, min(length - 1, round(abs(2 * position - 1) * excess))


def artwork_frame(board: BoardGeometry, config: ProcessConfig, rgb: np.ndarray,
                  *, bottom: bool, alpha: np.ndarray | None = None,
                  has_custom_shape: bool = True) -> EditFrame:
    """Locate the original image in the same outside view used by the line editor."""
    if should_fit_shape(config, bottom=bottom, has_custom_shape=has_custom_shape, board=board, rgb=rgb):
        p = _place(board, config, rgb, alpha, bottom)
        frame = float(p.x), float(p.y), float(p.width), float(p.height)
        return (*frame, 90) if p.clockwise else frame
    height, width = rgb.shape[:2]
    aspect = board.width_mm / board.height_mm
    scale = max(1 / width, 1 / (aspect * height))
    w, h = width * scale, height * scale * aspect
    x, y = (1 - w) / 2, (1 - h) / 2
    if bottom:
        position = config.back_crop_position
        vertical, trim = back_trim(height, width, aspect, position)
        half_shift = trim * (.5 if position < .5 else -.5)
        if vertical:
            y += half_shift * h / height
        else:
            x += half_shift * w / width
    return x, y, w, h


def project_line_edits(edits: np.ndarray, origin: EditFrame, current: EditFrame,
                       board: BoardGeometry) -> np.ndarray:
    """Project the unchanged brush master directly onto this board, without accumulating resizes."""
    if len(origin) == len(current) and np.allclose(origin, current, atol=1e-10, rtol=0):
        return edits
    x, y, w, h = origin[:4]
    new_x, new_y, new_w, new_h = current[:4]
    # Rotate the original pixel grid losslessly before mapping its new bounds.
    # The reverse face is already in outside view, so no second mirror is needed.
    if len(origin) < len(current):
        edits = cv2.rotate(edits, cv2.ROTATE_90_CLOCKWISE)
        x, y, w, h = 1 - y - h, x, h, w
    elif len(origin) > len(current):
        edits = cv2.rotate(edits, cv2.ROTATE_90_COUNTERCLOCKWISE)
        x, y, w, h = y, 1 - x - w, h, w
    height, width = edits.shape
    density = max(height, width) / max(board.width_mm, board.height_mm)
    out_w = max(1, round(board.width_mm * density))
    out_h = max(1, round(board.height_mm * density))
    # Map pixel centers through source coordinates. Both sides are already upright.
    sx = new_w / w * out_w / width
    sy = new_h / h * out_h / height
    tx = (new_x - x * new_w / w) * out_w + (sx - 1) / 2
    ty = (new_y - y * new_h / h) * out_h + (sy - 1) / 2
    matrix = np.array([[sx, 0., tx], [0., sy, ty]])
    # Only a background erase may continue across a newly revealed margin.
    # Replicating a black pen stroke there would draw a long horizontal/vertical spike.
    projected = cv2.warpAffine(edits, matrix, (out_w, out_h), flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REPLICATE)
    if np.any(edits == 0):
        columns = (np.arange(out_w) - tx) / sx
        rows = (np.arange(out_h) - ty) / sy
        outside = ((columns < -.5) | (columns >= width - .5))[None, :]
        outside = outside | ((rows < -.5) | (rows >= height - .5))[:, None]
        projected[outside & (projected == 0)] = 128
    return projected


def _focus_core_mask(h: int, w: int, focus_rect: tuple[float, float, float, float]) -> np.ndarray:
    fx0, fy0, fx1, fy1 = focus_rect
    rw, rh = fx1 - fx0, fy1 - fy0
    ix0 = max(0, int(np.floor((fx0 + 0.12 * rw) * w)))
    ix1 = min(w, int(np.ceil((fx1 - 0.12 * rw) * w)))
    iy0 = max(0, int(np.floor((fy0 + 0.12 * rh) * h)))
    iy1 = min(h, int(np.ceil((fy1 - 0.12 * rh) * h)))
    if ix1 - ix0 < 2:
        cx = int(round(0.5 * (fx0 + fx1) * w))
        ix0, ix1 = max(0, cx - 1), min(w, cx + 1)
    if iy1 - iy0 < 2:
        cy = int(round(0.5 * (fy0 + fy1) * h))
        iy0, iy1 = max(0, cy - 1), min(h, cy + 1)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[iy0:iy1, ix0:ix1] = 1
    return mask


def _protected_subject(
    rgb: np.ndarray,
    alpha: np.ndarray | None,
    focus_rect: tuple[float, float, float, float] | None = None,
) -> np.ndarray | None:
    """Return pixels that must fit, or request whole-image placement if unsure."""
    h, w = rgb.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(h, w)
        h, w = max(1, round(h * scale)), max(1, round(w * scale))
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    focus_core = _focus_core_mask(h, w, focus_rect) if focus_rect is not None else None
    result: np.ndarray | None = None
    if alpha is not None:
        opaque = alpha > 32
        if .002 < opaque.mean() < .965:
            result = opaque.astype(np.uint8)

    if result is None:
        # Keep *all* strokes of a drawing on a plain background, including floating
        # accessories and transparent-looking white gaps inside the character.
        ink = flat_background_mask(rgb)
        if ink is not None:
            contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ink, contours, -1, 1, cv2.FILLED)
            result = ink

    if result is None:
        # With a detailed scene preserve the top down through the upper body. This
        # also covers flowing hair above a bent head. A small local region (e.g. a
        # face in a close-up) is insufficient evidence for cropping the rest.
        subject = subject_mask(rgb, cv2.Canny(rgb, 80, 125) > 0)
        if subject is not None:
            protected = subject.astype(np.uint8)
            _, y, _, height = cv2.boundingRect(protected)
            if height >= .60 * h and y <= .27 * h:
                # A broad crown can be a raised arm, trailing hair or an accessory. Include
                # more of the lower body in that case instead of framing only the accessory.
                crown = protected[y:y + round(.15 * height)]
                span = np.count_nonzero(crown.any(axis=0)) / w
                extent = .53 + .20 * np.clip((span - .3) / .45, 0, 1)
                protected[y + round(extent * height):] = 0
                pad = max(1, round(.04 * h))
                result = cv2.dilate(protected, np.ones((2 * pad + 1,) * 2, np.uint8))

    # Auto-protect upper-central head core when cached/local anime matte is available.
    if focus_core is None:
        try:
            from .anime_matting import extract_character_matte

            matte = extract_character_matte(rgb, alpha, allow_download=False)
            if matte is not None:
                fg = (matte >= 0.45).astype(np.uint8)
                ratio = float(fg.mean())
                if 0.04 <= ratio <= 0.90:
                    bx, by, bw, bh = cv2.boundingRect(fg)
                    if bw >= 8 and bh >= 16:
                        hy0 = by + int(round(0.12 * bh))
                        hy1 = by + int(round(0.38 * bh))
                        hx0 = bx + int(round(0.20 * bw))
                        hx1 = bx + int(round(0.80 * bw))
                        head = np.zeros((h, w), dtype=np.uint8)
                        head[hy0:hy1, hx0:hx1] = fg[hy0:hy1, hx0:hx1]
                        if np.any(head):
                            result = head if result is None else (result | head)
        except Exception:
            pass

    if focus_core is not None:
        result = focus_core if result is None else (result | focus_core)
    return result


def _badge_crop(board: BoardGeometry, config: ProcessConfig, rgb: np.ndarray,
                protected: np.ndarray, bottom: bool, safe: np.ndarray) -> _Placement:
    """Fit the protected region below the slot before applying the crop preference."""
    # Discard the narrow slivers of the rounded bottom corners, which
    # otherwise force a wide picture to fit a single short row of pixels.
    row_width = safe.sum(axis=1)
    first, last = np.flatnonzero(row_width >= .97 * row_width.max())[[0, -1]]
    top, base = first / len(safe), (last + 1) / len(safe)
    _, y0, _, span = cv2.boundingRect(protected)
    start, end = y0 / len(protected), (y0 + span) / len(protected)
    ratio = board.width_mm / board.height_mm * rgb.shape[0] / rgb.shape[1]
    usable = np.count_nonzero(safe[first:last + 1].all(axis=0)) / safe.shape[1]
    width = min(.94, usable, (base - top) / ((end - start) * ratio))
    height = width * ratio
    if height <= base - top:
        preferred = (top + base - height) / 2
    elif bottom and config.back_crop_position != .5:
        preferred = top + (base - top - height) * config.back_crop_position
    else:
        preferred = (top + base - (start + end) * height) / 2
    y = np.clip(preferred, top - start * height, base - end * height)
    return _Placement((1 - width) / 2, y, width, height, top)


def _place(board: BoardGeometry, config: ProcessConfig, rgb: np.ndarray,
           alpha: np.ndarray | None, bottom: bool) -> _Placement:
    if config.shape_fit == "contain":
        key = _containment_key(board, config, rgb.shape[:2], bottom)
        with _CONTAINMENT_LOCK:
            if key in _CONTAINMENT:
                _CONTAINMENT.move_to_end(key)
                return _CONTAINMENT[key]
        placement = _place_upright(board, config, rgb, alpha, bottom)
        with _CONTAINMENT_LOCK:
            _CONTAINMENT[key] = placement
            if len(_CONTAINMENT) > 32:
                _CONTAINMENT.popitem(last=False)
        return placement
    if not config.shape_auto_rotate:
        return _place_upright(board, config, rgb, alpha, bottom)
    if config.board_shape == BoardShapeMode.ROUNDED_RECT and config.shape_fit == "smart":
        # If the source already matches the card when turned, use the full
        # board as for a matching upright scan. Avoid a large artificial border
        # or a crop through the top of a portrait.
        height, width = rgb.shape[:2]
        aspect = board.width_mm / board.height_mm
        initial = width / (height * aspect)
        turned = height / (width * aspect)
        fill = min(turned, 1 / turned)
        if fill >= .8 and fill >= 1.5 * min(initial, 1 / initial):
            if _framed(config, bottom):
                rotated = _place_upright(board, config, rgb.swapaxes(0, 1), None, bottom)
                return replace(rotated, clockwise=True)
            w, h = min(1., turned), min(1., 1 / turned)
            return _Placement((1 - w) / 2, (1 - h) / 2, w, h, clockwise=True)
    upright = _place_upright(board, config, rgb, alpha, bottom)
    if config.shape_fit != "smart" or config.board_shape == BoardShapeMode.ROUNDED_RECT:
        return upright
    # Preserve the reading direction of a well-framed portrait and the space
    # reserved for the optional diagonal label on the front of a chamfer card.
    if not bottom and config.board_shape == BoardShapeMode.CHAMFER_CARD and config.template_accents:
        return upright
    height, width = rgb.shape[:2]
    if (width - height) * (board.width_mm - board.height_mm) >= 0:
        return upright
    # Compare visible on-board area rather than raw unclipped bounds so narrow
    # portrait strips below a badge slot do not block automatic 90° rotation.
    def _visible_box(p: _Placement) -> tuple[float, float, float]:
        vw = max(0.0, min(1.0, p.x + p.width) - max(0.0, p.x))
        vh = max(0.0, min(1.0, p.y + p.height) - max(p.header, p.y))
        return vw, vh, vw * vh

    up_vw, up_vh, up_vis = _visible_box(upright)
    if up_vis >= 0.55 and min(up_vw, up_vh) >= 0.72:
        return upright
    # Evaluate containment first (dimensions only), and on WORK_BADGE also
    # compare a true 90° clockwise smart fit so portraits fill below the slot.
    contain = config.model_copy(update={"shape_fit": "contain", "shape_auto_rotate": False})
    rotated = _place_upright(board, contain, rgb.swapaxes(0, 1), None, bottom)
    _, _, rot_vis = _visible_box(rotated)
    if config.board_shape == BoardShapeMode.WORK_BADGE:
        def _rot90_cw_rect(rect: tuple[float, float, float, float] | list[float]) -> tuple[float, float, float, float]:
            x0, y0, x1, y1 = (float(v) for v in rect)
            return (max(0.0, 1.0 - y1), max(0.0, x0), min(1.0, 1.0 - y0), min(1.0, x1))

        rot_rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        rot_alpha = cv2.rotate(alpha, cv2.ROTATE_90_CLOCKWISE) if alpha is not None else None
        side = "bottom" if bottom else "top"
        rot_updates: dict = {"shape_auto_rotate": False}
        orig_focus = getattr(config, f"{side}_focus_rect", None)
        if orig_focus is not None and len(orig_focus) == 4:
            rot_updates[f"{side}_focus_rect"] = _rot90_cw_rect(orig_focus)
        orig_zones = getattr(config, f"{side}_ink_zones", None) or []
        if orig_zones:
            rot_zones = []
            for z in orig_zones:
                if isinstance(z, dict) and z.get("rect") and len(z["rect"]) == 4:
                    rot_zones.append({**z, "rect": list(_rot90_cw_rect(z["rect"]))})
                elif hasattr(z, "rect") and len(z.rect) == 4:
                    rot_zones.append(z.model_copy(update={"rect": list(_rot90_cw_rect(z.rect))}))
                else:
                    rot_zones.append(z)
            rot_updates[f"{side}_ink_zones"] = rot_zones
        smart_no_rot = config.model_copy(update=rot_updates)
        rot_smart = _place_upright(board, smart_no_rot, rot_rgb, rot_alpha, bottom)
        _, _, rot_smart_vis = _visible_box(rot_smart)
        if rot_smart_vis >= 1.10 * rot_vis:
            rotated = rot_smart
            rot_vis = rot_smart_vis
    if rot_vis < 1.30 * up_vis:
        return upright
    return replace(rotated, clockwise=True)


def _place_upright(board: BoardGeometry, config: ProcessConfig, rgb: np.ndarray,
                    alpha: np.ndarray | None, bottom: bool) -> _Placement:
    framed = _framed(config, bottom)
    check_edges = not framed and config.shape_fit == "contain" and _native_copper(config, bottom)
    grid = 576 if check_edges else 432 if framed else 144
    density = grid / max(board.width_mm, board.height_mm)
    w, h = max(2, round(board.width_mm * density)), max(2, round(board.height_mm * density))
    miniature = replace(board, width_px=w, height_px=h, px_per_mm=density)
    # A pixel-centre test alone can overstate clearance at a rounded corner.
    # The geometry mask checks the outermost corner of every pixel on a
    # rounded board. For a routed profile allow for both rasterization and
    # the opposite corner of the sampled cell.
    edge_gap = 0.
    if check_edges:
        edge_gap = max(.8, config.edge_clearance_mm)
        if board.outline_mm is not None:
            edge_gap += np.hypot(board.width_mm / w, board.height_mm / h)
    interior, edge_safe, rings = _geometry_masks(miniature, edge_gap)
    material = interior & ~rings
    rounded = config.board_shape == BoardShapeMode.ROUNDED_RECT
    if rounded:
        # Keep centered portraits below a lanyard drill instead of putting
        # the whole picture to its left or right to gain a few millimeters.
        for hole in board.holes:
            radius = max(hole.diameter_mm, hole.ring_outer_diameter_mm) / 2
            if abs(hole.x_mm - board.width_mm / 2) <= radius and hole.y_mm + radius < board.height_mm / 2:
                material[:int(np.ceil((hole.y_mm + radius) * h / board.height_mm))] = 0
    if config.board_shape == BoardShapeMode.WORK_BADGE:
        # Reserve the entire top strip so a face cannot land between two holes.
        lower_edges = [hole.y_mm + hole.diameter_mm / 2 for hole in board.holes]
        lower_edges.extend(float(loop[:, 1].max()) for loop in board.cutouts_mm)
        if lower_edges:
            material[:int(np.ceil(max(lower_edges) * h / board.height_mm))] = 0
    if bottom:
        material = cv2.flip(material, 1)
        if check_edges:
            edge_safe = cv2.flip(edge_safe, 1)
    distance = cv2.distanceTransform(np.pad(material, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if distance.max() == 0:
        raise ValueError("板型没有可用面积，请加宽轮廓或缩小开孔。")
    margin = max(1, min(config.shape_margin_mm * density, distance.max() * .28))
    safe = (distance > margin).astype(np.uint8)
    if not safe.any():
        safe = (material > 0).astype(np.uint8)
    if check_edges:
        safe &= edge_safe
        if not safe.any():
            raise ValueError("板面过窄，无法同时容纳图稿和铜层边距。")
    if framed:
        # A board-edge margin is not a copper-to-copper clearance. Exclude
        # every rail, corner ornament and window collar at its actual width.
        # Work on a stable physical grid, not the current viewport raster.
        pixels = np.array([w / board.width_mm, h / board.height_mm])
        free = safe.copy()
        registration = min(.45, .004 * max(board.width_mm, board.height_mm))
        for line in artwork_frame_paths(board, config):
            points = line.points_mm * pixels - .5
            if bottom:
                points[:, 0] = w - 1 - points[:, 0]
            # The subsequent affine and local colour registration can move
            # an extremity beyond the original crop. Leave space for this
            # before the final analytic check on the transformed curves.
            radius = line.width_mm/2 + required_gap(config) + RESERVE + registration
            width = int(np.ceil(2 * radius * pixels.max())) + 1
            cv2.polylines(free, [np.rint(points).astype(np.int32)], line.closed, 0, width)
        if free.any():
            safe = free
    # Reward distance from drill edges and the router, including the back's mirrored cutouts.
    quality = np.minimum(distance / (margin + 1), 1) * (.87 + .13 * distance / distance.max())
    src_h, src_w = rgb.shape[:2]
    badge = config.board_shape == BoardShapeMode.WORK_BADGE
    header = float(np.flatnonzero(safe.any(axis=1))[0]) / h if badge else 0.
    # Both candidate rectangles use the same physical safe region, including
    # the hardware slot, corners and decorative metal. Only dimensions change.
    area = cv2.integral(safe)

    def full_frame(width: int, height: int) -> tuple[_Placement | None, float, float, float]:
        scale = min(board.width_mm / width, board.height_mm / height)
        base_w = width * scale / board.width_mm * w
        base_h = height * scale / board.height_mm * h
        low, high = 0., 1.
        best = None
        for _ in range(10):
            zoom = (low + high) / 2
            tw, th = max(1, int(np.ceil(base_w * zoom))), max(1, int(np.ceil(base_h * zoom)))
            count = area[th:, tw:] + area[:-th, :-tw] - area[:-th, tw:] - area[th:, :-tw]
            ys, xs = np.where(count == tw * th)
            if not xs.size:
                high = zoom
                continue
            low = zoom
            score = quality[ys + th // 2, xs + tw // 2]
            if rounded:
                score = -((xs + tw / 2) / w - .5)**2 - ((ys + th / 2) / h - .5)**2
            elif badge:
                score = score - .1 * np.abs((xs + tw / 2) / w - .5)
            i = int(score.argmax())
            best = _Placement((xs[i] + (tw - base_w * zoom) / 2) / w,
                              (ys[i] + (th - base_h * zoom) / 2) / h,
                              base_w * zoom / w, base_h * zoom / h, header)
        return best, base_w, base_h, low

    best, base_w, base_h, low = full_frame(src_w, src_h)
    if config.shape_fit == "contain" and config.shape_auto_rotate:
        # Avoid turning a nearly square drawing for a few pixels of gain.
        # A full-board fit bounds either orientation's area from above.
        upright_area = best.width * best.height if best is not None else 0.
        turned_ratio = src_h * board.height_mm / (src_w * board.width_mm)
        if min(turned_ratio, 1 / turned_ratio) >= 1.25 * upright_area:
            turned, _, _, _ = full_frame(src_h, src_w)
            if turned is not None and turned.width * turned.height >= 1.25 * upright_area:
                return replace(turned, clockwise=True)
    if best is None:
        raise ValueError("没有能容纳原画的连续板面，请加宽轮廓。")
    if rounded or config.shape_fit == "contain" or config.board_shape == BoardShapeMode.CHAMFER_CARD:
        return best
    full_bleed = (
        (alpha is None or (alpha < 128).mean() < 0.04)
        and flat_background_mask(rgb) is None
    )
    focus_rect = _resolve_focus_rect(config, bottom)
    if config.shape_fit == "smart" and full_bleed and not badge:
        # Full-bleed illustrations on shaped boards must ALWAYS cover 100% of the board
        # (never shrink & smear blurry `_extend_color` stripes across empty top/bottom bands).
        importance = _importance(rgb, alpha, focus_rect=focus_rect)
        cover_zoom = max(1.0, w / max(base_w, 1e-6), h / max(base_h, 1e-6))
        max_zoom = max(cover_zoom, min(cover_zoom * 1.28, 2.2))
        material_float = (material > 0).astype(np.float32)
        best_cover_score = -np.inf
        best_cover: _Placement | None = None
        for zoom in np.unique(np.linspace(cover_zoom, max_zoom, 8)):
            tw = max(w, int(np.ceil(base_w * zoom)))
            th = max(h, int(np.ceil(base_h * zoom)))
            # Compute visible crop window (x_off, y_off) in source-scaled coordinates [0..tw-w, 0..th-h].
            weights = cv2.resize(importance, (tw, th), interpolation=cv2.INTER_AREA)
            if tw == w and th == h:
                best_ox, best_oy = 0, 0
                score_val = float(np.sum(weights * quality * material_float))
            else:
                # Score every valid covering offset using matchTemplate over the full board quality map.
                board_wgt = quality * material_float
                scores = cv2.matchTemplate(weights, board_wgt, cv2.TM_CCORR)
                if bottom and config.back_crop_position != 0.5:
                    vertical = (th - h) >= (tw - w)
                    if vertical and th > h:
                        pref = (th - h) * config.back_crop_position
                        pen = 0.25 * float(scores.max() or 1.0) * np.abs(np.arange(scores.shape[0]) - pref) / max(1, th - h)
                        scores = scores - pen[:, None]
                    elif tw > w:
                        pref = (tw - w) * config.back_crop_position
                        pen = 0.25 * float(scores.max() or 1.0) * np.abs(np.arange(scores.shape[1]) - pref) / max(1, tw - w)
                        scores = scores - pen[None, :]
                _, score_val, _, (best_ox, best_oy) = cv2.minMaxLoc(scores)
            total_wgt = max(float(weights.sum()), 1e-8)
            norm_val = float(score_val) / total_wgt
            if norm_val > best_cover_score:
                best_cover_score = norm_val
                draw_w = base_w * zoom
                draw_h = base_h * zoom
                best_cover = _Placement(
                    (-best_ox - 0.5 * (draw_w - tw)) / w,
                    (-best_oy - 0.5 * (draw_h - th)) / h,
                    max(1.0, draw_w / w),
                    max(1.0, draw_h / h),
                    header,
                )
        if best_cover is not None:
            return best_cover
    protected = _protected_subject(rgb, alpha, focus_rect=focus_rect)
    if protected is None:
        return best
    if badge:
        return _badge_crop(board, config, rgb, protected, bottom, safe)

    # Search every translation at a few scales. Correlation measures retained subject
    # weight. A smaller reward for filling the board keeps busy backgrounds natural.
    importance = _importance(rgb, alpha, focus_rect=focus_rect)
    maximum = min(2.2, max(1.25, w / base_w, h / base_h))
    best_score = -np.inf
    material_float = (material > 0).astype(np.float32)
    safe_float = safe.astype(np.float32)
    protected_float = protected.astype(np.float32)
    total = float(material_float.sum())
    for zoom in np.unique(np.r_[np.linspace(low, maximum, 16), 1.0]):
        tw, th = max(1, round(base_w * zoom)), max(1, round(base_h * zoom))
        weights = cv2.resize(importance, (tw, th), interpolation=cv2.INTER_AREA)
        weights /= max(float(weights.sum()), 1e-8)
        pad = ((th - 1, th - 1), (tw - 1, tw - 1))
        # A high score for the torso must never compensate for clipping the
        # crown or placing part of the face in a slot, window or drill.
        required = cv2.resize(protected_float, (tw, th), interpolation=cv2.INTER_AREA)
        required = (required > 0).astype(np.float32)
        coverage = cv2.matchTemplate(np.pad(safe_float, pad), required, cv2.TM_CCORR)
        allowed = coverage >= required.sum() - .5
        if not allowed.any():
            continue
        score = cv2.matchTemplate(np.pad(quality, pad), weights, cv2.TM_CCORR)
        sums = cv2.integral(np.pad(material_float, pad))
        covered = sums[th:, tw:] + sums[:-th, :-tw] - sums[:-th, tw:] - sums[th:, :-tw]
        score += .255 * covered / total
        if bottom and config.back_crop_position != .5:
            # Bias the search along the excess axis, preserving a user's crop preference.
            vertical = base_h / h > base_w / w
            span, frame = (th, h) if vertical else (tw, w)
            positions = np.arange(frame + span - 1) - span + 1
            preferred = (frame - span) * config.back_crop_position
            penalty = .3 * np.abs(positions - preferred) / max(span, frame)
            score -= penalty[:, None] if vertical else penalty[None, :]
        score[~allowed] = -np.inf
        _, peak, _, (x, y) = cv2.minMaxLoc(score)
        value = peak + .09 * np.log(zoom)
        if value > best_score:
            best_score = value
            best = _Placement((x - tw + 1 + (tw - base_w * zoom) / 2) / w,
                              (y - th + 1 + (th - base_h * zoom) / 2) / h,
                              base_w * zoom / w, base_h * zoom / h)
    return best


def _extend_color(inside: np.ndarray, outside: np.ndarray) -> None:
    """Fill a margin outwards. Row zero on each side touches the artwork edge."""
    if not len(outside):
        return
    # Some scans have a one-pixel dark or light rim. Keep that pixel in the
    # artwork, but do not turn it into a wider band of the surrounding color.
    if len(inside) >= 4:
        rim = inside[0] - inside[1:4].mean(axis=0)
        if abs(np.median(rim)) > 8:
            inside = inside[1:]

    # The farther we get from the picture, the wider the patch contributing
    # to each sample. Blend successive scales so a spark fades to a small
    # glow, with no repeated pixels or abrupt switch to a blurry background.
    width = inside.shape[1]
    previous = inside[0].astype(np.float32)
    distance = 0
    while distance < len(outside):
        radius = max(1, 2 * distance)
        depth = max(1, min(radius // 2, len(inside) // 3))
        strip = cv2.reduce(inside[:depth], 0, cv2.REDUCE_AVG, dtype=cv2.CV_32F)
        # Downsample the strip first to keep the Gaussian kernel small.
        samples = max(1, min(width, round(2 * width / radius)))
        strip = cv2.resize(strip, (samples, 1), interpolation=cv2.INTER_AREA)
        if samples > 1:
            strip = cv2.GaussianBlur(strip, (0, 1), sigmaX=1.25 * radius * samples / width)
        current = cv2.resize(strip, (width, 1), interpolation=cv2.INTER_CUBIC)[0]
        for row in range(distance, min(radius, len(outside))):
            weight = (row + .5 - distance) / (radius - distance)
            outside[row] = cv2.addWeighted(previous, 1 - weight, current, weight, 0, dtype=cv2.CV_8U)
        previous = current
        distance = radius


def _transform(image: np.ndarray, board: BoardGeometry, placement: _Placement,
               background: int | None = None) -> np.ndarray:
    """Preserve mask detail at its own sampling density, using common pixel centers."""
    h, w = image.shape[:2]
    if placement.clockwise:
        h, w = w, h
    longest = max(board.width_mm, board.height_mm)
    pixels = min(6144, max(w / placement.width, h / placement.height, max(w, h)))
    width = max(1, round(pixels * board.width_mm / longest))
    height = max(1, round(pixels * board.height_mm / longest))
    sx, sy = placement.width * width / w, placement.height * height / h
    x, y = placement.x * width, placement.y * height
    if placement.clockwise:
        # Compose (u, v) -> (1-v, u) with scaling in a single resampling pass.
        matrix = np.array([[0., -sx, x + (w - .5) * sx - .5], [sy, 0., y + (sy - 1) / 2]])
    else:
        matrix = np.array([[sx, 0., x + (sx - 1) / 2], [0., sy, y + (sy - 1) / 2]])
    if background is not None:
        output = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                borderValue=(background,) * 4)
        if placement.header:
            output[:round(placement.header * height)] = background
        return output

    # Replication is only for the bicubic filter at the first/last pixel.
    # Retain every pixel center inside the picture and fill only the margins.
    result = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    left = max(0, int(np.ceil(x - .5)))
    right = min(width, int(np.floor(x + sx * w + .5)))
    top = max(0, int(np.ceil(max(y, placement.header * height) - .5)))
    bottom = min(height, int(np.floor(y + sy * h + .5)))
    if left >= right or top >= bottom:
        # An extremely thin source may miss every output pixel center.
        result[:] = np.rint(image.mean(axis=(0, 1)))
        return result
    # Fill the sides first, then include them in the top and bottom strips
    # so the corners share a continuous background. Hide any art above a slot.
    columns = result[top:bottom].swapaxes(0, 1)
    _extend_color(columns[left:right], columns[:left][::-1])
    _extend_color(columns[left:right][::-1], columns[right:])
    _extend_color(result[top:bottom], result[:top][::-1])
    _extend_color(result[top:bottom][::-1], result[bottom:])
    return result


def fit_artwork(board: BoardGeometry, config: ProcessConfig, rgb: np.ndarray,
                *masks: np.ndarray | None, bottom: bool = False,
                alpha: np.ndarray | None = None) -> tuple[np.ndarray | None, ...]:
    """Return positioned RGB, lineart, spot-gold and silk masks on a shared board."""
    if not should_fit_shape(config, bottom=bottom, board=board, rgb=rgb):
        return (rgb, *masks)
    placement = _place(board, config, rgb, alpha, bottom)
    # Identical grayscale masters must remain identical after a switch. Different
    # borders or interpolators trick external mask registration into re-aligning them.
    original_drawing = (bool(masks) and masks[0] is not None and masks[0].shape == rgb.shape[:2]
                        and np.array_equal(masks[0], cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
    result = [None if original_drawing else _transform(rgb, board, placement)]
    for index, mask in enumerate(masks):
        if mask is None:
            result.append(None)
            continue
        if index == 2:
            background = 0  # Positive white silk fill.
        else:
            side = "bottom" if bottom else "top"
            kind = "spot_gold" if index else "gold"
            polarity = getattr(config, f"{side}_{kind}_mask_polarity")
            light = polarity == "light_on_dark" or (
                polarity == "auto" and np.median(mask[::4, ::4]) < 128)
            background = 0 if light else 255
        if index == 0 and original_drawing:
            result[0] = _transform(rgb, board, placement, background)
            result.append(cv2.cvtColor(result[0], cv2.COLOR_RGB2GRAY))
        else:
            result.append(_transform(mask, board, placement, background))
    return tuple(result)
