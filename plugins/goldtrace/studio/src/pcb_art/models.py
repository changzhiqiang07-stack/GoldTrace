from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MaskColor(str, Enum):
    BLACK = "black"
    BLUE = "blue"
    GREEN = "green"
    RED = "red"
    WHITE = "white"
    PURPLE = "purple"
    YELLOW = "yellow"


class SilkColor(str, Enum):
    WHITE = "white"
    BLACK = "black"
    RED = "red"
    BLUE = "blue"
    YELLOW = "yellow"


class SurfaceFinish(str, Enum):
    ENIG = "enig"       # 沉金 (Gold)
    HASL = "hasl"       # 喷锡 (Silver)
    OSP = "osp"         # 有机保焊膜，彩印模式下不制作装饰金属


class StylePreset(str, Enum):
    ANIME_FINE = "anime_fine"       # 二次元精绘
    INK_GOLD = "ink_gold"           # 国风/插画金线
    BADGE_CLEAN = "badge_clean"     # 极简徽章/Logo
    PORTRAIT_TONE = "portrait_tone" # 人像细腻网点


class HalftoneMode(str, Enum):
    NONE = "none"
    BAYER = "bayer"
    FLOYD = "floyd"


class BoardShapeMode(str, Enum):
    ROUNDED_RECT = "rounded_rect"
    AUTO_SILHOUETTE = "auto_silhouette"
    POPOUT_FRAME = "popout_frame"
    TORII_GATE = "torii_gate"
    WORK_BADGE = "work_badge"
    PORTRAIT_FRAME = "portrait_frame"
    CHAMFER_CARD = "chamfer_card"
    OPEN_FRAME = "open_frame"
    GOTHIC_ARCH = "gothic_arch"
    CIRCLE_BADGE = "circle_badge"
    STANDEE = "standee"
    ARKNIGHTS_PASS = "arknights_pass"
    CUSTOM_MASK = "custom_mask"


class HolePreset(str, Enum):
    NONE = "none"
    TOP_CENTER = "top_center"
    TOP_CORNERS = "top_corners"
    FOUR_CORNERS = "four_corners"


class CraftMode(str, Enum):
    COLOR_SILK_ENIG = "color_silk_enig"     # 彩印，OSP 时仅保留彩印
    MASK_SILK_ENIG = "mask_silk_enig"       # 7色阻焊 + 5色字符 + 沉金（减法留白）
    MASK_SILK_ONLY = "mask_silk_only"       # 7色阻焊 + 5色字符（无沉金 0元券）
    PURE_GOLD_LINEART = "pure_gold_lineart" # 御坂风纯色阻焊 + 纯镜面沉金线稿
    ZERO_SILK_4TONE = "zero_silk_4tone"     # 零彩印四色分层直出（深底+浅铜+金属+白丝印）
    CLASSIC_5COLOR = "classic_5color"       # 经典单色 5 色工艺板


class FrameStyle(str, Enum):
    NONE = "none"                         # 无卡框
    MINIMAL_GOLD = "minimal_gold"         # 极简细金线框
    SSR_ORNATE = "ssr_ornate"             # SSR 典藏双线切角金框


class BackSideMode(str, Enum):
    AUTO = "auto"                                  # 单图异形板随正面镜像，普通矩形板配套卡背
    SINGLE_IMAGE = "single_image"                  # 任意板型背面均镜像正面，暂存原有背图
    AUTO_CARD_BACK = "auto_card_back"               # 自动配套典藏烫金卡背
    CUSTOM_IMAGE = "custom_image"                   # 独立上传背面图
    SOLID_COPPER_GOLD_FRAME = "solid_copper_gold_frame"  # 纯色防翘曲铺铜 + 金框
    BACKLIT_WINDOW = "backlit_window"               # 背面透光窗


# Drag start and target, each measured in fractions of the unrotated source.
_Coordinate = Annotated[float, Field(strict=True, ge=0., le=1., allow_inf_nan=False)]
ColorLinePin = tuple[_Coordinate, _Coordinate, _Coordinate, _Coordinate]
InkGuardMode = Literal["off", "contour", "balanced"]


class InkZone(BaseModel):
    """A protected or corrected region of the unrotated source image."""
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["contour", "keep", "simplify"]
    rect: list[_Coordinate] = Field(min_length=4, max_length=4)

    @field_validator("rect")
    @classmethod
    def _positive_area(cls, rect: list[float]) -> list[float]:
        left, top, right, bottom = rect
        if right <= left or bottom <= top:
            raise ValueError("校正区域必须从左上到右下，宽高均大于零。")
        return rect


InkZones = Annotated[list[InkZone], Field(strict=True, max_length=12)]


class ProcessConfig(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_shading(cls, data):
        """Keep old white-board projects editable without regenerating copper shadows."""
        if not isinstance(data, dict):
            return data
        if data.get("subtractive_style") != "relief" and "shadow_strength" not in data:
            return data
        config = data.copy()
        config.pop("shadow_strength", None)
        if config.get("subtractive_style") == "relief":
            config.update(subtractive_style="unified", enable_copper_silhouette=False)
        return config

    @field_validator("top_color_line_pins", "bottom_color_line_pins", mode="before")
    @classmethod
    def _pin_arrays(cls, value: object) -> object:
        # During strict .gtpcb loading, the legacy migration above has already
        # decoded JSON arrays to lists. Convert containers only, never coordinates.
        if isinstance(value, list):
            return tuple(tuple(pin) if isinstance(pin, list) else pin for pin in value)
        return value

    # Craft mode & style
    craft_mode: CraftMode = CraftMode.COLOR_SILK_ENIG
    preset: StylePreset = StylePreset.ANIME_FINE
    auto_optimize: bool = True

    # Board appearance
    mask_color: MaskColor = MaskColor.WHITE
    silk_color: SilkColor = SilkColor.WHITE
    surface_finish: SurfaceFinish = SurfaceFinish.ENIG
    frame_style: FrameStyle = FrameStyle.NONE

    # Color Silkscreen + ENIG SSR controls
    color_ink_mode: Literal["fitted", "clearance"] = "fitted"
    # Old projects only opt in when explicitly requested. These corrections
    # apply to the drawing itself and are shared by all surface finishes.
    top_ink_guard: InkGuardMode = "off"
    bottom_ink_guard: InkGuardMode = "off"
    top_ink_zones: InkZones = Field(default_factory=list)
    bottom_ink_zones: InkZones = Field(default_factory=list)
    top_focus_rect: Optional[Tuple[float, float, float, float]] = None
    bottom_focus_rect: Optional[Tuple[float, float, float, float]] = None
    # Keep legacy projects and ready-to-print masks exact. When a new Codex
    # illustration is imported over color art it opts that face into registration.
    top_color_line_mode: Literal["master", "registered"] = "master"
    bottom_color_line_mode: Literal["master", "registered"] = "master"
    top_color_line_pins: tuple[ColorLinePin, ...] = Field(default=(), max_length=24)
    bottom_color_line_pins: tuple[ColorLinePin, ...] = Field(default=(), max_length=24)
    top_color_line_width_mm: float = Field(default=0.14, ge=0.13, le=0.30)
    bottom_color_line_width_mm: float = Field(default=0.14, ge=0.13, le=0.30)
    top_color_line_density: float = Field(default=0.50, ge=0.10, le=0.90)
    bottom_color_line_density: float = Field(default=0.50, ge=0.10, le=0.90)
    color_gold_coverage: float = Field(default=0.42, ge=0.0, le=1.0)
    color_gold_lines_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    color_copper_emboss: bool = True

    # Subtractive non-color-silkscreen (7-color mask + 5-color silk +/- ENIG)
    subtractive_style: Literal["unified", "tone", "regions"] = "unified"
    subtractive_fill_level: float = Field(default=0.34, ge=0.0, le=1.0)
    template_accents: bool = False
    front_label: str = Field(default="ARC", max_length=10)
    shape_fit: Literal["smart", "cover", "contain"] = "smart"
    # Containment controls cropping. Rotation is an independent choice.
    shape_auto_rotate: bool = True
    enable_copper_silhouette: bool = True

    # Double-sided back design & 3D thickness
    back_mode: BackSideMode = BackSideMode.AUTO
    back_crop_position: float = Field(default=0.5, ge=0.0, le=1.0)
    back_craft_mode: Literal[
        "same", "color_silk_enig", "mask_silk_enig", "mask_silk_only",
        "pure_gold_lineart", "zero_silk_4tone", "classic_5color",
    ] = "same"
    back_mask_color: MaskColor = MaskColor.WHITE
    back_silk_color: SilkColor = SilkColor.WHITE
    back_title: str = Field(default="GOLDTRACE EDITION", max_length=48)
    back_subtitle: str = Field(default="COLLECTOR PCB · ENIG", max_length=64)
    board_thickness_mm: float = Field(default=1.6, ge=0.6, le=2.4)

    # AI / Custom Gold-Mask refinement per side
    vector_engine: Literal["native_image", "legacy"] = "legacy"
    top_gold_mask_mode: Literal["lineart", "centerline", "region_outline"] = "lineart"
    bottom_gold_mask_mode: Literal["lineart", "centerline", "region_outline"] = "lineart"
    gold_outline_stroke_mm: float = Field(default=0.13, ge=0.10, le=0.40)
    top_gold_mask_polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto"
    top_gold_mask_threshold: float = Field(default=0.50, ge=0.10, le=0.90)
    top_gold_mask_declutter: float = Field(default=0.0, ge=0.0, le=1.0)
    top_gold_mask_thicken_mm: float = Field(default=0.0, ge=-0.10, le=0.35)
    bottom_gold_mask_polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto"
    bottom_gold_mask_threshold: float = Field(default=0.50, ge=0.10, le=0.90)
    bottom_gold_mask_declutter: float = Field(default=0.0, ge=0.0, le=1.0)
    bottom_gold_mask_thicken_mm: float = Field(default=0.0, ge=-0.10, le=0.35)
    top_spot_gold_mask_polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto"
    bottom_spot_gold_mask_polarity: Literal["auto", "dark_on_light", "light_on_dark"] = "auto"
    ai_mask_bridge_gaps: bool = True
    ai_mask_fine_slim: bool = True
    ai_mask_hollow_fills: bool = True
    ai_mask_max_solid_mm: float = Field(default=0.85, ge=0.35, le=5.0)
    ai_mask_rim_width_mm: float = Field(default=0.18, ge=0.12, le=0.60)

    # Physical dimensions & JLCPCB board geometry (mm)
    board_width_mm: float = Field(default=80.0, ge=20.0, le=300.0)
    board_shape: BoardShapeMode = BoardShapeMode.ROUNDED_RECT
    shape_margin_mm: float = Field(default=2.5, ge=0.8, le=8.0)
    shape_allow_cutouts: bool = True
    shape_lanyard_ear: bool = False
    shape_smoothness_mm: float = Field(default=1.2, ge=0.8, le=3.0)
    board_height_mm: float = Field(default=0.0, ge=0.0, le=300.0)  # 0 => auto from aspect ratio
    corner_radius_mm: float = Field(default=3.0, ge=0.0, le=20.0)
    hole_preset: HolePreset = HolePreset.NONE
    hole_diameter_mm: float = Field(default=3.2, ge=1.0, le=10.0)
    hole_margin_mm: float = Field(default=5.0, ge=2.5, le=20.0)
    hole_gold_ring: bool = True

    # Layer decomposition controls (normalized 0.0-1.0 offsets / controls)
    subject_focus: float = Field(default=0.7, ge=0.0, le=1.0)
    silk_balance: float = Field(default=0.5, ge=0.0, le=1.0)
    copper_balance: float = Field(default=0.5, ge=0.0, le=1.0)
    gold_fill_sensitivity: float = Field(default=0.45, ge=0.0, le=1.0)
    enable_bare_fr4: bool = False
    halftone_mode: HalftoneMode = HalftoneMode.NONE
    denoise_strength: float = Field(default=0.45, ge=0.0, le=1.0)

    # Pure artistic ENIG gold-line controls
    enable_gold_lines: bool = True
    gold_line_sensitivity: float = Field(default=0.52, ge=0.0, le=1.0)
    gold_detail_level: float = Field(default=0.45, ge=0.0, le=1.0)
    primary_line_width_mm: float = Field(default=0.20, ge=0.10, le=0.80)
    secondary_line_width_mm: float = Field(default=0.14, ge=0.10, le=0.60)
    line_smoothness: float = Field(default=0.65, ge=0.0, le=1.0)
    min_line_length_mm: float = Field(default=1.0, ge=0.25, le=10.0)
    protect_smooth_skin: bool = True

    # JLCPCB DRC rules (mm)
    min_copper_width_mm: float = Field(default=0.127, ge=0.10, le=0.50)
    min_copper_spacing_mm: float = Field(default=0.127, ge=0.10, le=0.50)
    solder_mask_expansion_mm: float = Field(default=0.03, ge=0.0, le=0.20)
    silk_clearance_mm: float = Field(default=0.05, ge=0.0, le=0.50)
    edge_clearance_mm: float = Field(default=0.35, ge=0.20, le=2.0)
    min_island_mm: float = Field(default=0.16, ge=0.08, le=1.0)

    # Back side
    back_copper_solid: bool = True
    back_mask_window: bool = False

    # Global line-art polish controls (applied before vectorization & export)
    speckle_cleanup_px: int = Field(default=0, ge=0, le=200)
    edge_smooth: int = Field(default=0, ge=0, le=12)

    # Non-UV pure solder-mask shading controls
    mono_shading_mode: Literal["none", "cel_duo", "four_tone", "halftone", "hatching"] = "none"
    mono_shading_strength: int = Field(default=55, ge=0, le=100)
    mono_protect_skin: bool = True

    def color_print_only(self, bottom: bool = False) -> bool:
        """Keep the existing color craft ID and allow explicit HASL artwork."""
        craft = self.craft_mode
        if bottom and self.back_mode != BackSideMode.SINGLE_IMAGE and self.back_craft_mode != "same":
            craft = CraftMode(self.back_craft_mode)
        return craft == CraftMode.COLOR_SILK_ENIG and self.surface_finish == SurfaceFinish.OSP


PRESET_OVERRIDES: Dict[StylePreset, Dict[str, object]] = {
    StylePreset.ANIME_FINE: {
        "denoise_strength": 0.35,
        "subject_focus": 0.78,
        "silk_balance": 0.50,
        "copper_balance": 0.52,
        "gold_fill_sensitivity": 0.38,
        "halftone_mode": HalftoneMode.NONE,
        "gold_line_sensitivity": 0.52,
        "gold_detail_level": 0.45,
        "primary_line_width_mm": 0.19,
        "secondary_line_width_mm": 0.13,
        "line_smoothness": 0.65,
        "min_line_length_mm": 0.9,
        "protect_smooth_skin": True,
    },
    StylePreset.INK_GOLD: {
        "denoise_strength": 0.30,
        "subject_focus": 0.70,
        "silk_balance": 0.46,
        "copper_balance": 0.55,
        "gold_fill_sensitivity": 0.52,
        "halftone_mode": HalftoneMode.NONE,
        "gold_line_sensitivity": 0.62,
        "gold_detail_level": 0.60,
        "primary_line_width_mm": 0.21,
        "secondary_line_width_mm": 0.14,
        "line_smoothness": 0.70,
        "min_line_length_mm": 0.8,
        "protect_smooth_skin": True,
    },
    StylePreset.BADGE_CLEAN: {
        "denoise_strength": 0.60,
        "subject_focus": 0.85,
        "silk_balance": 0.50,
        "copper_balance": 0.46,
        "gold_fill_sensitivity": 0.48,
        "halftone_mode": HalftoneMode.NONE,
        "gold_line_sensitivity": 0.44,
        "gold_detail_level": 0.25,
        "primary_line_width_mm": 0.26,
        "secondary_line_width_mm": 0.17,
        "line_smoothness": 0.78,
        "min_line_length_mm": 1.5,
        "protect_smooth_skin": True,
    },
    StylePreset.PORTRAIT_TONE: {
        "denoise_strength": 0.50,
        "subject_focus": 0.82,
        "silk_balance": 0.50,
        "copper_balance": 0.52,
        "gold_fill_sensitivity": 0.25,
        "halftone_mode": HalftoneMode.BAYER,
        "gold_line_sensitivity": 0.45,
        "gold_detail_level": 0.35,
        "primary_line_width_mm": 0.18,
        "secondary_line_width_mm": 0.13,
        "line_smoothness": 0.70,
        "min_line_length_mm": 1.2,
        "protect_smooth_skin": True,
    },
}


@dataclass
class GoldPolyline:
    """A single continuous artistic ENIG gold vector stroke in physical mm coordinates.

    Coordinates use top-left origin (x right, y down) matching raster space;
    Gerber export flips Y cleanly to bottom-left CNC/Gerber convention.
    """
    points_mm: np.ndarray          # shape (N, 2), float64, in mm
    width_mm: float                # physical trace width in mm
    tier: Literal["primary", "secondary"] = "primary"
    closed: bool = False
    salience: float = 1.0


@dataclass
class DrillHole:
    x_mm: float                    # top-left origin X in mm
    y_mm: float                    # top-left origin Y in mm
    diameter_mm: float
    plated_gold_ring: bool = True
    ring_outer_diameter_mm: float = 0.0


@dataclass
class BoardGeometry:
    width_mm: float
    height_mm: float
    corner_radius_mm: float
    px_per_mm: float
    width_px: int
    height_px: int
    holes: List[DrillHole] = field(default_factory=list)
    outline_mm: Optional[np.ndarray] = None
    cutouts_mm: List[np.ndarray] = field(default_factory=list)
    shape_mode: str = "rounded_rect"


@dataclass
class SegmentationResult:
    """Output of Stage 1: Automatic image analysis & 5-class PCB decomposition."""
    # uint8 masks (0 or 255), shape (H, W)
    gold_fill_mask: np.ndarray
    silk_mask: np.ndarray
    copper_under_mask: np.ndarray
    bare_fr4_mask: np.ndarray
    # float32 auxiliary maps in [0, 1], shape (H, W)
    saliency_map: np.ndarray
    skin_guard_map: np.ndarray
    smoothed_rgb: np.ndarray       # uint8 (H, W, 3)
    detected_style: str
    auto_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class GoldLineResult:
    """Output of Stage 2: Pure artistic ENIG vector gold-line extraction."""
    polylines: List[GoldPolyline]
    gold_line_mask: np.ndarray     # uint8 (H, W) rasterized from vectors at physical width
    primary_count: int
    secondary_count: int
    total_length_mm: float
    pruned_spurs: int
    suppressed_crowded: int


class DRCCheckItem(BaseModel):
    name: str
    status: Literal["pass", "warn", "fixed"]
    detail: str


class DRCReport(BaseModel):
    passed: bool
    jlcpcb_promo_eligible: bool    # <= 100mm x 100mm
    board_width_mm: float
    board_height_mm: float
    min_trace_width_mm: float
    min_spacing_mm: float
    silk_clearance_mm: float
    gold_stroke_count: int
    gold_total_length_mm: float
    removed_islands_count: int
    silk_knockout_pixels: int
    top_enig_area_pct: float = 0.0
    bottom_enig_area_pct: float = 0.0
    total_enig_area_pct: float = 0.0
    checks: List[DRCCheckItem] = Field(default_factory=list)


@dataclass
class ManufacturingLayers:
    """Output of Stage 3: DRC-clean final PCB layers ready for 2D/3D preview & Gerber export."""
    board: BoardGeometry
    # All uint8 (0 or 255), shape (H, W), positive polarity (255 = feature present)
    top_copper: np.ndarray         # GTL: gold fills + gold lines + copper-under-mask + gold rings
    top_mask_open: np.ndarray      # GTS: exposed gold (expanded) + bare FR4 + gold rings
    top_silk: np.ndarray           # GTO: crisp silkscreen knocked out around mask openings & edges
    bottom_copper: np.ndarray      # GBL
    bottom_mask_open: np.ndarray   # GBS
    board_mask: np.ndarray         # GKO interior mask (rounded rect minus holes)
    gold_surface_mask: np.ndarray  # exact exposed ENIG gold regions (for PBR preview)
    gold_polylines: List[GoldPolyline]
    drc_report: DRCReport
    # Double-sided & JLCPCB Color Silkscreen extensions (optional, backwards-compatible)
    bottom_silk: Optional[np.ndarray] = None            # GBO (viewed from back, flipped on Gerber export)
    bottom_gold_surface_mask: Optional[np.ndarray] = None
    bottom_gold_polylines: List[GoldPolyline] = field(default_factory=list)
    top_color_silk_rgba: Optional[np.ndarray] = None    # uint8 RGBA (H, W, 4) full-color UV print (knocked out over gold)
    bottom_color_silk_rgba: Optional[np.ndarray] = None # uint8 RGBA (H, W, 4) back-side full-color UV print
    top_emboss_mask: Optional[np.ndarray] = None        # uint8 (H, W) 35um copper emboss under color silk
    bottom_emboss_mask: Optional[np.ndarray] = None     # uint8 (H, W) back 35um copper emboss
    native_images: Dict[int, Any] = field(default_factory=dict)  # EasyEDA Pro V2.2 native cubic-Bezier IMAGE specs per layerId
    # Each pipeline result owns its own lazily encoded OBJ textures.
    color_pngs: Dict[int, bytes] = field(default_factory=dict)
    top_gold_aa_alpha: Optional[np.ndarray] = None      # float32 [0..1] 3x SSAA gold coverage for silky 2D/3D preview
    bottom_gold_aa_alpha: Optional[np.ndarray] = None   # float32 [0..1] 3x SSAA back gold coverage for silky 2D/3D preview
    top_silk_aa_alpha: Optional[np.ndarray] = None      # float32 [0..1] 3x SSAA silk coverage for silky 2D/3D preview
    bottom_silk_aa_alpha: Optional[np.ndarray] = None   # float32 [0..1] 3x SSAA back silk coverage for silky 2D/3D preview
    # Discard computed display data when replacing a layer set or switching processes.
    preview_coverage: Dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    # Preview-only mono shading overlays (top_copper/top_silk/top_gold/bottom_*) for zoomed proof.
    shading_overlays: Dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    # Outside-view line proof must never include decorative fills or printed shadow objects.
    lineart_specs: Dict[str, Any] = field(default_factory=dict, repr=False)
