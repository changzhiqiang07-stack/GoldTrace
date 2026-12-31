"""CLI bridge for the GoldTrace Antigravity Plugin.

Builds double-sided JLCPCB Gerber + 600 DPI Color Silkscreen packs from front/back
artworks and optional AI-generated (Nano Banana) gold lineart/foil masks, and can
push the live session directly into the local 2D/3D WebGL2 Studio.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import httpx
from .vector_image import generate_local_lineart
from .standalone_lineart import ALL_LINEART_ENGINES, extract_standalone_lineart
from .outline_import import parse_outline
from .region_polish import apply_region_overrides_and_polish
from .studio_project import load_project, dump_project

from .epro_export import export_epro_bytes, validate_epro_bytes
from .gerber_export import export_gerber_zip, export_svg_and_png_zip, validate_gerber_zip
from .models import (
    BackSideMode,
    BoardShapeMode,
    CraftMode,
    FrameStyle,
    HolePreset,
    MaskColor,
    ProcessConfig,
    SilkColor,
    SurfaceFinish,
)
from .pipeline import (
    analyze_and_recommend,
    decode_image_bytes,
    decode_rgba_bytes,
    decode_shape_mask,
    encode_png_bytes,
    render_layer_view,
    run_pipeline,
)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(description="GoldTrace PCB Art CLI (Antigravity Plugin Bridge)")
    parser.add_argument("--front", default=None, help="Path to front artwork image (required unless --project is given)")
    parser.add_argument("--project", type=Path, default=None, help="Load an existing .gtpcb project file")
    parser.add_argument("--save-project", type=Path, default=None, help="Save resulting .gtpcb project file")
    parser.add_argument("--front-gold", "--top-gold-mask", help="Front relief mask (also exposed if no spot mask)")
    parser.add_argument("--top-spot-gold-mask", type=Path, help="Front selective ENIG openings, in front view")
    parser.add_argument("--back", default=None, help="Optional path to back artwork image")
    parser.add_argument("--local-lineart", action="store_true",
                        help="Run local AniLines on each supplied artwork without an explicit line mask")
    parser.add_argument("--standalone-lineart", action="store_true",
                        help="Run standalone line-art extraction without Codex")
    parser.add_argument("--engine", default="zerogpu", choices=list(ALL_LINEART_ENGINES),
                        help="Standalone line-art engine")
    parser.add_argument("--hf-token", default=None,
                        help="Hugging Face token for --standalone-lineart (optional if HF_TOKEN or hf_token.txt is set)")
    parser.add_argument("--api-key", default=None, help="API key override for cloud line-art providers")
    parser.add_argument("--model", default=None, help="Model override for cloud line-art providers")
    parser.add_argument("--base-url", default=None, help="Base URL override for cloud line-art providers")
    parser.add_argument("--no-align", action="store_true",
                        help="Skip local comb8 edge alignment when using --standalone-lineart")
    parser.add_argument("--precomputed-front-lineart", type=Path, default=None,
                        help="Optional precomputed raw front lineart PNG to run comb8 alignment offline")
    parser.add_argument("--precomputed-back-lineart", type=Path, default=None,
                        help="Optional precomputed raw back lineart PNG to run comb8 alignment offline")
    parser.add_argument("--line-density", type=float, default=0.5, help="Native line density, 0.1 to 0.9")
    parser.add_argument("--back-gold", "--bottom-gold-mask", help="Back relief mask (also exposed if no spot mask)")
    parser.add_argument("--bottom-spot-gold-mask", type=Path, help="Back selective ENIG openings, in back view")
    parser.add_argument("--craft", default="color_silk_enig", choices=[m.value for m in CraftMode])
    parser.add_argument("--back-craft", default="same", choices=["same", *[m.value for m in CraftMode]])
    parser.add_argument("--back-mode", default=None, choices=[m.value for m in BackSideMode])
    parser.add_argument("--mask-color", default="white", choices=[m.value for m in MaskColor])
    parser.add_argument("--back-mask-color", default="white", choices=[m.value for m in MaskColor])
    parser.add_argument("--silk-color", default="auto", choices=["auto", *[s.value for s in SilkColor]])
    parser.add_argument("--back-silk-color", default="auto", choices=["auto", *[s.value for s in SilkColor]])
    parser.add_argument("--front-silk-mask", type=Path, help="Optional semantic flat B&W silkscreen fill mask for Front")
    parser.add_argument("--back-silk-mask", type=Path, help="Optional semantic flat B&W silkscreen fill mask for Back")
    parser.add_argument("--mono-shading-mode", default="none", choices=["none", "four_tone", "halftone", "hatching"])
    parser.add_argument("--mono-shading-strength", type=int, default=55, help="Mono shading strength (0-100)")
    parser.add_argument("--no-mono-protect-skin", action="store_true", help="Disable skin protection during mono shading")
    parser.add_argument("--speckle-cleanup-px", type=int, default=0, help="Remove line-art speckles smaller than N pixels")
    parser.add_argument("--edge-smooth", type=int, default=0, help="Smooth jagged line-art edges (0-12)")
    parser.add_argument("--fill-level", type=float, default=0.0, help="Opt into tonal screen highlights (0=unified subject)")
    parser.add_argument("--no-copper-silhouette", action="store_true")
    parser.add_argument("--finish", default="enig", choices=[f.value for f in SurfaceFinish])
    parser.add_argument("--frame", default="none", choices=[f.value for f in FrameStyle])
    parser.add_argument("--shape", default="rounded_rect", choices=[mode.value for mode in BoardShapeMode])
    parser.add_argument("--shape-margin-mm", type=float, default=2.5)
    parser.add_argument("--no-shape-cutouts", action="store_true")
    parser.add_argument("--lanyard-ear", action="store_true")
    parser.add_argument("--shape-mask", type=Path, help="Custom B&W mask image or .gko/.zip Gerber outline")
    parser.add_argument("--width-mm", type=float, default=65.0)
    parser.add_argument("--thickness-mm", type=float, default=1.6)
    parser.add_argument("--hole", default="none", choices=[h.value for h in HolePreset])
    parser.add_argument("--thicken-mm", type=float, default=0.0, help="Thicken/thin front AI gold mask in mm")
    parser.add_argument("--back-thicken-mm", type=float, default=0.0, help="Thicken/thin back AI gold mask in mm")
    parser.add_argument("--mask-mode", default="centerline", choices=["centerline", "lineart", "region_outline"], help="Front gold mask mode: centerline (uniform smooth POLY), lineart (Bezier-flattened FILL), or region_outline")
    parser.add_argument("--back-mask-mode", default="same", choices=["same", "centerline", "lineart", "region_outline"], help="Back gold mask mode")
    parser.add_argument("--vector-engine", default="native_image", choices=["native_image", "legacy"], help="native_image (4x ESRGAN + VTracer cubic-Bezier IMAGE) or legacy")
    parser.add_argument("--stroke-width-mm", type=float, default=0.125, help="Uniform POLY stroke width (mm) for centerline/region_outline mode")
    parser.add_argument("--declutter", type=float, default=0.0, help="Front gold mask declutter strength (0–1)")
    parser.add_argument("--back-declutter", type=float, default=0.0, help="Back gold mask declutter strength (0–1)")
    parser.add_argument("--back-title", default="GOLDTRACE EDITION")
    parser.add_argument("--back-subtitle", default="COLLECTOR PCB · ENIG")
    parser.add_argument("--out-dir", required=True, help="Directory to save previews and Gerber ZIP")
    parser.add_argument("--project-name", default="GoldTrace_Art")
    parser.add_argument("--studio-url", default="http://127.0.0.1:8781", help="Push session to live local Web Studio if running")
    parser.add_argument("--no-studio-push", action="store_true")
    args = parser.parse_args()
    if not args.front and args.project is None:
        parser.error("--front is required unless --project is specified")
    if not 0.1 <= args.line_density <= 0.9:
        parser.error("--line-density must be in [0.1, 0.9]")
    if args.local_lineart and args.vector_engine != "native_image":
        parser.error("--local-lineart requires --vector-engine native_image")
    if not args.project_name or Path(args.project_name).name != args.project_name or args.project_name in (".", ".."):
        parser.error("--project-name must be a file name")
    if not 0 <= args.declutter <= 1 or not 0 <= args.back_declutter <= 1:
        parser.error("--declutter and --back-declutter must be in [0, 1]")
    if not 0 <= args.mono_shading_strength <= 100:
        parser.error("--mono-shading-strength must be in [0, 100]")
    if not 0.8 <= args.shape_margin_mm <= 8.0:
        parser.error("--shape-margin-mm must be in [0.8, 8]")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded_proj = None
    front_path: Path | None = Path(args.front).resolve() if args.front else None
    source_alpha = None
    back_rgb = None
    front_gold = None
    back_gold = None
    top_spot = None
    bottom_spot = None
    front_silk_mask = None
    back_silk_mask = None
    shape_mask = None
    top_overrides: list = []
    bottom_overrides: list = []

    if args.project is not None:
        loaded_proj = load_project(args.project.read_bytes())
        front_rgb = loaded_proj.get("rgb")
        source_alpha = loaded_proj.get("source_alpha")
        back_rgb = loaded_proj.get("back_rgb")
        front_gold = loaded_proj.get("top_gold_mask_raw")
        back_gold = loaded_proj.get("bottom_gold_mask_raw")
        shape_mask = loaded_proj.get("custom_shape_mask")
        front_silk_mask = loaded_proj.get("top_silk_fill_mask_raw")
        back_silk_mask = loaded_proj.get("bottom_silk_fill_mask_raw")
        top_overrides = list(loaded_proj.get("top_region_overrides") or ())
        bottom_overrides = list(loaded_proj.get("bottom_region_overrides") or ())

    if front_path is not None:
        front_rgb, source_alpha = decode_rgba_bytes(front_path.read_bytes())

    if args.shape_mask:
        sm_path = args.shape_mask.resolve()
        sm_bytes = sm_path.read_bytes()
        if sm_path.suffix.lower() in (".gko", ".gm1", ".zip"):
            shape_mask = parse_outline(sm_bytes)
        else:
            shape_mask = decode_shape_mask(sm_bytes)

    if args.back:
        back_rgb = decode_image_bytes(Path(args.back).resolve().read_bytes())
    if args.front_gold:
        front_gold = decode_image_bytes(Path(args.front_gold).resolve().read_bytes())
    if args.back_gold:
        back_gold = decode_image_bytes(Path(args.back_gold).resolve().read_bytes())
    if args.top_spot_gold_mask:
        top_spot = decode_image_bytes(args.top_spot_gold_mask.read_bytes())
    if args.bottom_spot_gold_mask:
        bottom_spot = decode_image_bytes(args.bottom_spot_gold_mask.read_bytes())
    if args.front_silk_mask:
        front_silk_mask = decode_image_bytes(args.front_silk_mask.read_bytes())
    if args.back_silk_mask:
        back_silk_mask = decode_image_bytes(args.back_silk_mask.read_bytes())

    top_local = args.local_lineart and front_gold is None
    bottom_local = args.local_lineart and back_rgb is not None and back_gold is None
    back_craft = args.craft if args.back_craft == "same" else args.back_craft
    supported = {"color_silk_enig", "pure_gold_lineart", "mask_silk_enig", "mask_silk_only"}
    if (top_local and args.craft not in supported) or (bottom_local and back_craft not in supported):
        parser.error("Choose a color, pure-gold or mask-silk craft for local lineart.")
    top_standalone = (args.standalone_lineart or args.precomputed_front_lineart is not None) and front_gold is None
    bottom_standalone = (args.standalone_lineart or args.precomputed_back_lineart is not None) and back_rgb is not None and back_gold is None
    if top_standalone:
        top_local = False
        pre_front = decode_image_bytes(args.precomputed_front_lineart.read_bytes()) if args.precomputed_front_lineart else None
        front_gold, front_align_info = extract_standalone_lineart(
            front_rgb, engine=args.engine, token=args.hf_token, api_key=args.api_key,
            model=args.model, base_url=args.base_url, align=not args.no_align, precomputed_lineart=pre_front,
        )
        args.front_gold = out_dir / f"{args.project_name}_Front_Standalone_Aligned.png"
        args.front_gold.write_bytes(encode_png_bytes(front_gold))
        print(f"[GoldTrace Standalone Front] {front_align_info}", file=sys.stderr)
    if bottom_standalone:
        bottom_local = False
        pre_back = decode_image_bytes(args.precomputed_back_lineart.read_bytes()) if args.precomputed_back_lineart else None
        back_gold, back_align_info = extract_standalone_lineart(
            back_rgb, engine=args.engine, token=args.hf_token, api_key=args.api_key,
            model=args.model, base_url=args.base_url, align=not args.no_align, precomputed_lineart=pre_back,
        )
        args.back_gold = out_dir / f"{args.project_name}_Back_Standalone_Aligned.png"
        args.back_gold.write_bytes(encode_png_bytes(back_gold))
        print(f"[GoldTrace Standalone Back] {back_align_info}", file=sys.stderr)
    if top_local:
        front_gold = generate_local_lineart(front_rgb)
        args.front_gold = out_dir / f"{args.project_name}_Front_AniLines.png"
        args.front_gold.write_bytes(encode_png_bytes(front_gold))
    if bottom_local:
        back_gold = generate_local_lineart(back_rgb)
        args.back_gold = out_dir / f"{args.project_name}_Back_AniLines.png"
        args.back_gold.write_bytes(encode_png_bytes(back_gold))

    if args.speckle_cleanup_px > 0 or args.edge_smooth > 0 or top_overrides:
        if front_gold is not None:
            front_gold = apply_region_overrides_and_polish(
                front_gold, front_rgb, top_overrides,
                speckle_cleanup_px=args.speckle_cleanup_px, edge_smooth=args.edge_smooth,
            )
    if args.speckle_cleanup_px > 0 or args.edge_smooth > 0 or bottom_overrides:
        if back_gold is not None:
            back_gold = apply_region_overrides_and_polish(
                back_gold, back_rgb, bottom_overrides,
                speckle_cleanup_px=args.speckle_cleanup_px, edge_smooth=args.edge_smooth,
            )

    if loaded_proj is not None and args.front is None:
        cfg = loaded_proj["config"]
        shape_overrides = {}
    else:
        cfg, _ = analyze_and_recommend(front_rgb)
        shape_overrides = {
            "board_shape": BoardShapeMode.CUSTOM_MASK if shape_mask is not None else BoardShapeMode(args.shape),
            "shape_margin_mm": args.shape_margin_mm,
            "shape_allow_cutouts": not args.no_shape_cutouts,
            "shape_lanyard_ear": args.lanyard_ear,
        }
        top_mask_enum = MaskColor.WHITE if args.craft == "color_silk_enig" else MaskColor(args.mask_color)
        bot_mask_enum = MaskColor.WHITE if back_craft == "color_silk_enig" else MaskColor(args.back_mask_color)
        top_silk_enum = (SilkColor.BLACK if top_mask_enum == MaskColor.WHITE else SilkColor.WHITE) if args.silk_color == "auto" else SilkColor(args.silk_color)
        bot_silk_enum = (SilkColor.BLACK if bot_mask_enum == MaskColor.WHITE else SilkColor.WHITE) if args.back_silk_color == "auto" else SilkColor(args.back_silk_color)
        eff_back_mode = BackSideMode(args.back_mode) if args.back_mode else (BackSideMode.CUSTOM_IMAGE if back_rgb is not None else BackSideMode.AUTO)
        cfg = cfg.model_copy(update={
            **shape_overrides,
            "craft_mode": CraftMode(args.craft),
            "back_craft_mode": args.back_craft,
            "mask_color": top_mask_enum,
            "back_mask_color": bot_mask_enum,
            "silk_color": top_silk_enum,
            "back_silk_color": bot_silk_enum,
            "mono_shading_mode": args.mono_shading_mode,
            "mono_shading_strength": args.mono_shading_strength,
            "mono_protect_skin": not args.no_mono_protect_skin,
            "speckle_cleanup_px": args.speckle_cleanup_px,
            "edge_smooth": args.edge_smooth,
            "subtractive_fill_level": max(0.0, min(1.0, args.fill_level)),
            "subtractive_style": "tone" if args.fill_level > 0 else "unified",
            "enable_copper_silhouette": not args.no_copper_silhouette,
            "surface_finish": SurfaceFinish(args.finish),
            "frame_style": FrameStyle(args.frame),
            "board_width_mm": args.width_mm,
            "board_thickness_mm": args.thickness_mm,
            "hole_preset": HolePreset(args.hole),
            "back_mode": eff_back_mode,
            "back_title": args.back_title,
            "back_subtitle": args.back_subtitle,
            "vector_engine": args.vector_engine,
            "top_gold_mask_threshold": args.line_density,
            "bottom_gold_mask_threshold": args.line_density,
            "top_gold_mask_mode": args.mask_mode,
            "bottom_gold_mask_mode": args.mask_mode if args.back_mask_mode == "same" else args.back_mask_mode,
            "gold_outline_stroke_mm": args.stroke_width_mm,
            "top_gold_mask_thicken_mm": args.thicken_mm,
            "bottom_gold_mask_thicken_mm": args.back_thicken_mm,
            "top_gold_mask_declutter": args.declutter,
            "bottom_gold_mask_declutter": args.back_declutter,
        })

    out = run_pipeline(
        front_rgb,
        cfg,
        mode="export",
        back_rgb=back_rgb,
        top_gold_mask=front_gold,
        bottom_gold_mask=back_gold,
        top_spot_gold_mask=top_spot,
        bottom_spot_gold_mask=bottom_spot,
        source_alpha=source_alpha,
        custom_shape_mask=shape_mask,
        top_silk_fill_mask=front_silk_mask,
        bottom_silk_fill_mask=back_silk_mask,
        top_local_lineart=top_local,
        bottom_local_lineart=bottom_local,
    )
    eff_cfg = out.config

    if args.save_project is not None:
        from types import SimpleNamespace
        proj_state = SimpleNamespace(
            filename=(front_path.name if front_path else (loaded_proj.get("filename") if loaded_proj else f"{args.project_name}.png")),
            back_filename=(Path(args.back).name if args.back else (loaded_proj.get("back_filename") if loaded_proj else None)),
            top_gold_mask_name=(Path(args.front_gold).name if args.front_gold else (loaded_proj.get("top_gold_mask_name") if loaded_proj else None)),
            bottom_gold_mask_name=(Path(args.back_gold).name if args.back_gold else (loaded_proj.get("bottom_gold_mask_name") if loaded_proj else None)),
            custom_shape_name=(args.shape_mask.name if args.shape_mask else (loaded_proj.get("custom_shape_name") if loaded_proj else None)),
            top_local_lineart=bool(top_local),
            bottom_local_lineart=bool(bottom_local),
            config=eff_cfg,
            rgb=front_rgb,
            back_rgb=back_rgb,
            source_alpha=source_alpha,
            top_gold_mask_raw=front_gold,
            bottom_gold_mask_raw=back_gold,
            custom_shape_mask=shape_mask,
            top_silk_fill_mask_raw=front_silk_mask,
            bottom_silk_fill_mask_raw=back_silk_mask,
            top_edits=(loaded_proj.get("top_edits") if loaded_proj else None),
            bottom_edits=(loaded_proj.get("bottom_edits") if loaded_proj else None),
            top_color_art=(loaded_proj.get("top_color_art") if loaded_proj else None),
            bottom_color_art=(loaded_proj.get("bottom_color_art") if loaded_proj else None),
            top_material_art=(loaded_proj.get("top_material_art") if loaded_proj else None),
            bottom_material_art=(loaded_proj.get("bottom_material_art") if loaded_proj else None),
            top_edit_frame=(loaded_proj.get("top_edit_frame") if loaded_proj else None),
            bottom_edit_frame=(loaded_proj.get("bottom_edit_frame") if loaded_proj else None),
            top_region_overrides=tuple(top_overrides),
            bottom_region_overrides=tuple(bottom_overrides),
        )
        proj_bytes = dump_project(proj_state)  # type: ignore[arg-type]
        args.save_project.parent.mkdir(parents=True, exist_ok=True)
        args.save_project.write_bytes(proj_bytes)

    top_png = out_dir / f"{args.project_name}_Front_Preview.png"
    bot_png = out_dir / f"{args.project_name}_Back_Preview.png"
    top_gold_png = out_dir / f"{args.project_name}_Front_GoldLayer.png"
    top_bytes = encode_png_bytes(render_layer_view(out, "composite", 35.0, side="top"))
    bot_bytes = encode_png_bytes(render_layer_view(out, "composite", 35.0, side="bottom"))
    top_png.write_bytes(top_bytes)
    bot_png.write_bytes(bot_bytes)
    top_gold_png.write_bytes(encode_png_bytes(render_layer_view(out, "gold_vectors", side="top")))

    gerber_bytes = export_gerber_zip(out.layers, eff_cfg, project_name=args.project_name)
    validation = validate_gerber_zip(gerber_bytes)
    gerber_path = out_dir / f"{args.project_name}_JLCPCB_Package.zip"
    gerber_path.write_bytes(gerber_bytes)

    epro_bytes = export_epro_bytes(out.layers, eff_cfg, args.project_name)
    epro_validation = validate_epro_bytes(
        epro_bytes,
        min_spacing_mm=eff_cfg.min_copper_spacing_mm,
        edge_clearance_mm=eff_cfg.edge_clearance_mm,
    )
    expected_slots = len(out.layers.board.cutouts_mm)
    actual_slots = epro_validation.get("stats", {}).get("slots", 0)
    if expected_slots and actual_slots != expected_slots:
        epro_validation["valid"] = False
        epro_validation.setdefault("errors", []).append(
            f"内孔数量不匹配：预期 {expected_slots}，实际 {actual_slots}。"
        )
    epro_path = out_dir / f"{args.project_name}_EasyEDA_Pro.epro"
    epro_path.write_bytes(epro_bytes)

    artpack_bytes = export_svg_and_png_zip(out.layers, eff_cfg, preview_png_bytes=top_bytes, project_name=args.project_name)
    artpack_path = out_dir / f"{args.project_name}_SVG_EasyEDA_Pack.zip"
    artpack_path.write_bytes(artpack_bytes)

    studio_session_url = None
    if not args.no_studio_push and args.studio_url and front_path is not None and top_spot is None and bottom_spot is None:
        try:
            payload = {
                "front_path": str(front_path),
                "front_gold_path": str(Path(args.front_gold).resolve()) if args.front_gold else None,
                "back_path": str(Path(args.back).resolve()) if args.back else None,
                "back_gold_path": str(Path(args.back_gold).resolve()) if args.back_gold else None,
                "top_local_lineart": top_local,
                "bottom_local_lineart": bottom_local,
                "front_silk_mask_path": str(args.front_silk_mask.resolve()) if args.front_silk_mask else None,
                "back_silk_mask_path": str(args.back_silk_mask.resolve()) if args.back_silk_mask else None,
                "config": eff_cfg.model_dump(),
                "config_overrides": shape_overrides,
                "shape_mask_path": str(args.shape_mask.resolve()) if args.shape_mask else None,
            }
            r = httpx.post(f"{args.studio_url.rstrip('/')}/api/session/load-local", json=payload, timeout=180.0, trust_env=False)
            if r.status_code == 200:
                sid = r.json().get("session_id")
                studio_session_url = f"{args.studio_url.rstrip('/')}/?session={sid}"
            else:
                print(f"[GoldTrace] 推送到工作室失败（HTTP {r.status_code}）：{r.text[:200]}", file=sys.stderr)
        except Exception as exc:
            print(f"[GoldTrace] 推送到工作室失败：{exc}", file=sys.stderr)
            studio_session_url = None

    summary = {
        "board_mm": f"{out.layers.board.width_mm:.1f} x {out.layers.board.height_mm:.1f} mm",
        "drc_passed": out.layers.drc_report.passed,
        "preflight_notes": [c.detail for c in out.layers.drc_report.checks if c.status == "warn"],
        "front_exposed_pct": round(out.layers.drc_report.top_enig_area_pct, 2),
        "back_exposed_pct": round(out.layers.drc_report.bottom_enig_area_pct, 2),
        "jlcpcb_promo_eligible": out.layers.drc_report.jlcpcb_promo_eligible,
        "gerber_valid": validation.get("valid", False),
        "epro_path": str(epro_path),
        "epro_valid": epro_validation["valid"],
        "front_preview": str(top_png),
        "back_preview": str(bot_png),
        "front_gold_layer": str(top_gold_png),
        "gerber_zip": str(gerber_path),
        "artpack_zip": str(artpack_path),
        "studio_url": studio_session_url,
        "elapsed_ms": round(out.elapsed_ms, 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not validation.get("valid", False) or not epro_validation["valid"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
