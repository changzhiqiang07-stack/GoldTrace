"""Tests for adaptive >2 MB color silk PNG compression and caching."""
from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
import numpy as np
from PIL import Image

from pcb_art.drc import build_board_geometry
from pcb_art.models import ManufacturingLayers, ProcessConfig
from pcb_art.print_ink import color_png


def _make_layers(rgba: np.ndarray, cfg: ProcessConfig) -> ManufacturingLayers:
    h, w = rgba.shape[:2]
    board = build_board_geometry(w, h, cfg)
    empty = np.zeros((h, w), dtype=np.uint8)
    return ManufacturingLayers(
        board=board,
        top_copper=empty,
        top_mask_open=empty,
        top_silk=empty,
        bottom_copper=empty,
        bottom_mask_open=empty,
        board_mask=np.full((h, w), 255, dtype=np.uint8),
        gold_surface_mask=empty,
        gold_polylines=[],
        drc_report=SimpleNamespace(passed=True, checks=[]),
        top_color_silk_rgba=rgba,
    )


def test_color_png_over_2mb_uses_adaptive_compression_and_cache(monkeypatch) -> None:
    rng = np.random.default_rng(42)
    h, w = 960, 720
    # High-entropy color canvas guarantees lossless 400 DPI PNG exceeds 2 MB.
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    rgba[:, :, 3] = 255

    cfg = ProcessConfig(color_ink_mode="clearance")
    layers = _make_layers(rgba, cfg)

    encode_calls = 0
    real_save = Image.Image.save

    def counting_save(self, fp, format=None, **params):
        nonlocal encode_calls
        if str(format).upper() == "PNG":
            encode_calls += 1
        return real_save(self, fp, format=format, **params)

    monkeypatch.setattr(Image.Image, "save", counting_save)

    data = color_png(layers, cfg, bottom=False)
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) <= 2_000_000
    assert 2 <= encode_calls <= 8, f'Expected adaptive compression <= 8 encodes (half of naive 4/DPI), got {encode_calls}'
    first_calls = encode_calls
    with Image.open(BytesIO(data)) as im:
        assert im.mode == "RGBA"

    # Second call must hit layers.color_pngs cache with zero extra PNG encodes.
    cached = color_png(layers, cfg, bottom=False)
    assert cached is data
    assert encode_calls == first_calls


def test_color_png_small_image_encodes_once(monkeypatch) -> None:
    h, w = 300, 240
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[40:260, 40:200, :3] = (200, 120, 90)
    cfg = ProcessConfig(color_ink_mode="clearance")
    layers = _make_layers(rgba, cfg)

    encode_calls = 0
    real_save = Image.Image.save

    def counting_save(self, fp, format=None, **params):
        nonlocal encode_calls
        if str(format).upper() == "PNG":
            encode_calls += 1
        return real_save(self, fp, format=format, **params)

    monkeypatch.setattr(Image.Image, "save", counting_save)
    data = color_png(layers, cfg, bottom=False)
    assert len(data) <= 2_000_000
    assert encode_calls == 1
