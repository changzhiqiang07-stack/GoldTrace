"""Regression test ensuring CLI export completes cleanly without attribute crashes."""
from __future__ import annotations

from pathlib import Path
import sys
import cv2
import numpy as np

from pcb_art import cli
from pcb_art.epro_export import validate_epro_bytes


def test_cli_color_silk_enig_export_succeeds(tmp_path: Path, monkeypatch) -> None:
    h, w = 480, 320
    rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.ellipse(rgb, (160, 140), (60, 75), 0, 0, 360, (248, 220, 200), -1)
    cv2.rectangle(rgb, (95, 220), (225, 440), (90, 70, 120), -1)
    front_png = tmp_path / "front.png"
    cv2.imwrite(str(front_png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    ink = np.full((h, w), 255, dtype=np.uint8)
    cv2.ellipse(ink, (160, 140), (60, 75), 0, 0, 360, 0, 3)
    cv2.rectangle(ink, (95, 220), (225, 440), 0, 3)
    ink_png = tmp_path / "front_ink.png"
    cv2.imwrite(str(ink_png), ink)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pcb-art",
            "--front", str(front_png),
            "--front-gold", str(ink_png),
            "--craft", "color_silk_enig",
            "--out-dir", str(out_dir),
            "--project-name", "SmokeBoard",
            "--no-studio-push",
        ],
    )
    cli.main()

    expected_files = [
        "SmokeBoard_Front_Preview.png",
        "SmokeBoard_Back_Preview.png",
        "SmokeBoard_Front_GoldLayer.png",
        "SmokeBoard_JLCPCB_Package.zip",
        "SmokeBoard_EasyEDA_Pro.epro",
        "SmokeBoard_SVG_EasyEDA_Pack.zip",
    ]
    for name in expected_files:
        fp = out_dir / name
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing or empty output: {name}"

    epro_bytes = (out_dir / "SmokeBoard_EasyEDA_Pro.epro").read_bytes()
    report = validate_epro_bytes(epro_bytes)
    assert report["valid"] is True, report["errors"]
