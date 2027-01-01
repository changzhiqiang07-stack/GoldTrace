"""Tests for unified version consistency and low-resolution upload warnings."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pcb_art
from pcb_art.server import app, _upload_resolution_warning


def test_unified_version_across_repo() -> None:
    ver = pcb_art.__version__
    assert ver == app.version == "4.14.1"

    # When run inside the full source repository, verify every manifest & launcher matches.
    studio_dir = Path(__file__).resolve().parents[1]
    repo_root = studio_dir.parents[2]
    if not (repo_root / "antigravity/goldtrace-pcb-art/plugin.json").is_file():
        return

    for rel in (
        "plugins/goldtrace/plugin.json",
        "plugins/goldtrace/.codex-plugin/plugin.json",
        "antigravity/goldtrace-pcb-art/plugin.json",
    ):
        data = json.loads((repo_root / rel).read_text(encoding="utf-8"))
        assert data["version"] == ver, f"{rel} has version {data['version']} != {ver}"

    for rel in (
        "plugins/goldtrace/runtime.py",
        "plugins/goldtrace/studio/run.py",
        "plugins/goldtrace/studio/launch_studio.py",
        "antigravity/goldtrace-pcb-art/runtime.py",
    ):
        txt = (repo_root / rel).read_text(encoding="utf-8")
        m = re.search(r'STUDIO_VERSION\s*=\s*"([^"]+)"', txt)
        assert m and m.group(1) == ver, f"{rel} STUDIO_VERSION mismatch"

    assert (repo_root / "LICENSE").is_file()


def test_upload_resolution_warning_flags_thumbnail_and_allows_hd() -> None:
    small = np.zeros((250, 250, 3), dtype=np.uint8)
    large = np.zeros((1600, 1200, 3), dtype=np.uint8)
    warn = _upload_resolution_warning([("正面图", small, "p12345_square1200.jpg")])
    assert warn and "250×250" in warn
    assert _upload_resolution_warning([("正面图", large, "artwork_full.png")]) == ""


def test_antigravity_legacy_8781_versions_unique_and_complete() -> None:
    import ast
    studio_dir = Path(__file__).resolve().parents[1]
    repo_root = studio_dir.parents[2]
    ag_gt = repo_root / "antigravity/goldtrace-pcb-art/goldtrace.py"
    if not ag_gt.is_file():
        return
    tree = ast.parse(ag_gt.read_text(encoding="utf-8"), filename=str(ag_gt))
    legacy = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LEGACY_STUDIOS" for t in node.targets):
            legacy = ast.literal_eval(node.value)
            break
    assert legacy is not None and 8781 in legacy
    vers = legacy[8781]
    assert len(vers) == len(set(vers)), f"Duplicate entries in LEGACY_STUDIOS[8781]: {vers}"
    for expected in ("4.12.2", "4.12.3", "4.13.0", "4.13.1", "4.14.0", pcb_art.__version__):
        assert expected in vers, f"Missing {expected} in LEGACY_STUDIOS[8781]: {vers}"
