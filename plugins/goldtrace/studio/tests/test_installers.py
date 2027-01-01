"""Cross-platform fresh-install, python3 MCP config, and POSIX runtime regression tests."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import pytest


def _repo_root() -> Path | None:
    root = Path(__file__).resolve().parents[4]
    if (root / "install.py").is_file() and (root / "antigravity/install_antigravity.py").is_file():
        return root
    return None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_install_py_creates_missing_local_dir_and_guards_file(tmp_path: Path, monkeypatch) -> None:
    root = _repo_root()
    if root is None:
        pytest.skip("Not running inside full repo checkout")
    inst = _load_module("gt_install_test", root / "install.py")
    fresh_local = tmp_path / "fresh_user" / "xdg_data"
    assert not fresh_local.exists()
    monkeypatch.setattr(inst, "LOCAL", fresh_local)

    inst.check_environment()
    created = inst.ensure_local_dir()
    assert created == fresh_local and fresh_local.is_dir()

    orig_cwd = os.getcwd()
    try:
        os.chdir(created)
        assert Path.cwd().resolve() == fresh_local.resolve()
    finally:
        os.chdir(orig_cwd)

    blocker = tmp_path / "blocked_local"
    blocker.write_text("not a dir", encoding="utf-8")
    monkeypatch.setattr(inst, "LOCAL", blocker)
    with pytest.raises(RuntimeError):
        inst.check_environment()
    with pytest.raises(RuntimeError):
        inst.ensure_local_dir()


def test_install_py_rewrites_mcp_configs_to_python3_on_posix(tmp_path: Path, monkeypatch) -> None:
    root = _repo_root()
    if root is None:
        pytest.skip("Not running inside full repo checkout")
    inst = _load_module("gt_install_mcp_test", root / "install.py")

    for name in (".mcp.json", "mcp.json"):
        shutil.copy2(root / "plugins/goldtrace" / name, tmp_path / name)

    monkeypatch.setattr(inst.os, "name", "posix")
    monkeypatch.setattr(inst.shutil, "which", lambda cmd: "/usr/bin/python3" if cmd == "python3" else None)
    chosen = inst._configure_mcp_python(tmp_path)
    assert chosen == "python3"
    for name in (".mcp.json", "mcp.json"):
        cfg = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        assert cfg["mcpServers"]["goldtrace"]["command"] == "python3"

    # When neither python3 nor python exists, fall back to sys.executable
    monkeypatch.setattr(inst.shutil, "which", lambda cmd: None)
    assert inst._configure_mcp_python(tmp_path) == sys.executable


def test_antigravity_installer_prefers_python3_on_posix(monkeypatch) -> None:
    root = _repo_root()
    if root is None:
        pytest.skip("Not running inside full repo checkout")
    agi = _load_module("gt_ag_install_test", root / "antigravity/install_antigravity.py")
    monkeypatch.setattr(agi.os, "name", "posix")
    # Even if a legacy `python` exists, POSIX must prefer `python3`!
    monkeypatch.setattr(agi.shutil, "which", lambda cmd: f"/usr/bin/{cmd}" if cmd in ("python", "python3") else None)
    assert agi._mcp_python_command() == "python3"
    monkeypatch.setattr(agi.shutil, "which", lambda cmd: "/usr/bin/python" if cmd == "python" else None)
    assert agi._mcp_python_command() == "python"
    monkeypatch.setattr(agi.shutil, "which", lambda cmd: None)
    assert agi._mcp_python_command() == sys.executable


def test_runtime_has_no_unguarded_reparse_point_attr() -> None:
    root = _repo_root()
    if root is None:
        pytest.skip("Not running inside full repo checkout")
    for rel in ("plugins/goldtrace/runtime.py", "antigravity/goldtrace-pcb-art/runtime.py", "install.py", "antigravity/install_antigravity.py"):
        txt = (root / rel).read_text(encoding="utf-8")
        assert "stat.FILE_ATTRIBUTE_REPARSE_POINT" not in txt, f"Unguarded Windows-only stat.FILE_ATTRIBUTE_REPARSE_POINT in {rel}"
