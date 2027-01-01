"""Install the GoldTrace Antigravity plugin cleanly without touching config.json."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC_PLUGIN = ROOT / "goldtrace-pcb-art"
DEST_ROOT = Path.home() / ".gemini/config/plugins"
DEST_PLUGIN = DEST_ROOT / "goldtrace-pcb-art"
REQUIRED = (
    "plugin.json",
    "mcp_config.json",
    "goldtrace.py",
    "runtime.py",
    "assets/logo.svg",
    "skills/pcb-art/SKILL.md",
    "studio/pyproject.toml",
    "studio/run.py",
    "studio/src/pcb_art/server.py",
    "studio/web/index.html",
)


def _mcp_python_command() -> str:
    if os.name == "nt":
        return "python" if shutil.which("python") else sys.executable
    if shutil.which("python3"):
        return "python3"
    if shutil.which("python"):
        return "python"
    return sys.executable


def _check_no_links(base: Path) -> None:
    if not base.exists():
        return
    for item in [base, *base.rglob("*")]:
        info = item.lstat()
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if stat.S_ISLNK(info.st_mode) or (reparse_flag and getattr(info, "st_file_attributes", 0) & reparse_flag):
            raise RuntimeError(f"检测到符号链接/重解析点：{item}，请使用完整解压目录。")


def verify_bundle() -> tuple[str, str]:
    if not SRC_PLUGIN.is_dir():
        raise RuntimeError("找不到 goldtrace-pcb-art 目录，请完整解压 ZIP 后再运行。")
    _check_no_links(SRC_PLUGIN)
    for rel in REQUIRED:
        if not (SRC_PLUGIN / rel).is_file():
            raise RuntimeError(f"安装包缺少必要文件：{rel}")
    manifest = json.loads((SRC_PLUGIN / "plugin.json").read_text(encoding="utf-8"))
    if manifest.get("name") != "goldtrace-pcb-art":
        raise RuntimeError("插件清单 name 不匹配。")
    rt_text = (SRC_PLUGIN / "runtime.py").read_text(encoding="utf-8")
    ver = manifest.get("version", "unknown")
    studio_ver = "unknown"
    for line in rt_text.splitlines():
        if line.startswith("STUDIO_VERSION = "):
            studio_ver = line.split("=", 1)[1].strip().strip('"')
            break
    return ver, studio_ver


def install(check_only: bool = False, skip_setup: bool = False, skip_start: bool = False) -> None:
    print("[1/4] 校验 Python 与 Antigravity 插件包", flush=True)
    if sys.version_info < (3, 10):
        raise RuntimeError("请安装 Python 3.10 或更新版本，并勾选 Add Python to PATH。")
    ver, studio_ver = verify_bundle()
    print(f"    GoldTrace 版本: v{ver}", flush=True)
    if check_only:
        print("校验通过（--check-only 未修改本机目录）。")
        return

    print(f"[2/4] 安装插件到 {DEST_PLUGIN}", flush=True)
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    staging = DEST_ROOT / ".goldtrace-pcb-art.staging"
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(
        SRC_PLUGIN,
        staging,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".cache", "*.gtpcb"),
    )
    mcp_py = _mcp_python_command()
    if mcp_py != "python":
        cfg_path = staging / "mcp_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["mcpServers"]["goldtrace_studio"]["command"] = mcp_py
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"    已将 MCP 启动命令适配为：{mcp_py}", flush=True)

    backup = DEST_ROOT / ".goldtrace-pcb-art.backup"
    if backup.exists():
        shutil.rmtree(backup)
    if DEST_PLUGIN.exists():
        DEST_PLUGIN.rename(backup)
    try:
        staging.rename(DEST_PLUGIN)
    except Exception:
        if backup.exists() and not DEST_PLUGIN.exists():
            backup.rename(DEST_PLUGIN)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

    if not skip_setup:
        print("[3/4] 准备本机 GoldTrace Python 运行环境（首次需联网下载依赖）", flush=True)
        res = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(DEST_PLUGIN / "runtime.py"), "--setup"],
            cwd=str(DEST_PLUGIN),
        )
        if res.returncode:
            raise RuntimeError("运行环境准备失败，请检查上方 pip 提示与网络连接。")
    else:
        print("[3/4] 已跳过环境安装（--skip-setup）。", flush=True)

    if not skip_start:
        print("[4/4] 启动并自检本机工作室 (http://127.0.0.1:8782/)", flush=True)
        env = os.environ.copy()
        env.update(
            PYTHONIOENCODING="utf-8",
            PYTHONUTF8="1",
            GOLDTRACE_PORT="8782",
            GOLDTRACE_PLUGIN_MODE="antigravity",
        )
        chk = subprocess.run(
            [sys.executable, "-B", str(DEST_PLUGIN / "goldtrace.py"), "call", "goldtrace_status"],
            input=b"{}",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(DEST_PLUGIN),
            env=env,
            timeout=90,
        )
        if chk.returncode:
            err = chk.stderr.decode("utf-8", "replace") or chk.stdout.decode("utf-8", "replace")
            raise RuntimeError(f"工作室自检未通过：{err[:400]}")
        print("    自检返回:", chk.stdout.decode("utf-8", "replace").strip(), flush=True)
    else:
        print("[4/4] 已跳过启动自检（--skip-start）。", flush=True)

    print(f"\nGoldTrace PCB Art Studio v{ver} 已安装到：{DEST_PLUGIN}")
    print("请在 Antigravity 中刷新或重启应用，使新插件 / MCP 工具生效。")
    print("提示：不会修改你的 ~/.gemini/config/config.json。")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="安装 GoldTrace Antigravity 插件")
    parser.add_argument("--check-only", action="store_true", help="仅校验安装包完整性，不写入系统目录")
    parser.add_argument("--skip-setup", action="store_true", help="跳过依赖环境安装")
    parser.add_argument("--skip-start", action="store_true", help="跳过端口 8782 自检启动")
    args = parser.parse_args()
    try:
        install(args.check_only, args.skip_setup, args.skip_start)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"安装未完成：{exc}\n")


if __name__ == "__main__":
    main()
