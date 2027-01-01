"""Install the extracted local GoldTrace marketplace without administrator rights."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PLUGIN = ROOT / "plugins/goldtrace"
WORKSPACE = ROOT / "PCB-Studio"
def _local_base() -> Path:
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")


LOCAL = _local_base()
VENV_BIN_DIR = "Scripts" if os.name == "nt" else "bin"
VENV_PY_NAME = "python.exe" if os.name == "nt" else "python"
MARKET = "goldtrace-local"
PLUGIN_ID = "goldtrace@goldtrace-local"
VERSION = re.compile(r"(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){2}")


def package_version() -> str:
    required = (
        ROOT / ".agents/plugins/marketplace.json", WORKSPACE / "AGENTS.md",
        PLUGIN / "plugin.json", PLUGIN / ".codex-plugin/plugin.json",
        PLUGIN / ".mcp.json", PLUGIN / "mcp.json", PLUGIN / "goldtrace.py",
        PLUGIN / "runtime.py", PLUGIN / "studio/run.py", PLUGIN / "studio/pyproject.toml",
        PLUGIN / "studio/web/index.html", PLUGIN / "studio/src/pcb_art/registered_gold.py",
        PLUGIN / "skills/goldtrace-pcb/SKILL.md",
    )
    for path in required:
        current_path = ROOT
        for part in path.relative_to(ROOT).parts:
            current_path /= part
            try:
                info = current_path.lstat()
            except FileNotFoundError:
                break
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
            if stat.S_ISLNK(info.st_mode) or (reparse_flag and getattr(info, "st_file_attributes", 0) & reparse_flag):
                raise RuntimeError(f"安装包路径 {current_path.relative_to(ROOT)} 是链接，请使用原始解压文件。")
        if not path.is_file():
            raise RuntimeError(f"缺少 {path.relative_to(ROOT)}。请完整解压 ZIP 后再安装。")
    try:
        market = json.loads(required[0].read_text(encoding="utf-8-sig"))
        current = json.loads((PLUGIN / "plugin.json").read_text(encoding="utf-8-sig"))
        legacy = json.loads((PLUGIN / ".codex-plugin/plugin.json").read_text(encoding="utf-8-sig"))
        entry, = market["plugins"]
        if (market["name"] == MARKET and entry["name"] == "goldtrace"
                and entry["source"]["source"] == "local"
                and entry["source"]["path"] == "./plugins/goldtrace"
                and current["name"] == legacy["name"] == "goldtrace"
                and current["version"] == legacy["version"]
                and VERSION.fullmatch(current["version"])):
            return current["version"]
    except (KeyError, TypeError, ValueError):
        pass
    raise RuntimeError("市场来源、插件名称或版本不匹配。请使用完整的 GoldTrace 安装包。")


def _mcp_python_command() -> str:
    if os.name == "nt":
        return "python" if shutil.which("python") else sys.executable
    if shutil.which("python3"):
        return "python3"
    if shutil.which("python"):
        return "python"
    return sys.executable


def _configure_mcp_python(plugin_dir: Path = PLUGIN) -> str:
    """Ensure Codex MCP config uses a python command that actually exists on this OS."""
    cmd = _mcp_python_command()
    for rel in (".mcp.json", "mcp.json"):
        cfg_path = plugin_dir / rel
        if not cfg_path.is_file():
            continue
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        srv = data.get("mcpServers", {}).get("goldtrace")
        if isinstance(srv, dict) and srv.get("command") != cmd:
            srv["command"] = cmd
            cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return cmd


def ensure_local_dir() -> Path:
    try:
        info = LOCAL.lstat()
    except FileNotFoundError:
        LOCAL.mkdir(parents=True, exist_ok=True)
        return LOCAL
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if not stat.S_ISDIR(info.st_mode) or (reparse_flag and getattr(info, "st_file_attributes", 0) & reparse_flag):
        raise RuntimeError(f"{LOCAL} 已被文件或链接占用，安装程序不会覆盖它。")
    return LOCAL


def check_environment() -> None:
    data = LOCAL / "GoldTrace"
    venv = data / "venv"
    for folder in (LOCAL, data, venv, venv / VENV_BIN_DIR):
        try:
            info = folder.lstat()
        except FileNotFoundError:
            continue
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if not stat.S_ISDIR(info.st_mode) or (reparse_flag and getattr(info, "st_file_attributes", 0) & reparse_flag):
            raise RuntimeError(f"{folder} 已被文件或链接占用，安装程序不会覆盖它。")
    if venv.exists() and not ((venv / "pyvenv.cfg").is_file() and (venv / VENV_BIN_DIR / VENV_PY_NAME).is_file()):
        raise RuntimeError(f"{venv} 已存在且不是完整的 Python 运行环境。请先核对目录内容。")


def source_path(value: str) -> Path:
    if not isinstance(value, str):
        raise RuntimeError("Codex 返回的来源路径无效，已停止安装。")
    if value.upper().startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    else:
        value = value.removeprefix("\\\\?\\")
    path = Path(value)
    if not path.is_absolute():
        raise RuntimeError(f"无法核对 Codex 返回的来源路径 {value}。")
    return Path(value).resolve()


def codex_list(codex: str, key: str, *args: str) -> list[dict]:
    try:
        reply = subprocess.run(
            [codex, "plugin", *args, "--json"],
            cwd=LOCAL,
            stdout=subprocess.PIPE,
            encoding="utf-8-sig",
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("查询 Codex 插件状态超时，请稍后重试。") from exc
    if reply.returncode:
        raise RuntimeError("无法查询插件状态。请确认已安装支持 plugin marketplace 的新版 Codex CLI。")
    try:
        items = json.loads(reply.stdout)[key]
        if isinstance(items, list) and all(isinstance(row, dict) for row in items):
            return items
    except (ValueError, KeyError, TypeError):
        pass
    raise RuntimeError("无法读取 Codex 返回的插件列表。请更新 Codex CLI 后再试。")


def verify_origin(entry: dict) -> None:
    # The CLI omits this field for some local listings. Always check the
    # market root and plugin path separately, even when an origin is present.
    origin = entry.get("marketplaceSource")
    if origin is not None and (not isinstance(origin, dict) or origin.get("sourceType") != "local"
                               or source_path(origin.get("source")) != ROOT):
        raise RuntimeError(f"无法核对 {MARKET} 的本地来源，安装程序不会覆盖现有市场。")


def registered(codex: str) -> bool:
    found = False
    for market in codex_list(codex, "marketplaces", "marketplace", "list"):
        name = market.get("name")
        if name != MARKET and not market.get("root"):
            continue
        root = source_path(market.get("root"))
        if name == MARKET:
            verify_origin(market)
            if found or root != ROOT:
                raise RuntimeError(f"已有其他来源的 {MARKET} 市场，位置为 {root}。请使用原目录，不会覆盖现有市场。")
            found = True
        elif root == ROOT:
            raise RuntimeError(f"解压目录已注册为市场 {name}。请使用独立目录。")
    return found


def installed(codex: str, version: str) -> bool:
    items = codex_list(codex, "installed", "list", "--marketplace", MARKET)
    entries = [item for item in items if item.get("pluginId") == PLUGIN_ID]
    if not entries:
        return False
    item = entries[0]
    verify_origin(item)
    source = item.get("source")
    if (len(entries) != 1 or not isinstance(source, dict) or source.get("source") != "local"
            or source_path(source.get("path")) != PLUGIN or item.get("installed") is not True):
        raise RuntimeError(f"无法确认现有 {PLUGIN_ID} 的安装状态和来源，安装程序不会覆盖它。")
    if item.get("enabled") is not True:
        raise RuntimeError(f"请在 Codex 插件管理中启用已安装的 {PLUGIN_ID} 后重试。")
    previous = item.get("version")
    if not isinstance(previous, str) or not VERSION.fullmatch(previous):
        raise RuntimeError(f"无法确认已有 {PLUGIN_ID} 的版本，已停止升级。")
    if tuple(map(int, previous.split("."))) > tuple(map(int, version.split("."))):
        raise RuntimeError(f"已安装 GoldTrace {previous}，不会降级到 {version}。请使用新版安装包。")
    # Re-adding an older version from this same local marketplace upgrades
    # the plugin. Never uninstall it or edit the user's Codex configuration.
    return previous == version


def install(no_open: bool) -> None:
    print("[1/4] 检查安装包、Python 和 Codex CLI", flush=True)
    if sys.version_info < (3, 10):
        raise RuntimeError("请安装 Python 3.10 或更新版本（Windows 安装时请勾选 Add Python to PATH）。")
    version = package_version()
    check_environment()
    ensure_local_dir()
    # Stay outside the package so local discovery cannot mask a registered market.
    os.chdir(LOCAL)
    codex = shutil.which("codex.exe") or shutil.which("codex.cmd") or shutil.which("codex")
    if not codex:
        fallbacks = [LOCAL / "Programs/OpenAI/Codex/bin/codex.exe"]
        if sys.platform == "darwin":
            fallbacks.extend([
                Path("/Applications/Codex.app/Contents/Resources/codex"),
                Path("/opt/homebrew/bin/codex"),
                Path("/usr/local/bin/codex"),
            ])
        found = next((str(p) for p in fallbacks if p.is_file()), None)
        if not found:
            raise RuntimeError("未找到 Codex CLI。请先安装或更新 Codex，并确认 codex plugin --help 可用。")
        codex = found
    if registered(codex):
        installed(codex, version)

    print("[2/4] 准备当前用户的 GoldTrace 运行环境，首次需要联网下载依赖", flush=True)
    if subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(PLUGIN / "runtime.py"), "--setup"], cwd=LOCAL).returncode:
        raise RuntimeError("运行环境安装失败。请检查上方 Python 或 pip 提示、网络和磁盘空间后重试。")

    mcp_cmd = _configure_mcp_python(PLUGIN)
    print(f"[3/4] 注册并核对本地插件市场（MCP 启动命令：{mcp_cmd}）", flush=True)
    if not registered(codex):
        added = subprocess.run([codex, "plugin", "marketplace", "add", str(ROOT)], cwd=LOCAL)
        if added.returncode or not registered(codex):
            raise RuntimeError("市场注册失败。请检查上方 Codex 提示和解压位置。")
    print("[4/4] 安装或升级并核对 GoldTrace 插件", flush=True)
    if not installed(codex, version):
        added = subprocess.run([codex, "plugin", "add", PLUGIN_ID], cwd=LOCAL)
        if added.returncode or not installed(codex, version):
            raise RuntimeError(f"未能确认安装 {PLUGIN_ID}。请检查上方 Codex 提示并从同一目录重试。")

    print(f"GoldTrace {version} 已安装并启用。请保留解压目录。")
    print("在 Codex 普通对话点「添加」，选择「GoldTrace PCB 制板」，直接发送画稿。")
    print("一张图正背同稿，两张图依次为正面和背面。如果发送按钮要求文字，输入「生成」。")
    print("也可打开以下专用项目，新对话中无需重复选择插件。", flush=True)
    print(WORKSPACE)
    if not no_open:
        try:
            subprocess.run([codex, "app", str(WORKSPACE)], cwd=LOCAL, check=True)
        except (OSError, subprocess.CalledProcessError):
            print("插件已安装。未能自动打开项目，请手动打开上面的 PCB-Studio 文件夹。")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="安装 GoldTrace 本地制板插件")
    parser.add_argument("--no-open", action="store_true", help="安装完成后不打开 Codex 桌面端")
    args = parser.parse_args()
    try:
        install(args.no_open)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"安装未完成。{error}\n")
    except KeyboardInterrupt:
        parser.exit(1, "已取消安装，可以从原目录重试。\n")


if __name__ == "__main__":
    main()
