"""Single-launcher helper for GoldTrace Studio."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
import webbrowser

STUDIO = Path(__file__).resolve().parent
PLUGIN_ROOT = STUDIO.parent
SRC = STUDIO / "src"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _load_runtime():
    if str(PLUGIN_ROOT) not in sys.path:
        sys.path.insert(0, str(PLUGIN_ROOT))
    import runtime as gt_runtime
    return gt_runtime


def _studio_port() -> int:
    raw = os.environ.get("GOLDTRACE_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1024 <= port <= 65535:
                return port
        except ValueError:
            pass
    return 8781


PORT = _studio_port()
URL = f"http://127.0.0.1:{PORT}"
STUDIO_VERSION = "4.14.0"


def _health(url: str = URL, timeout: float | None = None) -> tuple[bool, bool, dict | None]:
    """Check local Studio health bypassing any system HTTP proxy."""
    if timeout is None:
        timeout = 3.5 if os.name == "nt" else 1.5
    try:
        with _NO_PROXY_OPENER.open(url.rstrip("/") + "/api/health", timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return False, False, None
            data = json.load(resp)
        if not isinstance(data, dict) or data.get("service") != "goldtrace-local":
            return False, False, data if isinstance(data, dict) else None
        return True, data.get("version") == STUDIO_VERSION, data
    except (OSError, ValueError, urllib.error.URLError):
        return False, False, None


def _ensure_server(no_browser: bool) -> str:
    ok, version_match, payload = _health(URL)
    if ok:
        if not version_match:
            other = (payload or {}).get("version") or "unknown"
            print(
                f"[GoldTrace] 警告：端口 {PORT} 正在运行旧版工作室（v{other}），当前代码为 v{STUDIO_VERSION}。"
                "请先保存工程并关闭旧进程后再重启，以启用最新优化。",
                file=sys.stderr,
            )
            raise SystemExit(f"端口 {PORT} 已被版本 v{other} 的 GoldTrace 占用，请关闭旧版后重试。")
        return URL
    os.environ.setdefault("GOLDTRACE_PLUGIN_MODE", "standalone")
    gt_runtime = _load_runtime()
    return gt_runtime.start_studio()


def _post_file(endpoint: str, path: Path, base_url: str = URL) -> dict:
    import httpx

    with path.open("rb") as fh:
        resp = httpx.post(
            base_url.rstrip("/") + endpoint,
            files={"file": (path.name, fh, "application/octet-stream")},
            timeout=180.0,
            trust_env=False,
        )
    if resp.status_code != 200:
        detail = resp.text[:400]
        raise SystemExit(f"打开文件失败（{resp.status_code}）：{detail}")
    return resp.json()


def _run_cli(image: Path) -> int:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    engine = "local"
    try:
        from pcb_art.standalone_lineart import load_selected_provider
        engine = load_selected_provider() or "local"
    except Exception:
        pass
    out_dir = image.parent / f"GoldTrace_{image.stem}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env["GOLDTRACE_PORT"] = str(PORT)
    cmd = [
        sys.executable, "-B", "-X", "utf8", "-m", "pcb_art.cli",
        "--front", str(image),
        "--standalone-lineart", "--engine", engine,
        "--craft", "color_silk_enig",
        "--out-dir", str(out_dir),
        "--project-name", image.stem,
        "--no-studio-push",
    ]
    print(f"[GoldTrace] 命令行制板：{image}（提线引擎：{engine}）")
    print(f"[GoldTrace] 输出目录：{out_dir}")
    return subprocess.call(cmd, env=env, cwd=str(SRC))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="启动 GoldTrace 工作室")
    parser.add_argument("target", nargs="?", default=None, help="可选：拖入的 .gtpcb 工程或图片")
    parser.add_argument("--cli", action="store_true", help="对拖入的图片直接命令行制板，不打开工作室")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    target = Path(args.target).expanduser().resolve() if args.target else None
    if target is not None and not target.is_file():
        raise SystemExit(f"找不到文件：{target}")

    if args.cli:
        if target is None or target.suffix.lower() not in IMAGE_EXTS:
            raise SystemExit("--cli 需要一张图片（png/jpg/jpeg/webp）。")
        return _run_cli(target)

    base_url = _ensure_server(args.no_browser)
    open_url = base_url
    if target is not None:
        suffix = target.suffix.lower()
        if suffix == ".gtpcb":
            data = _post_file("/api/project", target, base_url=base_url)
        elif suffix in IMAGE_EXTS:
            data = _post_file("/api/upload", target, base_url=base_url)
        else:
            raise SystemExit("只支持拖入 .gtpcb 工程或 png/jpg/jpeg/webp 图片。")
        sid = data.get("session_id")
        if not sid:
            raise SystemExit("工作室没有返回会话，请在页面中手动打开文件。")
        open_url = f"{base_url}/?session={sid}"
        print(f"[GoldTrace] 已载入 {target.name}")

    if not args.no_browser:
        webbrowser.open(open_url)
    print(f"[GoldTrace Studio] {open_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
