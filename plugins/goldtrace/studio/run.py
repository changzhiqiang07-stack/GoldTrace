"""Launch GoldTrace Studio local Web server and open browser."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
from urllib.request import build_opener, ProxyHandler
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import uvicorn

STUDIO_VERSION = "4.13.1"


def _default_port() -> int:
    raw = os.environ.get("GOLDTRACE_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1024 <= port <= 65535:
                return port
        except ValueError:
            pass
    return 8781


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        try:
            return sock.connect_ex((host, port)) == 0
        except OSError:
            return False


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(description="Launch GoldTrace Studio — PCB Art Generator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=_default_port())
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    opener = build_opener(ProxyHandler({}))
    timeout = 3.5 if os.name == "nt" else 1.5

    def probe_health() -> tuple[bool, bool, str | None]:
        try:
            with opener.open(url + "/api/health", timeout=timeout) as response:
                health = json.load(response)
            if isinstance(health, dict) and health.get("service") == "goldtrace-local":
                ver = health.get("version")
                return True, ver == STUDIO_VERSION, str(ver) if ver is not None else None
            return False, False, None
        except (OSError, ValueError, AttributeError):
            return False, False, None

    is_goldtrace, version_match, running_version = probe_health()
    if is_goldtrace:
        if not version_match:
            print(
                f"[GoldTrace Studio] 错误：端口 {args.port} 已被旧版 GoldTrace（v{running_version}）占用，"
                f"当前版本为 v{STUDIO_VERSION}。请先保存工程并关闭旧进程后再重启。",
                file=sys.stderr,
            )
            raise SystemExit(1)
        if not args.no_browser:
            webbrowser.open(url)
            return
        print(f"[GoldTrace Studio] 已在 {url} 运行（v{STUDIO_VERSION}）")
        return

    if _port_in_use(args.host, args.port):
        print(
            f"[GoldTrace Studio] 错误：端口 {args.port} 已被其他程序占用，无法启动。"
            "请关闭占用程序，或通过环境变量 GOLDTRACE_PORT 指定其他端口。",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not args.no_browser:
        def open_when_ready() -> None:
            wait = threading.Event()
            for _ in range(120):
                ok, match, _ = probe_health()
                if ok and match:
                    webbrowser.open(url)
                    return
                wait.wait(0.25)

        threading.Thread(target=open_when_ready, daemon=True).start()

    print(f"[GoldTrace Studio] Running at {url}")
    uvicorn.run("pcb_art.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
