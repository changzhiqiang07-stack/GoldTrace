"""Explicit first-run setup and local-only Studio startup for the GoldTrace MCP server."""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time


def _studio_port() -> int:
    raw = os.environ.get("GOLDTRACE_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1024 <= port <= 65535:
                return port
        except ValueError:
            pass
    return 8782


STUDIO = Path(__file__).resolve().parent / "studio"
HOST = "127.0.0.1"
PORT = _studio_port()
STUDIO_VERSION = "4.14.1"
URL = f"http://{HOST}:{PORT}"
VENV_PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"
HIDDEN = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_LOCK = threading.Lock()
_SETUP_HINT = "请在插件根目录执行 python3 -B runtime.py --setup（Windows 用 python）。"
_PEP508_DEP_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:\[[A-Za-z0-9_,.-]+\])?(?:\s*(?:>=|<=|==|!=|~=|>|<)\s*[A-Za-z0-9.*+-]+(?:\s*,\s*(?:>=|<=|==|!=|~=|>|<)\s*[A-Za-z0-9.*+-]+)*)?$"
)


def _app_data() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(base) / "GoldTrace"


@lru_cache(maxsize=1)
def _project() -> tuple[str, list[str]]:
    """Read the bundled literal version and dependency list, including on Python 3.10."""
    try:
        text = (STUDIO / "pyproject.toml").read_text(encoding="utf-8-sig")
        project = text.split("[project]", 1)[1].split("\n[", 1)[0]
        version = re.search(r'(?m)^version\s*=\s*"(\d+\.\d+\.\d+)"', project)
        packages = re.search(r"(?ms)^dependencies\s*=\s*(\[.*?^\])", project)
        if not version or not packages or not (STUDIO / "run.py").is_file():
            raise ValueError
        dependencies = ast.literal_eval(packages[1])
        if not isinstance(dependencies, list) or not dependencies or not all(
            isinstance(dep, str) and _PEP508_DEP_RE.fullmatch(dep.strip())
            for dep in dependencies
        ):
            raise ValueError
        return version[1], dependencies
    except (IndexError, OSError, SyntaxError, ValueError) as exc:
        raise RuntimeError("GoldTrace 工作室文件不完整或依赖格式不支持，请重新解压完整的插件包。") from exc


def _runtime_copy(version: str) -> Path:
    """Run outside the replaceable plugin cache. Copy code and web assets only."""
    files = {}
    checksum = hashlib.sha256()
    for pattern in ("pyproject.toml", "run.py", "src/pcb_art/*.py", "web/*.html", "web/*.css", "web/*.js"):
        for path in sorted(STUDIO.glob(pattern)):
            name = path.relative_to(STUDIO)
            if not path.is_file() or path.resolve() != STUDIO / name:
                raise RuntimeError("工作室源码路径异常，请重新安装插件。")
            data = path.read_bytes()
            files[name] = data
            checksum.update(name.as_posix().encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
    required = ("run.py", "pyproject.toml", "web/index.html", "web/app.js", "src/pcb_art/server.py",
                "src/pcb_art/source_guard.py", "src/pcb_art/ink_spacing.py",
                "src/pcb_art/standalone_lineart.py", "src/pcb_art/region_polish.py")
    if not all(Path(name) in files for name in required):
        raise RuntimeError("缺少工作室代码或网页，请确认插件包完整。")
    # Windows can transparently virtualize LOCALAPPDATA for packaged apps.
    # Resolve the *existing* engine folder, not the future path of its parent.
    base = _app_data() / "engines"
    base.mkdir(parents=True, exist_ok=True)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if base.is_symlink() or (reparse_flag and getattr(base.lstat(), "st_file_attributes", 0) & reparse_flag):
        raise RuntimeError("工作室运行目录不可使用符号链接或目录联接。")
    resolved_base = base.resolve(strict=True)
    directory = resolved_base / f"{version}-{checksum.hexdigest()[:16]}"

    def _prune_engines(keep: Path) -> None:
        now = time.time()
        candidates: list[tuple[float, Path]] = []
        for entry in resolved_base.iterdir():
            if not entry.is_dir() or entry == keep:
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            if entry.name.startswith(".staging-"):
                if now - mtime > 600:
                    shutil.rmtree(entry, ignore_errors=True)
                continue
            candidates.append((mtime, entry))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, old_dir in candidates[1:]:
            shutil.rmtree(old_dir, ignore_errors=True)

    if directory.is_dir():
        complete = True
        for name, data in files.items():
            target = directory / name
            try:
                if target.resolve() != target or target.read_bytes() != data:
                    complete = False
                    break
            except OSError:
                complete = False
                break
        if complete:
            _prune_engines(directory)
            return directory

    staging = resolved_base / f".staging-{version}-{checksum.hexdigest()[:16]}-{os.getpid()}-{secrets.token_hex(4)}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=False)
    try:
        for name, data in files.items():
            target = staging / name
            if target.resolve() != target:
                raise RuntimeError("工作室运行目录含重定向，请检查本机目录。")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(data)
            if target.stat().st_size != len(data):
                raise RuntimeError("工作室运行文件写入不完整。")
        try:
            os.replace(staging, directory)
        except OSError:
            if directory.is_dir():
                shutil.rmtree(staging, ignore_errors=True)
                ok = True
                for name, data in files.items():
                    target = directory / name
                    try:
                        if target.resolve() != target or target.read_bytes() != data:
                            ok = False
                            break
                    except OSError:
                        ok = False
                        break
                if ok:
                    _prune_engines(directory)
                    return directory
                # Stale/corrupted target directory: replace by moving aside if possible
                backup = resolved_base / f".stale-{version}-{secrets.token_hex(4)}"
                try:
                    os.replace(directory, backup)
                    os.replace(staging, directory)
                    shutil.rmtree(backup, ignore_errors=True)
                except OSError as exc:
                    raise RuntimeError("工作室运行文件与插件版本不一致。") from exc
            else:
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    _prune_engines(directory)
    return directory


def _compatible(python: Path) -> bool:
    """Check the actual Studio imports without starting a listener or installing packages."""
    if not python.is_file():
        return False
    probe = """
import sys
if sys.version_info < (3, 10):
    sys.exit(1)
sys.path.insert(0, 'src')
import uvicorn
from vtracer import Config
import gradio_client
import onnxruntime
from pcb_art.server import app
"""
    try:
        result = subprocess.run(
            [str(python), "-B", "-E", "-c", probe], cwd=STUDIO, timeout=30,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=HIDDEN,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _python() -> Path:
    candidates = (
        _app_data() / "venv" / VENV_PYTHON,
        Path(sys.executable),
    )
    for python in dict.fromkeys(candidates):
        if _compatible(python):
            return python
    raise RuntimeError(f"找不到含 GoldTrace 依赖的 Python 3.10 或更新版本。{_SETUP_HINT}")


def setup() -> None:
    """Install only the runtime dependencies explicitly requested by the user."""
    if sys.version_info < (3, 10):
        raise RuntimeError("请先安装 Python 3.10 或更新版本。")
    version, dependencies = _project()
    data_root = _app_data()
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if data_root.exists() and (data_root.is_symlink() or (reparse_flag and getattr(data_root.lstat(), "st_file_attributes", 0) & reparse_flag)):
        raise RuntimeError(f"{data_root} 是符号链接或目录联接，请检查后重试。")
    data_root.mkdir(parents=True, exist_ok=True)
    environment = data_root / "venv"
    python = environment / VENV_PYTHON
    if environment.exists() and (not (environment / "pyvenv.cfg").is_file() or not python.is_file()):
        if environment.is_symlink() or getattr(environment.lstat(), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
            raise RuntimeError(f"{environment} 是符号链接或目录联接，请检查后重试。")
        shutil.rmtree(environment, ignore_errors=True)
    if not python.is_file():
        subprocess.run([sys.executable, "-I", "-B", "-m", "venv", str(environment)], check=True)
    subprocess.run(
        [str(python), "-I", "-B", "-m", "pip", "install", "--disable-pip-version-check",
         "--no-input", *dependencies], check=True,
    )
    if not _compatible(python):
        raise RuntimeError("依赖安装后工作室导入失败。请检查 Python 版本、系统运行库及上方安装输出。")
    print(f"GoldTrace Studio {version} 已就绪，运行环境位于 {environment}")


def _running(version: str) -> bool:
    # Use a direct loopback connection. A proxy or redirect must never select
    # another machine for this service or receive the user's local artwork.
    # An unbound Windows loopback port may take ~2 seconds to return
    # WSAECONNREFUSED. A short HTTP timeout there prevented a cold start.
    connection = HTTPConnection(HOST, PORT, timeout=4 if os.name == "nt" else 1)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError
        health = json.loads(response.read(4096))
        if not isinstance(health, dict) or health.get("service") != "goldtrace-local":
            raise ValueError
        if health.get("version") != version:
            raise RuntimeError(f"端口 {PORT} 上的工作室版本不匹配。请保存项目并关闭旧版，再启动 {version}。")
        return True
    except ConnectionRefusedError:
        return False
    except (HTTPException, OSError, ValueError) as exc:
        raise RuntimeError(f"无法确认 {URL} 上的服务，请检查端口占用或稍后再试。") from exc
    finally:
        connection.close()


@contextmanager
def _startup_lock():
    """Separate Codex tasks can start their own MCP processes concurrently."""
    data = _app_data()
    data.mkdir(parents=True, exist_ok=True)
    with (data / "startup.lock").open("a+b") as lock:
        locked = False
        try:
            if os.name == "nt":
                import msvcrt

                deadline = time.monotonic() + 60
                while True:
                    try:
                        lock.seek(0)
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("另一个任务仍在启动 GoldTrace，请稍后重试。")
                        time.sleep(.2)
            else:
                import fcntl

                deadline = time.monotonic() + 60
                while True:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise RuntimeError("另一个任务仍在启动 GoldTrace，请稍后重试。")
                        time.sleep(.2)
            yield
        finally:
            if locked:
                try:
                    if os.name == "nt":
                        import msvcrt

                        lock.seek(0)
                        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _log_tail(log_path: Path, lines: int = 25) -> str:
    try:
        if not log_path.is_file():
            return ""
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:]).strip()
    except OSError:
        return ""


def _prune_hotreload(data_dir: Path, max_age_seconds: int = 7 * 24 * 3600) -> None:
    hot_dir = data_dir / "hotreload"
    if not hot_dir.is_dir():
        return
    cutoff = time.time() - max_age_seconds
    for entry in hot_dir.iterdir():
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
        except OSError:
            pass


def start_studio() -> str:
    """Return the verified local Studio URL. Never install anything on an MCP call."""
    # Codex can replace the plugin cache while its old MCP process is
    # still open. A verified, same-version engine runs from a separate
    # directory, so a warm connection needs no files from the old cache.
    if _running(STUDIO_VERSION):
        return URL
    try:
        with _LOCK, _startup_lock():
            if _running(STUDIO_VERSION):
                return URL
            version, _ = _project()
            if version != STUDIO_VERSION:
                raise RuntimeError(f"插件与工作室源码版本不符，请重新安装包含 {STUDIO_VERSION} 的完整插件包。")
            data_dir = _app_data()
            _prune_hotreload(data_dir)
            python = _python()
            engine = _runtime_copy(version)
            env = os.environ.copy()
            env.setdefault("GOLDTRACE_CACHE_DIR", str(data_dir / "cache"))
            env["GOLDTRACE_LINKS_DIR"] = str(data_dir / "links")
            env["GOLDTRACE_PORT"] = str(PORT)
            env.setdefault("GOLDTRACE_PLUGIN_MODE", "antigravity")
            logs_dir = data_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = logs_dir / "studio.log"
            try:
                if log_path.is_file() and log_path.stat().st_size > 2 * 1024 * 1024:
                    log_path.write_text("", encoding="utf-8")
            except OSError:
                pass
            launch_flags = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
                if os.name == "nt"
                else 0
            )
            with log_path.open("ab") as log_file:
                process = subprocess.Popen(
                    [str(python), "-B", "-E", "-X", "utf8", str(engine / "run.py"),
                     "--host", HOST, "--port", str(PORT), "--no-browser"],
                    cwd=engine, env=env, stdin=subprocess.DEVNULL, stdout=log_file,
                    stderr=log_file, creationflags=launch_flags, close_fds=True,
                    start_new_session=os.name != "nt",
                )
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if _running(version):
                    return URL
                if process.poll() is not None:
                    tail = _log_tail(log_path)
                    extra = f"\n日志尾部：\n{tail}" if tail else ""
                    raise RuntimeError(f"GoldTrace 启动失败，退出码 {process.returncode}。{_SETUP_HINT}{extra}")
                time.sleep(.25)
            try:
                process.terminate()
                process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    process.kill()
                except OSError:
                    pass
            tail = _log_tail(log_path)
            extra = f"\n日志尾部：\n{tail}" if tail else ""
            raise RuntimeError(f"等待 GoldTrace 启动超时，请稍后重试或检查 {URL}。{extra}")
    except OSError as exc:
        raise RuntimeError(f"无法启动 GoldTrace，请检查本地应用数据目录和 Python 的执行权限。{exc}") from exc


def link_project(project: Path) -> str:
    """Keep a deliberately selected local copy, never a path supplied over HTTP."""
    if project.suffix.lower() != ".gtpcb" or not project.is_file():
        raise ValueError("请指定一个已保存的 .gtpcb 工程。")
    if project.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("工程文件超过 128 MiB。")
    directory = _app_data() / "links"
    directory.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(8)
    with project.open("rb") as source:
        if source.read(4) != b"PK\x03\x04":
            raise ValueError("请选择 GoldTrace 导出的 .gtpcb 工程。")
        source.seek(0)
        with (directory / f"{key}.gtpcb").open("xb") as destination:
            shutil.copyfileobj(source, destination)
    return f"{URL}/?session={key}&view=top&revision=1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--setup", action="store_true", help="Create a local venv and install Studio dependencies")
    action.add_argument("--link", type=Path, metavar="FILE.gtpcb", help="Keep a local snapshot for reopening after restarting Studio")
    args = parser.parse_args()
    try:
        if args.setup:
            setup()
        elif args.link:
            start_studio()
            print(link_project(args.link))
        else:
            print(start_studio())
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
