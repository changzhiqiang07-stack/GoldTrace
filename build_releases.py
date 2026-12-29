"""Build all 3 clean GoldTrace v0.4.8 release ZIPs from the single canonical Studio 4.13.1 core."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

VERSION = "0.4.8"
REPO = Path(__file__).resolve().parent
STUDIO_SRC = REPO / "plugins/goldtrace/studio"
CODEX_SRC = REPO / "plugins/goldtrace"
AG_SRC = REPO / "antigravity"

SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".cache", "tests"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".gtpcb", ".zip", ".log"}
FORBIDDEN_FRAGMENTS = (
    b"C:\\Users\\27521",
    b"C:/Users/27521",
    b"hf_" + b"token_secret_dummy",  # placeholder; real regex below
)
import re
SECRET_PATTERNS = [
    re.compile(rb"C:[\\/]Users[\\/]27521", re.IGNORECASE),
    re.compile(rb"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(rb"\bAIza[0-9A-Za-z_-]{25,}\b"),
    re.compile(rb"\bnvapi-[A-Za-z0-9_-]{20,}\b"),
    re.compile(rb"\bms-[0-9a-f]{8}-[0-9a-f]{4}-", re.IGNORECASE),
]


def iter_files(root: Path, *, exclude_top: set[str] | None = None):
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if exclude_top and rel.parts[0] in exclude_top:
            continue
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIXES:
            continue
        yield p, rel.as_posix()


def add_file(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
    raw = src.read_bytes()
    for pat in SECRET_PATTERNS:
        m = pat.search(raw)
        if m:
            raise RuntimeError(f"AUDIT FAIL in {arcname}: matched forbidden pattern {pat.pattern!r}: {m.group(0)[:40]!r}")
    info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 29, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    zf.writestr(info, raw)


def build_standalone(out_dir: Path) -> Path:
    dest = out_dir / f"GoldTrace-Standalone-{VERSION}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in ("启动GoldTrace.cmd", "README.md", "安装说明.md"):
            add_file(zf, REPO / fname, fname)
        add_file(zf, CODEX_SRC / "runtime.py", "plugins/goldtrace/runtime.py")
        for p, rel in iter_files(STUDIO_SRC):
            add_file(zf, p, f"plugins/goldtrace/studio/{rel}")
    return dest


def build_codex(out_dir: Path) -> Path:
    dest = out_dir / f"GoldTrace-Codex-{VERSION}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in ("安装插件.cmd", "打开制板项目.cmd", "install.py", "README.md", "安装说明.md"):
            add_file(zf, REPO / fname, fname)
        add_file(zf, REPO / ".agents/plugins/marketplace.json", ".agents/plugins/marketplace.json")
        for p, rel in iter_files(REPO / "PCB-Studio"):
            add_file(zf, p, f"PCB-Studio/{rel}")
        for p, rel in iter_files(CODEX_SRC):
            add_file(zf, p, f"plugins/goldtrace/{rel}")
    return dest


def build_antigravity(out_dir: Path) -> Path:
    dest = out_dir / f"GoldTrace-Antigravity-{VERSION}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in ("安装Antigravity插件.cmd", "install_antigravity.py", "安装说明.md"):
            add_file(zf, AG_SRC / fname, fname)
        for p, rel in iter_files(AG_SRC / "goldtrace-pcb-art"):
            add_file(zf, p, f"goldtrace-pcb-art/{rel}")
        for p, rel in iter_files(STUDIO_SRC):
            add_file(zf, p, f"goldtrace-pcb-art/studio/{rel}")
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO / "dist"))
    args = parser.parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = [build_standalone(out_dir), build_codex(out_dir), build_antigravity(out_dir)]
    lines = []
    for z in zips:
        digest = sha256(z)
        with zipfile.ZipFile(z) as zf:
            cnt = len(zf.namelist())
        print(f"BUILT {z.name}: {z.stat().st_size:,} B | {cnt} files | sha256={digest}")
        lines.append(f"{digest}  {z.name}")
    sums = out_dir / "SHA256SUMS.txt"
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (REPO / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"WROTE {sums}")


if __name__ == "__main__":
    main()
