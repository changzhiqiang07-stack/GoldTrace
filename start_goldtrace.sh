#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="$ROOT/plugins/goldtrace/runtime.py"
LAUNCH="$ROOT/plugins/goldtrace/studio/launch_studio.py"
export GOLDTRACE_PLUGIN_MODE="standalone"

if [ ! -f "$LAUNCH" ]; then
  echo "找不到 GoldTrace 工作室文件，请完整解压 ZIP 后再运行。" >&2
  exit 1
fi

if command -v python3 >/dev/null 2>&1; then
  SYS_PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  SYS_PY="$(command -v python)"
else
  echo "未找到 Python 3，请先安装 Python 3.10 或更新版本。" >&2
  exit 1
fi

if [ "$(uname -s)" = "Darwin" ]; then
  DATA_BASE="$HOME/Library/Application Support"
else
  DATA_BASE="${XDG_DATA_HOME:-$HOME/.local/share}"
fi
VENV_PY="$DATA_BASE/GoldTrace/venv/bin/python"

if [ ! -x "$VENV_PY" ] || ! "$VENV_PY" -B -c "import uvicorn, fastapi, gradio_client, cv2, vtracer, shapely, pydantic, skimage, httpx, onnxruntime" >/dev/null 2>&1; then
  echo "[GoldTrace] 正在准备本机 Python 环境，首次需要联网下载依赖..."
  "$SYS_PY" -I -B -X utf8 "$RUNTIME" --setup
fi

exec "$VENV_PY" -B -X utf8 "$LAUNCH" "$@"
