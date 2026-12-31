#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
  echo "未找到 Python 3，请先安装 Python 3.10 或更新版本。" >&2
  exit 1
fi
exec "$PY" -I -B -X utf8 "$ROOT/install_antigravity.py" "$@"
