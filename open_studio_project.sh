#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$ROOT/PCB-Studio"
if [ ! -f "$WORKSPACE/AGENTS.md" ]; then
  echo "找不到 PCB-Studio/AGENTS.md，请完整解压安装包。" >&2
  exit 1
fi
if command -v codex >/dev/null 2>&1; then
  exec codex app "$WORKSPACE"
fi
echo "请在 Codex 桌面版中打开以下文件夹并新建对话："
echo "$WORKSPACE"
