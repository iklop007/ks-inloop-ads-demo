#!/usr/bin/env bash
# 快手内循环广告算法全景 Demo —— 一键启动脚本
set -euo pipefail
cd "$(dirname "$0")"

# 1. 选择 Python 解释器（3.15 → 3.14 → 3.12 → 系统默认）
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.15 python3.14 python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
echo "使用解释器: $PY ($("$PY" --version 2>&1))"

# 2. 虚拟环境（幂等）
if [ ! -x .venv/bin/python ]; then
  echo "创建虚拟环境 .venv ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# 3. 依赖安装（幂等；只装二进制轮子，避免编译）
if ! python -c "import fastapi, uvicorn, numpy" >/dev/null 2>&1; then
  echo "安装依赖 (binary wheels only) ..."
  python -m pip install --only-binary=:all: --disable-pip-version-check -q -r requirements.txt
fi

PORT="${PORT:-8000}"
echo ""
echo "=============================================="
echo "  打开浏览器访问: http://127.0.0.1:${PORT}"
echo "  （模型初始化约 10~20 秒，页面会自动显示进度）"
echo "=============================================="
echo ""
exec python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" --workers 1
