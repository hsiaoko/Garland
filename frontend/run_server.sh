#!/usr/bin/env bash
# Garland UI server launcher.
#
# The chunk retriever's sentence-transformers import pulls in torchcodec,
# which needs CUDA-13 (libnvrtc.so.13) and FFmpeg (libavutil.so.*) shared
# libraries. They are not on the default loader path, so we add:
#   - base env's pip-installed NVIDIA libs (nvidia/*/lib)
#   - the graphagent conda env's lib dir (FFmpeg 5 shared libs)
# Adjust GRAPHAGENT_LIB if your env lives elsewhere.

set -euo pipefail
cd "$(dirname "$0")/.."

SITE_PKGS="${SITE_PKGS:-/home/zhuxk/anaconda3/lib/python3.13/site-packages}"
GRAPHAGENT_LIB="${GRAPHAGENT_LIB:-/home/zhuxk/anaconda3/envs/graphagent/lib}"

NVIDIA_LIBS=$(echo "$SITE_PKGS"/nvidia/*/lib | tr ' ' ':')
export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${GRAPHAGENT_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 与 scripts/ask.py 运行环境对齐（MKL 线程 / 离线 HF 模型 / src 导入路径）
export MKL_SERVICE_FORCE_INTEL=1
export HF_HUB_OFFLINE=1
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8791}"

echo "[run_server] LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "[run_server] serving on http://$HOST:$PORT  (logs: /tmp/garland_server.log)"
exec python3 -m uvicorn frontend.server:app --host "$HOST" --port "$PORT"
