#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
SMOKE=""
if [ "${1:-}" = "--smoke" ]; then SMOKE="--smoke"; fi
echo "== MemAvailable =="; grep MemAvailable /proc/meminfo
# nice 19：训练只占用空闲 CPU，保持本机可交互；线程数默认 cap 8（SFT_OPD_THREADS 可改）
nice -n 19 uv run python -m src.sft --config configs/sft.yaml $SMOKE
nice -n 19 uv run python -m src.opd --config configs/opd.yaml $SMOKE
nice -n 19 uv run python -m src.evaluate --config configs/eval.yaml $SMOKE
nice -n 19 uv run python -m src.curves
echo "全部完成：results/ 下查看 metrics.json、samples.md、figures/"
