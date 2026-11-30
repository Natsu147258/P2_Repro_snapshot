#!/usr/bin/env bash
# 深度 Thinking 全量守护：崩溃/掉线后自动重启，靠 --resume 续跑
# 刻意不加 --retry-null：贪心解码下重试产出与首次逐字相同，
# 对撞上限的条目只会再花 315 秒得到同一个 None。
set -uo pipefail
WORK=/root/autodl-tmp/p2
PY=/root/miniconda3/bin/python
LOG=$WORK/logs/watchdog_depth.log
say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }

say "==== 深度守护启动 ===="
while true; do
    if ! ps -eo cmd | grep -q '[4]6_run_depth.py'; then
        say "未发现 46_run_depth.py，启动全量"
        cd "$WORK/code"
        $PY -u ./46_run_depth.py --model Qwen3-VL-4B-Thinking \
            --modes pp,tool,standard --splits 3,4,5 \
            --max-new-tokens 8192 --resume >> "$WORK/logs/depth_th_full.log" 2>&1
        code=$?
        say "46_run_depth.py 退出（码 $code）"
        cd "$WORK"
    fi
    sleep 180
done
