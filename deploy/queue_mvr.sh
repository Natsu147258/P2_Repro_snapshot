#!/usr/bin/env bash
# 无人值守队列（MVR）：按上游口径跑 Thinking 三模式。
#   口径 = qwen3vl 原生 prompt + max_new_tokens 8192 + 贪心 + 不做重试
#   （上游 icl_qwen4b_pp_mvr.py 就是 model.generate(**inputs, max_new_tokens=8192)）
# 每条结果即时落盘，重启后自动跳过已完成的 idx，所以可以随便断。
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

LOG=$WORK/logs/queue_mvr.log
say() { echo "[$(date +%m-%d\ %H:%M:%S)] $*" | tee -a "$LOG"; }

EXPECT=133   # MVR val 条数

count() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

run_job() {  # $1=model  $2=mode
    local model=$1 mode=$2
    local out="$WORK/results/mvr_${model}_${mode}.jsonl"
    local got
    got=$(count "$out")
    if [ "$got" -ge "$EXPECT" ]; then
        say "跳过 $model / $mode（已有 $got/$EXPECT）"
        return 0
    fi
    for attempt in 1 2 3 4 5; do
        say "开始 $model / $mode（已有 $got/$EXPECT，第 $attempt 次）"
        cd "$WORK/code"
        $PY -u ./20_run_mvr.py \
            --model "$model" --modes "$mode" \
            --prompt-set qwen --max-new-tokens 8192 \
            >> "$LOG" 2>&1
        got=$(count "$out")
        say "  → 现在 $got/$EXPECT"
        [ "$got" -ge "$EXPECT" ] && return 0
        say "  未达标，10 秒后重试"
        sleep 10
    done
    say "!! $model / $mode 重试 5 次仍未完成，跳过"
    return 1
}

say "==== 队列启动（qwen prompt / 8192 / 贪心 / 无重试） ===="
for mode in standard tool pp; do
    run_job Qwen3-VL-4B-Thinking "$mode"
done
say "==== Qwen3-VL-4B-Thinking 的 MVR 三模式完成 ===="

if [ -x ./queue_depth.sh ]; then
    say "接续执行深度任务队列"
    bash ./queue_depth.sh
fi
