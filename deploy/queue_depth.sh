#!/usr/bin/env bash
# 深度任务串行队列（HardBLINK 3/4/5 点 × 三模式）
#
# 三处必须守住的约定（都踩过）：
#   1. modes 用逗号分隔。runner 里是 args.modes.split(",")，
#      写成 "pp tool standard" 会变成一个非法模式名，产出的文件名对不上任何结果。
#   2. 统一 8192 单预算。不再 4096+retry8192：贪心解码对撞顶条目重试会逐字复现，
#      只是把同一批样本再烧一遍算力，还会让同一文件里混两种预算。
#   3. WORK 必须先定义（旧版漏了，set -u 下直接炸）。
#
# Instruct 的三模式已全量跑完（1038 条），仅在需要复核时才手动重跑，不再入队。
set -uo pipefail

WORK=/root/autodl-tmp/p2
PY=/root/miniconda3/bin/python
LOG=$WORK/logs/queue_depth.log
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

run_depth() {  # $1=model $2=modes(逗号分隔) $3=splits
    local model=$1 modes=$2 splits=$3
    say "开始 depth: $model / $modes / $splits"
    cd "$WORK/code"
    $PY -u ./46_run_depth.py \
        --model "$model" --modes "$modes" --splits "$splits" \
        --max-new-tokens 8192 --resume >> "$LOG" 2>&1
    say "结束 depth: $model / $modes（退出码 $?）"
}

say "==== 深度队列启动 ===="
run_depth Qwen3-VL-4B-Thinking "pp,tool,standard" "3,4,5"
say "==== 深度队列结束 ===="
