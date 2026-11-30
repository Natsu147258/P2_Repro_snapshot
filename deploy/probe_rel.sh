#!/usr/bin/env bash
# 真·关系对照：4点 pp 取 20 条跑 add_relations=True / relation_cap=1000
# 基线不用重跑——results/depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 已有全量 119 条，
# 同一批 qid 直接配对比较（撞顶率、非撞顶准确率、token、耗时）。
set -uo pipefail
WORK=/root/autodl-tmp/p2
PY=/root/miniconda3/bin/python
LOG=$WORK/logs/probe_rel.log
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

cd "$WORK/code"
say "关系对照开始（20 条，add_relations=True, cap=1000）"
$PY -u ./46_run_depth.py --model Qwen3-VL-4B-Thinking --modes pp --splits 4 \
    --limit 20 --max-new-tokens 8192 --add-relations --relation-cap 1000 \
    --resume --tag rel2 >> "$LOG" 2>&1
say "关系对照结束（退出码 $?）"
