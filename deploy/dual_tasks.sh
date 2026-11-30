#!/usr/bin/env bash
# 双进程并行：两个 runner 各领一组任务，写各自的结果文件，样本不重叠。
# 与 batch>1 不同：每条仍 batch=1、同一 prompt、同一 greedy 解码，数值口径不变。
# 用法: dual_tasks.sh <model> <mode> <tasksA> <tasksB> <tag>
set -uo pipefail
W=/root/autodl-tmp/p2
cd "$W/code" || exit 1
source ../config.sh
MODEL=$1; MODE=$2; A=$3; B=$4; TAG=${5:-dual}
LA=$W/logs/${TAG}_A.log; LB=$W/logs/${TAG}_B.log; LM=$W/logs/${TAG}.log
GPU=$W/logs/${TAG}_gpu.csv
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$LM"; }

say "start model=$MODEL mode=$MODE A=$A B=$B pid=$$"
echo "ts,util,mem_used,power" > "$GPU"
( while :; do
    nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits \
      | awk -v d="$(date +%H:%M:%S)" '{print d","$1","$2","$3}' >> "$GPU"
    sleep 15
  done ) &
MON=$!
echo $MON > /tmp/${TAG}_mon.pid

$PY -u ./62_run_tasks_internvl.py --model "$MODEL" --tasks "$A" --modes "$MODE" --resume >> "$LA" 2>&1 &
PA=$!
$PY -u ./62_run_tasks_internvl.py --model "$MODEL" --tasks "$B" --modes "$MODE" --resume >> "$LB" 2>&1 &
PB=$!
say "pids A=$PA B=$PB"
wait $PA; RA=$?
say "A done rc=$RA"
wait $PB; RB=$?
say "B done rc=$RB"
kill "$(cat /tmp/${TAG}_mon.pid)" 2>/dev/null
say "all done rcA=$RA rcB=$RB"
