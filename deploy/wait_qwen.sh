#!/usr/bin/env bash
# 等车道A（4B）全部跑完，再独占 GPU 补跑 Qwen VisCorr pp。
#
# 为什么不等车道B：车道B 的 2B standard 一结束（约 11-22 23:00），车道A 还在跑 4B 深度/四任务。
# Qwen3-VL-4B 与 4B 并行会把 4B 单条从 179s 拖到 270s（实测 1.5x），车道A 会从 35h 涨到 52h，
# 直接吃掉死线余量。所以这一格必须排在车道A 之后，属于「锦上添花」，不是关键路径。
#
# 预算是 32768（上游 icl_qwen4b_pp_viscorr.py:75），单条可能 200–400s，172 条约 10–19h。
# 因此设硬截止：最多等 44h；若启动时已晚于第 44h 就放弃（留给 Fig.5/6/7 的时间更多）。
#
# 幂等：flock 防重复启动；74 用 --resume，中断可续。
set -uo pipefail
W=/root/autodl-tmp/p2
L=$W/logs/queue_v4.log
QL=$W/logs/wait_qwen.log
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$QL"; }

exec 9>/tmp/wait_qwen.lock
flock -n 9 || { echo "已有守候进程，退出"; exit 0; }

say "守候启动，等车道A 完成（最长 44h）"
waited=0
while [ "$waited" -lt 2640 ]; do
  if grep -q "车道A 完成" "$L" 2>/dev/null; then
    say "检测到车道A 完成，已等 $((waited/60))h"
    break
  fi
  sleep 60
  waited=$((waited+1))
done
if [ "$waited" -ge 2640 ]; then
  say "等满 44h 车道A 仍未完成，放弃 Qwen VisCorr（保 Fig.5/6/7）"
  exit 0
fi

# 等显存释放
free=0
for i in $(seq 1 60); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$free" -ge 14000 ] && break
  sleep 30
done
say "空闲 ${free}MiB，启动 Qwen VisCorr pp（预算 32768）"

cd "$W" || exit 1
source ./config.sh
cd "$W/code" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 1 2 3; do
  "$PY" -u ./74_run_tasks_qwen.py --model Qwen3-VL-4B-Thinking \
      --tasks Visual_Correspondence --modes pp --resume \
      >> "$W/logs/qwen_viscorr.log" 2>&1
  rc=$?
  say "qwen_viscorr 第 $i 次 rc=$rc"
  [ $rc -eq 0 ] && break
  sleep 30
done
say "Qwen VisCorr 结束"
