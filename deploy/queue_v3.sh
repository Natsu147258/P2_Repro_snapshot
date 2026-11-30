#!/usr/bin/env bash
# queue_v3.sh —— 双车道并行（替代 queue_v2 的单串行）。
#
# 为什么改：单进程时 GPU 利用率只有 43%，瓶颈在 CPU 侧（读图/切块/编码），
# 双进程实测把利用率顶到 99%、单进程速度不降 → 净吞吐接近 2 倍，且不改任何数值口径
# （每条仍 batch=1、同 prompt、同 greedy），所以不是"偏离"，是纯调度优化。
#
# 实测（2026-11-21 22:56–23:00）：
#   2B 双进程：GPU 43%→100%，6.2GB→12.3GB，Semantic-tool 仍 45s/条（未变慢）
#   4B 双进程：99%，21.9/24.6GB（余量 2.7GB，故 4B 只允许两路并发）
#
# 车道分配原则：两条车道总时长对齐；4B 步骤最多两路同时跑；
# 任何 4B 进程都可以配 2B/Qwen 进程（12+10=22GB，仍在预算内）。
set -uo pipefail
W=/root/autodl-tmp/p2
cd "$W/code" || exit 1
source ../config.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=$W/logs/queue_v3.log
IVL2=OpenGVLab/InternVL3_5-2B-MPO
IVL4=OpenGVLab/InternVL3_5-4B-MPO
TASKS=Jigsaw,Object_Localization,Semantic_Correspondence,Visual_Correspondence
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$L"; }

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

run_step() {                       # run_step <tag> <need_mib> <cmd...>
  local tag=$1 need=$2; shift 2
  for i in 1 2 3 4; do
    for _ in $(seq 1 40); do      # 最多等 20 分钟显存
      [ "$(free_mib)" -ge "$need" ] && break
      sleep 30
    done
    say "▶ $tag (第 $i 次) 空闲 $(free_mib)MiB"
    "$@" >> "$W/logs/${tag}.log" 2>&1
    local rc=$?
    say "■ $tag rc=$rc"
    [ $rc -eq 0 ] && return 0
    say "  $tag 失败，20 秒后重试（--resume 不会重复已完成的条目）"
    sleep 20
  done
  say "✗ $tag 连续失败 4 次，跳过"
  return 1
}

laneA() {
  say "车道A 启动"
  run_step 4b_mvr  6000  "$PY" -u ./60_run_internvl.py --model "$IVL4" \
      --modes pp,tool,standard --resume
  run_step 4b_depth_pp 11000 "$PY" -u ./61_run_depth_internvl.py --model "$IVL4" \
      --modes pp --splits 3,4,5 --resume
  run_step 4b_tasks_pp 11000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL4" \
      --tasks "$TASKS" --modes pp --resume
  run_step 4b_depth_std 11000 "$PY" -u ./61_run_depth_internvl.py --model "$IVL4" \
      --modes standard --splits 3,4,5 --resume
  run_step 4b_tasks_std 11000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL4" \
      --tasks "$TASKS" --modes standard --resume
  say "车道A 完成"
}

laneB() {
  say "车道B 启动"
  run_step 4b_depth_tool 11000 "$PY" -u ./61_run_depth_internvl.py --model "$IVL4" \
      --modes tool --splits 3,4,5 --resume
  run_step 4b_tasks_tool 11000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL4" \
      --tasks "$TASKS" --modes tool --resume
  run_step 2b_tasks_tool 5000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL2" \
      --tasks "$TASKS" --modes tool --resume
  run_step 2b_tasks_std 5000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL2" \
      --tasks "$TASKS" --modes standard --resume
  run_step qwen_tasks_pp 6000 "$PY" -u ./74_run_tasks_qwen.py \
      --tasks "$TASKS" --modes pp --resume
  run_step qwen_tasks_tool 6000 "$PY" -u ./74_run_tasks_qwen.py \
      --tasks "$TASKS" --modes tool --resume
  run_step qwen_tasks_std 6000 "$PY" -u ./74_run_tasks_qwen.py \
      --tasks "$TASKS" --modes standard --resume
  say "车道B 完成"
}

say "queue_v3 启动 pid=$$ mode=${1:-both}"
case "${1:-both}" in
  A)   laneA; say "QUEUE_V3_A_DONE" ;;
  B)   laneB; say "QUEUE_V3_B_DONE" ;;
  *)   laneA & PA=$!
       laneB & PB=$!
       wait $PA; say "车道A 退出 rc=$?"
       wait $PB; say "车道B 退出 rc=$?"
       say "QUEUE_V3_ALL_DONE" ;;
esac
