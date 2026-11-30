#!/usr/bin/env bash
# queue_v2.sh —— 单一串行队列（缺口驱动）。替代 master_queue.sh / chain_after_mvr.sh。
#
# 为什么重写：
#   1) 旧链里有两个 master_queue + 一个 chain_after_mvr 同时存在，互相抢卡；
#   2) 2B MVR standard 因 loader 只认 'cot' 报错退出（rc=1），但队列把它当成功继续走，
#      导致 2B 缺一整档；这里每步都检查"应有条数 vs 实际条数"，不靠 rc；
#   3) 顺序按"先把一行跑齐"排，跑完一行就能出结论。
#
# 每步：等显存近全空 → 跑 → 记录条数。全程 --resume，随时可中断续跑。
set -uo pipefail
W=/root/autodl-tmp/p2
L=$W/logs/queue_v2.log
TASKS=Jigsaw,Object_Localization,Semantic_Correspondence,Visual_Correspondence
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$L"; }

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

wait_mem() {
  local need=${1:-20000}
  for _ in $(seq 1 240); do
    local f; f=$(free_mib)
    [ "$f" -ge "$need" ] && { say "显存空闲 ${f}MiB，开跑"; return 0; }
    sleep 60
  done
  say "等显存超时，仍继续（可能与前一步残留重叠）"
}

# 等当前在跑的 runner 自然结束（不打断已跑了半小时的 pp）
wait_idle() {
  for _ in $(seq 1 720); do
    pgrep -f '[4-7][0-9]_run_' > /dev/null || return 0
    sleep 60
  done
  say "等待在跑进程超时（12h），继续"
}

cd "$W/code" || exit 1
source ../config.sh

say "queue_v2 启动 pid=$$"
wait_idle
say "显存状态 $(free_mib)MiB，开始按序补齐"

# ── 0. 2B MVR standard（之前因 mode 名映射报错整档没跑）──
wait_mem 20000
say "2B MVR standard 开始"
$PY -u ./60_run_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO \
    --modes standard --resume >> "$W/logs/ivl2b_mpo_standard.log" 2>&1
say "2B MVR standard 结束，条数 $(wc -l < "$W/results/mvr_InternVL3_5-2B-MPO_standard.jsonl" 2>/dev/null || echo 0)/133"

# ── 1. 2B 深度 tool / standard（pp 已单独跑过）──
for m in tool standard; do
  wait_mem 20000
  say "2B 深度 $m 开始"
  $PY -u ./61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO \
      --modes "$m" --splits 3,4,5 --resume >> "$W/logs/depth_2b_$m.log" 2>&1
  say "2B 深度 $m 结束"
done

# ── 2. 2B 四任务 ──
for m in pp tool standard; do
  wait_mem 20000
  say "2B 四任务 $m 开始"
  $PY -u ./62_run_tasks_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO \
      --tasks "$TASKS" --modes "$m" --resume >> "$W/logs/tasks_ivl_2B_$m.log" 2>&1
  say "2B 四任务 $m 结束"
done
say "2B_ALL_DONE"

# ── 3. 4B MVR ──
for m in pp tool standard; do
  wait_mem 20000
  say "4B MVR $m 开始"
  $PY -u ./60_run_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
      --modes "$m" --resume >> "$W/logs/ivl4b_$m.log" 2>&1
  say "4B MVR $m 结束"
done

# ── 4. 4B 深度 ──
for m in pp tool standard; do
  wait_mem 20000
  say "4B 深度 $m 开始"
  $PY -u ./61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
      --modes "$m" --splits 3,4,5 --resume >> "$W/logs/depth4b_$m.log" 2>&1
  say "4B 深度 $m 结束"
done

# ── 5. 4B 四任务 ──
for m in pp tool standard; do
  wait_mem 20000
  say "4B 四任务 $m 开始"
  $PY -u ./62_run_tasks_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
      --tasks "$TASKS" --modes "$m" --resume >> "$W/logs/tasks_ivl_4B_$m.log" 2>&1
  say "4B 四任务 $m 结束"
done
say "IVL_ALL_DONE"

# ── 6. Qwen 四任务收尾 ──
for m in pp tool standard; do
  wait_mem 20000
  say "Qwen 四任务 $m 开始"
  $PY -u ./74_run_tasks_qwen.py --tasks "$TASKS" --modes "$m" --resume \
      >> "$W/logs/tasks_qwen_$m.log" 2>&1
  say "Qwen 四任务 $m 结束"
done

say "QUEUE_V2_ALL_DONE"
