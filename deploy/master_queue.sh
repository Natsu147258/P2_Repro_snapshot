#!/usr/bin/env bash
# 严格单流队列：一次只让一个模型占卡。
# 实测两流并行把每条耗时拉到 2–2.4 倍（2B MVR tool：单流 24s → 双流 58s），
# 总吞吐从 ~150 条/h 掉到 ~108 条/h —— 并行在这台卡上是负收益，所以每步都等显存近全空。
# 全部带 --resume，中断可续；日志 logs/master_queue.log。
set -uo pipefail
W=/root/autodl-tmp/p2
L=$W/logs/master_queue.log
TASKS=Jigsaw,Object_Localization,Semantic_Correspondence,Visual_Correspondence
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$L"; }

wait_mem() {
  local need=${1:-20000} tries=${2:-240} free
  for _ in $(seq 1 "$tries"); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$free" -ge "$need" ] && { say "空闲显存 ${free}MiB 达标（需 ${need}）"; return 0; }
    sleep 60
  done
  say "等显存超时（需 ${need}MiB，当前 ${free}MiB），仍继续"
  return 0
}

say "master 启动，等待 2B 深度完成（DEPTH_2B_DONE）"
for _ in $(seq 1 2880); do
  grep -q "DEPTH_2B_DONE" "$W/logs/chain.log" 2>/dev/null && break
  sleep 60
done
grep -q "DEPTH_2B_DONE" "$W/logs/chain.log" 2>/dev/null \
  && say "检测到 DEPTH_2B_DONE" || say "等待超时（48h），仍继续"

cd "$W/code" || exit 1
source ../config.sh

# ── 1. 2B 四任务：先把 2B 整行收齐 ──
for m in pp tool standard; do
  wait_mem 20000
  say "2B 四任务 $m 开始"
  $PY -u ./62_run_tasks_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO \
      --tasks "$TASKS" --modes "$m" --resume >> "$W/logs/tasks_ivl_2B_$m.log" 2>&1
  say "2B 四任务 $m 结束 rc=$?"
done
say "2B_ALL_DONE"

# ── 2. 4B MVR ──
for m in pp tool standard; do
  wait_mem 20000
  say "4B MVR $m 开始"
  $PY -u ./60_run_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
      --modes "$m" --resume >> "$W/logs/ivl4b_$m.log" 2>&1
  say "4B MVR $m 结束 rc=$?"
done

# ── 3. 4B 深度 ──
for m in pp tool standard; do
  wait_mem 20000
  say "4B 深度 $m 开始"
  $PY -u ./61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
      --modes "$m" --splits 3,4,5 --resume >> "$W/logs/depth4b_$m.log" 2>&1
  say "4B 深度 $m 结束 rc=$?"
done

# ── 4. 4B 四任务 ──
for m in pp tool standard; do
  wait_mem 20000
  say "4B 四任务 $m 开始"
  $PY -u ./62_run_tasks_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
      --tasks "$TASKS" --modes "$m" --resume >> "$W/logs/tasks_ivl_4B_$m.log" 2>&1
  say "4B 四任务 $m 结束 rc=$?"
done
say "IVL_ALL_DONE"

# ── 5. Qwen 四任务：最后收尾（MVR/深度已跑满） ──
for m in pp tool standard; do
  wait_mem 20000
  say "Qwen 四任务 $m 开始"
  $PY -u ./74_run_tasks_qwen.py --tasks "$TASKS" --modes "$m" --resume \
      >> "$W/logs/tasks_qwen_$m.log" 2>&1
  say "Qwen 四任务 $m 结束 rc=$?"
done

say "MASTER_ALL_DONE"
