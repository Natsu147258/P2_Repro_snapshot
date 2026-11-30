#!/usr/bin/env bash
# queue_v4.sh —— 范围收窄版（2026-11-21 23:45，用户决定）
#
# 范围 = ③「P² 全跑 + 2B 全跑」
#   保留：六个任务的 P²(pp) 列（全模型） + 2B 的 tool/standard 补齐
#   砍掉：4B 的 tool/standard 全部、Qwen 四个辅助任务的 tool/standard
# 理由：论文主张在 P² 列；2B 已做完 68% 且单价最低，补齐最便宜，
#       能得到一行与论文逐格可比的完整模型。被砍的格子随时可补跑（--resume）。
#
# 车道分配（4B 独占一条车道，避免两个 4B 抢显存；Qwen 与 2B 同车道 12+10=22GB 可共存）：
#   车道A：4B MVR pp → 4B Depth pp → 4B 四任务 pp
#   车道B：Qwen 四任务 pp → 2B 四任务 tool → 2B 四任务 standard
set -uo pipefail
W=/root/autodl-tmp/p2
cd "$W/code" || exit 1
source ../config.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=$W/logs/queue_v4.log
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
  say "车道A 启动（4B 全 P²）"
  run_step 4b_mvr_pp 11000 "$PY" -u ./60_run_internvl.py --model "$IVL4" \
      --modes pp --resume
  run_step 4b_depth_pp 11000 "$PY" -u ./61_run_depth_internvl.py --model "$IVL4" \
      --modes pp --splits 3,4,5 --resume
  run_step 4b_tasks_pp 11000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL4" \
      --tasks "$TASKS" --modes pp --resume
  say "车道A 完成"
}

laneB() {
  # 2026-11-22 11:20 调整顺序：先把 2B 排前面。
  # 原因（实测）：两条车道都跑 4B 级模型时互相抢 GPU，4B 的单条耗时从 92s 涨到 139s（1.5x）。
  # 2B 是 CPU 侧瓶颈（单跑 GPU 利用率仅 43%），配 4B 正好填空转，不抢显存也不抢算力。
  # 所以关键路径（4B）必须配 2B，不能配 Qwen（Qwen 也是 4B 级，8.9GB）。
  say "车道B 启动（2B 补齐 → Qwen P²）"
  run_step 2b_tasks_tool 5000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL2" \
      --tasks "$TASKS" --modes tool --resume
  run_step 2b_tasks_std 5000 "$PY" -u ./62_run_tasks_internvl.py --model "$IVL2" \
      --tasks "$TASKS" --modes standard --resume
  # 2026-11-22 11:20 曾移除 qwen_tasks_pp：Qwen VisCorr pp 陷入退化重复（撞 8192 上限），
  # 44/77 撞顶、pred=None，旧记录已隔离为 ..._pp__badprompt.jsonl。
  # 2026-11-22 15:00 查明真因并修复：上游 icl_qwen4b_pp_viscorr.py:75 是 max_new_tokens=32768，
  # 我们一律 8192 才写不完（P² 里 100 条 correspondence，Thinking 会逐条核算）。
  # 74_run_tasks_qwen.py 已加 TASK_BUDGET，这里把它排回车道末尾。
  # 注意：它必须排在 4B 之后独占 GPU（Qwen4B 与 4B 并行会把 4B 拖慢 1.5x）。
  run_step qwen_tasks_pp 9000 "$PY" -u ./74_run_tasks_qwen.py \
      --model "Qwen3-VL-4B-Thinking" --tasks Visual_Correspondence \
      --modes pp --resume
  say "车道B 完成（Qwen VisCorr pp 暂缓，见上方注释）"
}

say "queue_v4 启动 pid=$$ mode=${1:-both} 范围=③"
case "${1:-both}" in
  A)   laneA; say "QUEUE_V4_A_DONE" ;;
  B)   laneB; say "QUEUE_V4_B_DONE" ;;
  *)   laneA & PA=$!
       laneB & PB=$!
       wait $PA; say "车道A 退出 rc=$?"
       wait $PB; say "车道B 退出 rc=$?"
       say "QUEUE_V4_ALL_DONE" ;;
esac
