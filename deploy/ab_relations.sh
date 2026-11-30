#!/usr/bin/env bash
# add_relations A/B：同 10 条、同 system prompt、同 8192 预算，只切 depth_pp 的 in_front_of 关系
#
# 基线（4点 pp 全量 119 条）：撞顶 63 条 = 53%，中位 315s/条，非撞顶 56.0%
# 判据：撞顶率是否显著下降；顺带看非撞顶准确率与耗时。
set -uo pipefail

WORK=/root/autodl-tmp/p2
PY=/root/miniconda3/bin/python
LOG=$WORK/logs/ab_relations.log
QUEUE_PAT="46_run_depth.py --model Qwen3-VL-4B-Thinking --modes pp,tool,standard"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

say "A/B 驱动已起，等待全量深度队列自然收尾"

# 1) 等队列真正退出（最长 90 分钟），避免两个 4B 同时在 24G 上抢显存
waited=0
while [ "$waited" -lt 540 ]; do
    if ! pgrep -f "$QUEUE_PAT" >/dev/null; then break; fi
    sleep 10
    waited=$((waited + 1))
done
if pgrep -f "$QUEUE_PAT" >/dev/null; then
    say "等满 90 分钟队列仍在跑，放弃 A/B（避免显存冲突）"
    exit 3
fi
say "全量深度队列已退出（等待 $((waited * 10)) 秒）"

# 2) 停守卫：深度已跑完，留着它只会每 3 分钟把空队列重启一次
for pid in $(pgrep -f "watchdog_depth.sh" 2>/dev/null); do
    [ "$pid" = "$$" ] && continue
    kill "$pid" 2>/dev/null && say "已停 watchdog pid=$pid"
done
sleep 5

# 3) 两臂各 10 条，都从 i=0 起算，跳过的未标注条目完全相同 → 天然配对
cd "$WORK/code"

$PY -u ./46_run_depth.py --model Qwen3-VL-4B-Thinking --modes pp --splits 4 \
    --limit 10 --max-new-tokens 8192 --resume --tag noRel >> "$LOG" 2>&1
say "A 臂 add_relations=False 结束（退出码 $?）"

$PY -u ./46_run_depth.py --model Qwen3-VL-4B-Thinking --modes pp --splits 4 \
    --limit 10 --max-new-tokens 8192 --add-relations --resume --tag rel >> "$LOG" 2>&1
say "B 臂 add_relations=True 结束（退出码 $?）"

say "A/B 全部结束"
