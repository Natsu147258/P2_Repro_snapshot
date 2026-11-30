#!/usr/bin/env bash
# 里程碑快照：2B 的 18 格（六任务 × 三模式）一跑完，立刻出一版 Table 1 对照表，
# 不必等 4B 那 22.8h 的四任务。用户口径是"跟论文差不多就行"，那一行齐了就有第一份可用结果。
set -uo pipefail
W=/root/autodl-tmp/p2
L=$W/logs/queue_v4.log
QL=$W/logs/milestone.log
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$QL"; }

exec 8>/tmp/milestone.lock
flock -n 8 || { echo "已有快照进程，退出"; exit 0; }
say "守候启动：等 2B 18 格全齐"

waited=0
while [ "$waited" -lt 960 ]; do            # 最多等 16h
  if grep -q "2b_tasks_std rc=0" "$L" 2>/dev/null || grep -q "车道B 完成" "$L" 2>/dev/null; then
    say "检测到 2B standard 结束（已等 $((waited/60))h）"
    break
  fi
  sleep 60
  waited=$((waited+1))
done

cd "$W" || exit 1
source ./config.sh
cd "$W/code" || exit 1
mkdir -p "$W/docs"
"$PY" ./110_table1.py > "$W/docs/table1_2b_done.md" 2>&1
say "已写 docs/table1_2b_done.md"
tail -5 "$QL"
