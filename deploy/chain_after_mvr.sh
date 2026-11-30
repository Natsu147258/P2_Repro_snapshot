#!/usr/bin/env bash
# 继任者：MVR 2B 跑完后自动接深度 2B（上次 GPU 空转 9 小时就是缺这一步）
set -uo pipefail
W=/root/autodl-tmp/p2
L=$W/logs/chain.log
say() { echo "[$(date +%m-%d\ %H:%M)] $*" >> "$L"; }

say "chain 启动，等待 MVR 2B 完成"
for _ in $(seq 1 300); do
  grep -q "ALL_DONE" "$W/logs/ivl2b_mpo_queue.log" 2>/dev/null && break
  sleep 60
done
if ! grep -q "ALL_DONE" "$W/logs/ivl2b_mpo_queue.log" 2>/dev/null; then
  say "等待超时（5h），chain 退出"
  exit 1
fi

say "MVR 2B 完成 → 开始深度 2B"
cd "$W/code" || exit 1
source ../config.sh
for m in pp tool standard; do
  say "深度 2B $m 开始"
  $PY -u ./61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO \
      --modes "$m" --splits 3,4,5 --resume >> "$W/logs/depth_ivl_$m.log" 2>&1
  say "深度 2B $m 结束 rc=$?"
done
say "深度 2B 全部完成（DEPTH_2B_DONE）"
