#!/usr/bin/env bash
# InternVL3.5-2B-MPO MVR 三模式队列（pp → tool → standard），逐模式 resume
# 注意：上游 icl_internvl3_blink.py 指定的是 -MPO 版，普通版无 MPO 微调，P² 明显偏低
set -uo pipefail
W=/root/autodl-tmp/p2
cd "$W" || exit 1
source ./config.sh
cd code || exit 1
M=OpenGVLab/InternVL3_5-2B-MPO
for mode in pp tool standard; do
  echo "[$(date +%m-%d\ %H:%M)] === $M $mode 开始 ===" >> "$W/logs/ivl2b_mpo_queue.log"
  $PY -u ./60_run_internvl.py --model "$M" --modes "$mode" --resume \
      >> "$W/logs/ivl2b_mpo_$mode.log" 2>&1
  rc=$?
  echo "[$(date +%m-%d\ %H:%M)] === $mode 结束 rc=$rc ===" >> "$W/logs/ivl2b_mpo_queue.log"
done
echo "[$(date +%m-%d\ %H:%M)] ALL_DONE" >> "$W/logs/ivl2b_mpo_queue.log"
