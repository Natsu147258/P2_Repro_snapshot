#!/usr/bin/env bash
# 双 4B 显存/吞吐探针：两个进程各领 split，互不重叠。
W=/root/autodl-tmp/p2
cd "$W/code" || exit 1
source ../config.sh
A="3,4"; B="5"; TAG=d4bprobe
( setsid nohup "$PY" -u ./61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
    --modes pp --splits "$A" --resume >> "$W/logs/${TAG}_A.log" 2>&1 & )
sleep 3
( setsid nohup "$PY" -u ./61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-4B-MPO \
    --modes pp --splits "$B" --resume >> "$W/logs/${TAG}_B.log" 2>&1 & )
sleep 25
ps -eo pid,etime,cmd --no-headers | grep 61_run | grep -v grep | cut -c1-90
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
