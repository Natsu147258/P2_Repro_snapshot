#!/usr/bin/env bash
# 守护进程：每 5 分钟检查队列是否还活着，死了就重启。
# 5 天无人值守，靠这个兜住意外退出（OOM、进程被杀、脚本异常）。
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

LOG=$WORK/logs/watchdog.log

while true; do
    # pgrep 不会匹配自身，队列脚本的 cmdline 是 "bash ./queue_mvr.sh"
    if ! pgrep -f 'queue_mvr\.sh' > /dev/null 2>&1; then
        echo "[$(date +%m-%d\ %H:%M:%S)] 队列不在，重启" >> "$LOG"
        ( cd "$WORK" && setsid nohup bash ./queue_mvr.sh > /dev/null 2>&1 < /dev/null & )
    else
        echo "[$(date +%m-%d\ %H:%M:%S)] ok" >> "$LOG"
    fi
    sleep 300
done
