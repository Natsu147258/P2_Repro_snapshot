#!/usr/bin/env bash
# 断点续传循环：每次 curl 断了就接着下，直到字节数不再增长
# 本机网络对单连接有 ~600MB 上限，必须这样拉大文件
set -uo pipefail
cd "$(dirname "$0")"
URL=$1
OUT=$2
EXPECT=${3:-0}

mkdir -p "$(dirname "$OUT")"
prev=-1
for i in $(seq 1 40); do
    cur=$(stat -c%s "$OUT" 2>/dev/null || echo 0)
    if [ "$EXPECT" -gt 0 ] && [ "$cur" -ge "$EXPECT" ]; then
        echo "完成: $cur / $EXPECT bytes"; exit 0
    fi
    if [ "$cur" = "$prev" ]; then
        echo "第 $i 轮无增长（$cur bytes），重试..."; sleep 2
    else
        echo "第 $i 轮从 $cur bytes 续传"
    fi
    prev=$cur
    curl -sL -C - --max-time 240 --retry 2 --retry-delay 2 -o "$OUT" "$URL" || true
done

cur=$(stat -c%s "$OUT" 2>/dev/null || echo 0)
if [ "$EXPECT" -gt 0 ]; then
    [ "$cur" -ge "$EXPECT" ] && { echo "完成: $cur"; exit 0; }
fi
echo "未完成: $cur bytes"; exit 1
