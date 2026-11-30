#!/usr/bin/env bash
# ModelScope 分片并行下载（服务端支持 Range，实测单连接仅 ~530KB/s）
# 用法: dl_par.sh <model_id> <output_file> [段数]
set -uo pipefail
MID="${1:?model_id}"
OUT="${2:?output}"
NSEG="${3:-8}"

U="https://modelscope.cn/models/${MID}/resolve/master/$(basename "$OUT")"
mkdir -p "$(dirname "$OUT")"

# 取总大小
CR=$(curl -sSL -r 0-0 -o /dev/null -D - --max-time 30 "$U" | tr -d '\r' | awk -F'/| ' '/[Cc]ontent-[Rr]ange/{for(i=1;i<=NF;i++) if($i ~ /^[0-9]+$/ ) last=$i} END{print last}')
if [ -z "${CR:-}" ]; then echo "无法获取总大小"; exit 1; fi
SIZE=$CR
echo "size=$SIZE seg=$NSEG url=$U"

CHUNK=$(( (SIZE + NSEG - 1) / NSEG ))
PIDS=()
for i in $(seq 0 $((NSEG-1))); do
  S=$(( i * CHUNK ))
  E=$(( S + CHUNK - 1 ))
  [ $E -ge $SIZE ] && E=$((SIZE-1))
  (
    for try in 1 2 3 4 5; do
      curl -sSL -r ${S}-${E} -o "${OUT}.part${i}" --max-time 3600 "$U" && break
      echo "seg$i retry$try"; sleep 2
    done
  ) &
  PIDS+=($!)
done

for p in "${PIDS[@]}"; do wait "$p"; done

# 校验大小并合并
OK=1
for i in $(seq 0 $((NSEG-1))); do
  S=$(( i * CHUNK )); E=$(( S + CHUNK - 1 ))
  [ $E -ge $SIZE ] && E=$((SIZE-1))
  want=$(( E - S + 1 ))
  got=$(stat -c%s "${OUT}.part${i}" 2>/dev/null || echo 0)
  if [ "$got" -ne "$want" ]; then echo "seg$i 大小不符 want=$want got=$got"; OK=0; fi
done

if [ "$OK" -eq 1 ]; then
  : > "$OUT"
  for i in $(seq 0 $((NSEG-1))); do cat "${OUT}.part${i}" >> "$OUT"; done
  rm -f "${OUT}".part*
  echo "MERGED $(stat -c%s "$OUT") bytes"
else
  echo "FAILED 保留 part 文件供续传"
  exit 2
fi
