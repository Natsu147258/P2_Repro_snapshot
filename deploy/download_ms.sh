#!/usr/bin/env bash
# 从 ModelScope 拉模型（国内 4.5MB/s，比 hf-mirror 快 3 倍）
# 用法: ./download_ms.sh Qwen/Qwen3-VL-4B-Instruct Qwen3-VL-4B-Instruct
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

REPO=${1:?需要 model id}
NAME=${2:?需要本地目录名}
DST=$MODELS/$NAME
LOG=$WORK/logs/dl_${NAME}.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

mkdir -p "$DST"
say "拉取文件列表: $REPO"
$PY - "$REPO" > /tmp/filelist_$NAME.txt <<'PY'
import json, sys, urllib.request
repo = sys.argv[1]
url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true"
d = json.load(urllib.request.urlopen(url, timeout=30))
skip = (".md", ".gitattributes", ".pth", ".onnx", ".gguf", ".msgpack")
for f in d["Data"]["Files"]:
    if f["Type"] != "blob":
        continue
    p = f["Path"]
    if p.startswith(".") or p.endswith(skip):
        continue
    print(f'{p}\t{f["Size"]}')
PY

TOTAL=$(awk -F'\t' '{s+=$2} END{printf "%.1f", s/1073741824}' /tmp/filelist_$NAME.txt)
say "需下载 $(( $(wc -l < /tmp/filelist_$NAME.txt) )) 个文件，共 ${TOTAL} GB"

while IFS=$'\t' read -r path size; do
    out="$DST/$path"
    mkdir -p "$(dirname "$out")"
    if [ -f "$out" ] && [ "$(stat -c%s "$out")" = "$size" ]; then
        say "跳过 $path（已完整）"; continue
    fi
    say "下载 $path ($(( size/1048576 )) MB)"
    curl -sL -C - --retry 5 --retry-delay 3 --max-time 1800 \
         -o "$out" \
         "https://modelscope.cn/models/${REPO}/resolve/master/${path}" \
         && say "  ok $(du -h "$out" | cut -f1)" \
         || say "  FAIL $path"
done < /tmp/filelist_$NAME.txt

touch "$DST/.done"
say "=== 完成 ==="
du -sh "$DST" | tee -a "$LOG"
