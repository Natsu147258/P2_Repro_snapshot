#!/usr/bin/env bash
# 下载 InternVL3.5-4B-MPO（ModelScope，两片权重走 8 段并行）
set -uo pipefail
cd /root/autodl-tmp/p2 || exit 1
source ./config.sh

MID=OpenGVLab/InternVL3_5-4B-MPO
D=data/models/ivl/models/OpenGVLab--InternVL3_5-4B-MPO/snapshots/master
mkdir -p "$D"

echo "[$(date +%H:%M:%S)] 下小文件（config/tokenizer）"
$PY - <<'PY'
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download(
    "OpenGVLab/InternVL3_5-4B-MPO",
    local_dir="/root/autodl-tmp/p2/data/models/ivl/models/OpenGVLab--InternVL3_5-4B-MPO/snapshots/master",
    ignore_file_pattern=["*.safetensors", "*.md"],
)
print("SMALL_DONE")
PY

for i in 1 2; do
  f="model-0000${i}-of-00002.safetensors"
  [ -f "$D/$f" ] && [ "$(stat -c%s "$D/$f")" -gt 1000000 ] && { echo "跳过 $f（已存在）"; continue; }
  echo "[$(date +%H:%M:%S)] 拉 $f"
  ./dl_par.sh "$MID" "$D/$f" 8
done

echo "[$(date +%H:%M:%S)] ALL_DONE"
du -sh "$D"
