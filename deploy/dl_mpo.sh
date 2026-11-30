#!/bin/bash
# 下载 InternVL3.5 MPO 版（上游 icl_internvl3_blink.py 指定的正是 -MPO）
set -u
cd /root/autodl-tmp/p2
source ./config.sh

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0

for TAG in "$@"; do
  case "$TAG" in
    ivl2b) REPO=OpenGVLab/InternVL3_5-2B-MPO; DIR=OpenGVLab--InternVL3_5-2B-MPO ;;
    ivl4b) REPO=OpenGVLab/InternVL3_5-4B-MPO; DIR=OpenGVLab--InternVL3_5-4B-MPO ;;
    *) echo "unknown $TAG"; continue ;;
  esac
  DST="data/models/ivl/models/$DIR/snapshots/master"
  mkdir -p "$DST"
  echo "=== [$(date +%H:%M:%S)] $REPO -> $DST"
  $PY - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download("$REPO", local_dir="$DST",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.py"],
                      max_workers=4)
print("DONE", "$REPO", p, flush=True)
PY
  echo "=== [$(date +%H:%M:%S)] $REPO exit=$?"
done
echo "ALL_DONE"
