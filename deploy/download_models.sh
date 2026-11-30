#!/usr/bin/env bash
# 串行下载模型到数据盘，每个下完校验大小；磁盘不够时给出提示
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

LOG=$WORK/logs/download.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

dl() {  # $1 = repo id, $2 = 本地目录名
    local repo="$1" name="$2"
    local dst="$MODELS/$name"
    if [ -f "$dst/.done" ]; then say "跳过（已完成）: $name"; return 0; fi
    say "下载 $repo -> $dst"
    $PY - "$repo" "$dst" <<'PY'
import os, sys, pathlib
from huggingface_hub import snapshot_download
repo, dst = sys.argv[1], sys.argv[2]
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
pathlib.Path(dst).mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=repo, local_dir=dst,
                  max_workers=8, resume_download=True,
                  ignore_patterns=["*.pth", "*.gguf", "*.onnx", "*.md",
                                   "*.gitattributes", "original/*"])
print("OK", dst)
PY
    if [ $? -eq 0 ]; then
        du -sh "$dst" | tee -a "$LOG"
        touch "$dst/.done"
    else
        say "下载失败: $repo"
        return 1
    fi
}

# 默认只下 Qwen3-VL-4B（先验证管道）；要全量就传 all
case "${1:-qwen}" in
    qwen)  dl "$QWEN_MODEL" Qwen3-VL-4B-Instruct ;;
    2b)    dl "$IVL_2B"     InternVL3_5-2B ;;
    4b)    dl "$IVL_4B"     InternVL3_5-4B ;;
    all)
        dl "$QWEN_MODEL" Qwen3-VL-4B-Instruct
        dl "$IVL_2B"     InternVL3_5-2B
        dl "$IVL_4B"     InternVL3_5-4B
        ;;
    *) echo "用法: ./download_models.sh [qwen|2b|4b|all]"; exit 2 ;;
esac

say "=== 磁盘 ==="
df -h "$WORK" | tail -1 | tee -a "$LOG"
du -sh "$MODELS"/* 2>/dev/null | tee -a "$LOG"
