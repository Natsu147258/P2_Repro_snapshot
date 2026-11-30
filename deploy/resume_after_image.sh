#!/usr/bin/env bash
# 换镜像后一键恢复：只装 Python 依赖（torch 由镜像自带），然后跑冒烟
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

LOG=$WORK/logs/resume.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "=== 0) 现状 ==="
$PY -V | tee -a "$LOG"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available())" 2>&1 | tail -3 | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG"
du -sh "$MODELS"/* 2>/dev/null | tee -a "$LOG"

say "=== 1) 装 Python 依赖（清华源）==="
$PIP install --no-cache-dir --timeout 60 --retries 8 --progress-bar off \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "transformers==4.57.3" "datasets==4.2.0" "accelerate==1.10.1" \
    pillow opencv-python "numpy<2.3" tqdm jsonlines kornia bitsandbytes \
    pandas pyarrow sentencepiece protobuf einops timm 2>&1 | tail -4 | tee -a "$LOG"

say "=== 2) 验证 ==="
$PY - <<'PY' | tee -a "$LOG"
import torch, transformers
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
print("Qwen3VL import OK")
PY

say "=== 3) 冒烟 ==="
bash ./smoke.sh 2>&1 | tail -30 | tee -a "$LOG"
