#!/usr/bin/env bash
# 环境安装：torch(cu121) + 其余依赖 + flash-attn
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

LOG=$WORK/logs/setup.log
: > "$LOG"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "python: $($PY -V 2>&1)"

# 1) torch（从 pytorch 官方源，实测可达）
say "安装 torch $TORCH_VER+cu121 ..."
$PIP install -q --no-cache-dir --index-url "$TORCH_INDEX" \
     "torch==${TORCH_VER}" "torchvision==${TV_VER}" 2>&1 | tail -5 | tee -a "$LOG"

# 2) 其余依赖（清华源）
say "安装 transformers 等 ..."
$PIP install -q --no-cache-dir -i "$PIP_INDEX" \
     "transformers==4.57.3" "datasets==4.2.0" "accelerate==1.10.1" \
     "pillow" "opencv-python" "numpy<2.3" "tqdm" "jsonlines" \
     "kornia" "bitsandbytes" "pandas" "pyarrow" "sentencepiece" \
     "protobuf" "einops" "timm" 2>&1 | tail -5 | tee -a "$LOG"

# 3) flash-attn（能装则装；装不上退回 SDPA，不影响正确性）
say "尝试安装 flash-attn ..."
if $PIP install -q --no-cache-dir -i "$PIP_INDEX" flash-attn==2.7.4.post1 \
        --no-build-isolation 2>&1 | tail -3 | tee -a "$LOG"; then
    say "flash-attn OK"
    echo "export USE_FLASH_ATTN=1" >> "$WORK/.env"
else
    say "flash-attn 安装失败 -> 使用 SDPA（结果等价，仅慢一些）"
    echo "export USE_FLASH_ATTN=0" >> "$WORK/.env"
fi

# 4) 自检
say "=== 自检 ==="
$PY - <<'PY' | tee -a "$LOG"
import torch, sys
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu {p.name} {p.total_memory/2**30:.1f}GB sm_{p.major}{p.minor}")
import transformers, datasets
print("transformers", transformers.__version__, "| datasets", datasets.__version__)
try:
    from transformers import Qwen3VLForConditionalGeneration
    print("Qwen3VL class: OK")
except Exception as e:
    print("Qwen3VL class: MISSING ->", e)
try:
    import flash_attn; print("flash_attn", flash_attn.__version__)
except Exception:
    print("flash_attn: not installed (fallback to SDPA)")
PY

say "setup 完成"
