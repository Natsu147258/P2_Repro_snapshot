#!/usr/bin/env bash
# 冒烟：10 条样本跑通 光流 -> P² -> 三模式，并报告单条耗时。
# 目的：开机 10 分钟内判断这张卡能不能用、要跑多久。
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh
[ -f "$WORK/.env" ] && source "$WORK/.env" || export USE_FLASH_ATTN=0

LOG=$WORK/logs/smoke.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "=== 0) 硬件 ==="
nvidia-smi --query-gpu=name,memory.total,power.limit,temperature.gpu \
           --format=csv,noheader | tee -a "$LOG"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())" | tee -a "$LOG"

say "=== 1) 光流（10 条，全分辨率）==="
cd "$WORK/code"
$PY -u 10_flow_raft.py --limit 10 --device cuda --max-dim 0 2>&1 | tail -5 | tee -a "$LOG"

say "=== 2) 冒烟：Qwen3-VL-4B 三模式 × 5 条 ==="
$PY -u 20_run_mvr.py --model Qwen3-VL-4B-Instruct \
    --limit 5 --modes standard pp --max-new-tokens 2048 2>&1 | tail -25 | tee -a "$LOG"

say "=== 3) 结论 ==="
$PY - <<'PY' | tee -a "$LOG"
import json, pathlib, statistics
p = pathlib.Path("results")
f = list(p.glob("mvr_*_pp.jsonl"))
if not f:
    print("没有 pp 结果，冒烟失败"); raise SystemExit
rows = [json.loads(l) for l in f[0].read_text(encoding="utf-8").splitlines() if l.strip()]
secs = [r["sec"] for r in rows]
med = statistics.median(secs)
print(f"单条中位耗时 {med:.1f}s")
n_total = 840 * 3 * 3   # 6任务 × 3模式 × 3模型（按 840 条/模型/模式）
print(f"全量约 {n_total} 次推理；按此速度 ≈ {n_total*med/3600:.1f} 小时（单卡 batch1）")
if med > 25:
    print("⚠️ 超过 25s/条：卡可能被限功耗或有其他问题，建议换机器")
elif med < 8:
    print("✅ 速度正常偏好，可放心跑全量")
else:
    print("✅ 速度在预期范围（13-18s 为佳），可以开跑")
PY
