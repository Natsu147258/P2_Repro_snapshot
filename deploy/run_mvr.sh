#!/usr/bin/env bash
# MVR 全量：Qwen3-VL-4B × 三模式 × 133 条
# 支持断点续跑：已存在的 results/*.jsonl 会跳过（20_run_mvr.py 内部不做增量，
# 这里按"结果文件已存在且行数达标"判断）
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh
[ -f "$WORK/.env" ] && source "$WORK/.env" || export USE_FLASH_ATTN=0

LOG=$WORK/logs/run_mvr.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

MODEL=${1:-Qwen3-VL-4B-Instruct}
LIMIT=${2:-0}          # 0 = 全量
cd "$WORK/code"

say "=== 光流（全量 133 条，先确保 npy 齐全）==="
$PY -u 10_flow_raft.py --device cuda --max-dim 0 --resume 2>&1 | tail -3 | tee -a "$LOG"

say "=== 符号校验 ==="
$PY -u 11_sign_check.py 2>&1 | tail -6 | tee -a "$LOG"

for mode in standard tool pp; do
    out="$WORK/results/mvr_${MODEL}_${mode}.jsonl"
    if [ -f "$out" ] && [ "$(wc -l < "$out")" -ge "$( $PY -c "
import pandas as pd,glob
f=glob.glob('$DATA/parquet/Multi-view_Reasoning_val.parquet')[0]
print(len(pd.read_parquet(f)))")" ] && [ "$LIMIT" = "0" ]; then
        say "跳过（已完成）: $mode"
        continue
    fi
    say "=== 跑 $mode ==="
    $PY -u 20_run_mvr.py --model "$MODEL" --modes "$mode" \
        --limit "$LIMIT" --max-new-tokens 4096 2>&1 | tail -6 | tee -a "$LOG"
done

say "=== 汇总 ==="
$PY - "$WORK/results" "$MODEL" <<'PY' | tee -a "$LOG"
import json, sys, pathlib
d, model = pathlib.Path(sys.argv[1]), sys.argv[2]
print(f"{'模式':10s} {'准确率':>8s} {'正确/总数':>12s} {'中位耗时':>10s} {'平均token':>10s}")
for m in ("standard", "tool", "pp"):
    f = d / f"mvr_{model}_{m}.jsonl"
    if not f.exists():
        print(f"{m:10s} {'—':>8s}"); continue
    rows = [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(rows); c = sum(r["correct"] for r in rows)
    secs = sorted(r["sec"] for r in rows); med = secs[len(secs)//2] if secs else 0
    tok = sum(r["n_out_tokens"] for r in rows)/max(n,1)
    print(f"{m:10s} {c/max(n,1):8.2%} {c:5d}/{n:<6d} {med:9.1f}s {tok:10.0f}")
print("\n论文对照（Qwen3VL-4B）：Standard 45.90 / Raw Tool 67.66 / P² 93.98")
PY
