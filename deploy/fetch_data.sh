#!/usr/bin/env bash
# 从 hf-mirror 直接拉 BLINK 六个子任务的 val parquet（比本地上传快得多）
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

LOG=$WORK/logs/data.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
DIR=$DATA/parquet
mkdir -p "$DIR"

BASE=https://hf-mirror.com/datasets/BLINK-Benchmark/BLINK/resolve/main
for s in Multi-view_Reasoning Relative_Depth Visual_Correspondence \
         Jigsaw Semantic_Correspondence Object_Localization; do
    f="$DIR/${s}_val.parquet"
    if [ -s "$f" ]; then say "已存在 $s"; continue; fi
    say "下载 $s ..."
    curl -L --retry 3 --retry-delay 2 --max-time 600 -sS -o "$f" "$BASE/${s}/val-00000-of-00001.parquet"
    printf '  %-28s %6.1f MB\n' "$s" "$(echo "scale=1; $(stat -c%s "$f")/1048576" | bc)"
done

say "=== 校验 ==="
$PY - "$DIR" <<'PY' | tee -a "$LOG"
import sys, glob, os, pandas as pd
d = sys.argv[1]
tot = 0
for f in sorted(glob.glob(os.path.join(d, "*_val.parquet"))):
    n = len(pd.read_parquet(f))
    tot += n
    print(f"  {os.path.basename(f):40s} {n:4d} 条")
print(f"合计 {tot} 条（应为 840）")
PY
