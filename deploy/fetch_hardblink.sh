#!/usr/bin/env bash
# 拉取 HardBLINK 官方评测集（agianbig/hardblink_eval, 372 条 = 124 x 3/4/5 点）
# 走 hf-mirror，小文件直连即可（不支持 Range，但单文件都很小）
set -u
HOST="https://hf-mirror.com/datasets/agianbig/hardblink_eval/resolve/main"
DST="${1:-/root/autodl-tmp/p2/data/hardblink}"
mkdir -p "$DST"/{data,questions,answers,images}

dl() {  # url, out
  local url="$1" out="$2"
  [ -s "$out" ] && { echo "skip $(basename "$out")"; return 0; }
  for i in 1 2 3 4 5; do
    curl -sL --retry 3 --retry-delay 2 --max-time 300 -o "$out.part" "$url" \
      && mv "$out.part" "$out" && return 0
    sleep 2
  done
  echo "FAIL $url"; return 1
}

for n in 3 4 5; do
  dl "$HOST/data/blink${n}-00000-of-00001.parquet" "$DST/data/blink${n}.parquet"
done
for n in 3 4 5; do
  dl "$HOST/questions/blink_${n}pointscenter_questions_long.jsonl" \
     "$DST/questions/blink_${n}pointscenter_questions_long.jsonl"
  dl "$HOST/answers/blink_${n}pointscenter_answers.jsonl" \
     "$DST/answers/blink_${n}pointscenter_answers.jsonl"
done

echo "--- parquet ---"
ls -l "$DST/data" | awk '{print $5, $9}'
echo "--- questions ---"
ls -l "$DST/questions" | awk '{print $5, $9}'
echo "--- 抽样两个文件头 ---"
head -c 400 "$DST/questions/blink_3pointscenter_questions_long.jsonl"; echo
head -c 200 "$DST/answers/blink_3pointscenter_answers.jsonl"; echo
