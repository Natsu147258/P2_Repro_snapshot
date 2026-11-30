# -*- coding: utf-8 -*-
"""重算 VS 轨迹的答案抽取与对错（不重跑、不花 API）。

为什么需要
----------
`131_vs_run.py` 原来的 `extract_choice` 有个致命缺陷：所有模式都没命中时，
fallback 用 `re.findall(r"\b([A-E])\b", tail)[-1]` 取**最后一个**大写字母。
而模型的标准回答是

    ANSWER: **Point A** is closest to the camera. The approximate point coordinates
    are A = (207, 207), B = (225, 116), and C = (193, 184). TERMINATE

模式里 `Answer:\\s*\\(?([A-E])\\)?` 要求冒号后紧跟字母，这里跟的是 `**Point`，
于是全线落空，fallback 抓到坐标里的 **C** —— 正确答案被判成 C。

实测：val_HardBLINK3_0 的推理完全正确（A:65 / B:33 / C:52 → A 最近），却被判错。

新逻辑
------
优先在最后一个 `ANSWER:` 之后的**片段内**找，而不是在全文里找：
    1. `(X)`            → 严格选项格式
    2. `Point X`        → 模型常用措辞
    3. 独立 `X`         → 兜底
只有 ANSWER 段什么都没找到时才退回旧模式，且**不再**做"取最后一个字母"这种危险兜底。

只读 output.json，可与正在运行的 runner 共存（不写它们的 jsonl）。
默认 --dry-run 只打印对比；加 --write 才把 pred/correct 覆盖写回 tokens jsonl（先备份）。

用法
----
    ./venv/Scripts/python.exe code/145_rescore_vs.py                     # 只看对比
    ./venv/Scripts/python.exe code/145_rescore_vs.py --write             # 写回
    ./venv/Scripts/python.exe code/145_rescore_vs.py --dirs results/fig7_vs_h3 results/fig7_vs_h3p2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

# 判分逻辑统一到 choice_parse（见该模块顶部记录的两次踩坑）
from choice_parse import extract_choice, gold_choice, last_assistant_text  # noqa: E402


def iter_runs(dirs):
    for d in dirs:
        d = pathlib.Path(d)
        if not d.is_absolute():
            d = ROOT / d
        for tok in d.glob("tokens_*.jsonl"):
            yield d, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=[
        "results/fig7_vs_h3", "results/fig7_vs_h3p2", "results/fig7_vs",
        "results/fig7_vs_h3p2_probe"])
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    for d, tok in iter_runs(args.dirs):
        rows = [json.loads(l) for l in tok.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            continue
        task = rows[0].get("task")
        out_root = d / task
        changed = 0
        old_ok = new_ok = n = 0
        for r in rows:
            if not r.get("ok"):
                continue
            n += 1
            old_ok += bool(r.get("correct"))
            op = out_root / r["sample"] / "output.json"
            if not op.exists():
                new_ok += bool(r.get("correct"))
                continue
            trace = json.loads(op.read_text(encoding="utf-8"))
            if isinstance(trace, dict):
                new_ok += bool(r.get("correct"))
                continue
            pred = extract_choice(last_assistant_text(trace))
            gold = gold_choice(r.get("gold"))
            newc = bool(pred and gold and pred == gold)
            new_ok += newc
            if pred != r.get("pred") or newc != r.get("correct"):
                changed += 1
                if changed <= 8:
                    print("  %s: pred %s→%s  correct %s→%s"
                          % (r["sample"], r.get("pred"), pred,
                             r.get("correct"), newc))
            if args.write:
                r["pred"], r["correct"] = pred, newc
        print("%-28s n=%3d  acc %5.1f%% → %5.1f%%  改动 %d 条"
              % (tok.relative_to(ROOT), n,
                 100.0 * old_ok / n if n else 0, 100.0 * new_ok / n if n else 0, changed))
        if args.write and changed:
            bak = tok.with_suffix(".jsonl.bak")
            if not bak.exists():
                shutil.copy2(tok, bak)
            with open(tok, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print("    → 已写回（备份 %s）" % bak.name)


if __name__ == "__main__":
    main()
