# -*- coding: utf-8 -*-
"""从 Visual Sketchpad 的最终回复里抽选项字母（A–E）。

为什么单独成模块
----------------
`131_vs_run.py`（跑批时判分）与 `145_rescore_vs.py`（事后重算）曾经各抄一份
`extract_choice`，结果同一个 bug 修了两次、还漏了第三次。统一到这里，两边 import。

踩过的两个坑
------------
1. **危险 fallback**：旧版在模式全落空时取"全文最后一个大写字母"。模型答
   `ANSWER: **Point A** is closest ... A=(207,207), B=..., C=(193,184)`
   时抓到坐标里的 C，正确被判错。
2. **宽松的 ANSWER 标记**：`ANSWER\\s*:?` 里冒号可选，于是正文里的
   "this answer is uncertain" 也算标记。取到最后一个标记后只剩下
   "is uncertain. TERMINATE"，抽不到字母 → 判 None → 算错。
   （2026-11-23 在 4 点 VS+P² 上实测到 2/119 条，直接少 1.7pp。）

现在的要求
----------
* 标记必须带冒号：`ANSWER:` / `Answer：`。
* 只在标记后 120 字符内找，且先去掉 markdown 的 `* _ ` 反引号。
* 字母必须**大写**匹配（不加 re.I），避免把英文冠词 "a" 当选项。
"""
from __future__ import annotations

import re

_MARK = re.compile(r"\bANSWER\b\s*[:：]", re.I)
_MD = re.compile(r"[*_`]+")

# 标记后片段内的匹配优先级
_PATTERNS = (
    re.compile(r"\(([A-E])\)"),
    re.compile(r"\bPoint\s+([A-E])\b"),
    re.compile(r"^\s*([A-E])\b"),
    re.compile(r"\b([A-E])\b"),
)


def extract_choice(text: str):
    """返回 'A'–'E' 或 None。"""
    if not text:
        return None
    clean = _MD.sub("", text)

    marks = list(_MARK.finditer(clean))
    if marks:
        seg = clean[marks[-1].end(): marks[-1].end() + 120]
        for pat in _PATTERNS:
            m = pat.search(seg)
            if m:
                return m.group(1)

    # 没有 ANSWER 标记时，只在结尾的常见句式里找（不做全文乱抓）
    tail = clean[-800:]
    for pat in (r"answer\s+is\s*\(?([A-E])\)?", r"choose\s*\(?([A-E])\)?",
                r"^\s*\(?([A-E])\)?\s*$"):
        found = re.findall(pat, tail, flags=re.M)
        if found:
            return found[-1].upper()
    return None


def gold_choice(ans: str):
    """'(A)' / 'A' / ' (C) ' -> 'A' / 'A' / 'C'。"""
    if not ans:
        return None
    m = re.search(r"([A-E])", str(ans).upper())
    return m.group(1) if m else None


def last_assistant_text(trace) -> str:
    for m in reversed(trace):
        if isinstance(m, dict) and m.get("role") == "assistant":
            c = m.get("content")
            if isinstance(c, str):
                return c
            return "\n".join(p.get("text") or "" for p in (c or [])
                             if isinstance(p, dict) and p.get("type") == "text")
    return ""
