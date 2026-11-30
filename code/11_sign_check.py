"""阶段2 的验收关：确定光流符号约定。

上游代码写的是  motion = "left" if mean(u) < 0 else "right"
但从物理上看：相机向右移动 → 场景点在图像中向左移动 → mean(u) < 0。
两者差一个负号，必须用 GT 实测确认，不能猜。

本脚本对两种约定分别算与 GT 的一致率，谁高用谁，结论写进
docs/sign_convention.md。

用法：python 11_sign_check.py
"""
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATS = ROOT / "data" / "derived" / "flow_stats.csv"
OUT = ROOT / "docs" / "sign_convention.md"

# BLINK Multi-view Reasoning 的 choices = ['left', 'right']，所以 (A)=left (B)=right
GT_MAP = {"A": "left", "B": "right"}


def main() -> int:
    if not STATS.exists():
        print(f"缺少 {STATS}，先跑 10_flow_raft.py")
        return 1

    rows = [r for r in csv.DictReader(open(STATS, encoding="utf-8"))
            if r.get("status") == "ok" and r.get("mean_u")]
    if not rows:
        print("flow_stats.csv 里没有成功样本")
        return 1

    agree_upstream = agree_inverted = 0
    detail = []
    for r in rows:
        gt = GT_MAP.get(r["answer"].strip("()"), None)
        if gt is None:
            continue
        mu = float(r["mean_u"])
        up = "left" if mu < 0 else "right"          # 上游写法
        inv = "right" if mu < 0 else "left"         # 取反
        agree_upstream += (up == gt)
        agree_inverted += (inv == gt)
        detail.append((r["idx"], r["answer"], mu, gt, up, inv))

    n = len(detail)
    print(f"样本数 n={n}")
    print(f"上游约定  left if mean_u<0 : {agree_upstream}/{n} = {agree_upstream/n:.1%}")
    print(f"取反约定  right if mean_u<0: {agree_inverted}/{n} = {agree_inverted/n:.1%}")

    winner = ("upstream" if agree_upstream >= agree_inverted else "inverted")
    print(f"\n=> 应采用：{winner}")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("# 光流符号约定（实测结论）\n\n")
        f.write("判定方法：把整图 `mean(u)` 的符号映射成相机运动方向，"
                "与 BLINK MVR 的 GT（(A)=left / (B)=right）比对一致率。\n\n")
        f.write("| 约定 | 规则 | 与 GT 一致率 |\n|---|---|---|\n")
        f.write(f"| 上游写法 | `left if mean_u < 0 else right` | "
                f"{agree_upstream}/{n} = {agree_upstream/n:.1%} |\n")
        f.write(f"| 取反 | `right if mean_u < 0 else left` | "
                f"{agree_inverted}/{n} = {agree_inverted/n:.1%} |\n\n")
        f.write(f"**结论：采用 `{winner}`**\n\n")
        f.write("## 逐条明细\n\n| idx | GT | mean_u | GT 方向 | 上游映射 | 取反映射 |\n"
                "|---|---|---|---|---|---|\n")
        for idx, ans, mu, gt, up, inv in detail:
            f.write(f"| {idx} | {ans} | {mu:+.4f} | {gt} | {up} | {inv} |\n")
    print(f"written -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
