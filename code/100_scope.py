"""按"论文结论够用"给不同取舍方案定价。

数据来源：eta_core（云机实测均 sec/条，缺实测时走代理链）。
输出：每个方案剩余条数、单进程机时、双车道折算墙钟。
"""
import sys

import eta_core as E

PLANS = {
    "① 全量（当前）": lambda m, i, md: True,
    "② 论文够用：P² 全跑 + 2B 全跑 + 4B 的 Standard(MVR/Depth)":
        lambda m, i, md: md == "pp" or m == E.PAPER2B
        or (md == "standard" and E.KIND[i] in ("mvr", "depth")),
    "③ P² 全跑 + 2B 全跑":
        lambda m, i, md: md == "pp" or m == E.PAPER2B,
    "④ 只跑 MVR/Depth（全模型全模式）":
        lambda m, i, md: E.KIND[i] in ("mvr", "depth"),
    "⑤ 只跑 P²（全模型全任务）":
        lambda m, i, md: md == "pp",
}


def main() -> int:
    got = E.gather()
    rows = []
    for m in E.MODELS:
        for md in E.MODES:
            for i in E.ITEMS:
                done = got.get((m, i, md), (0, None))[0]
                left = max(E.NEED[i] - done, 0)
                if left:
                    sec = E.per_record(got, m, i, md)[0]
                    rows.append((m, md, i, left, sec))
    print("剩余总量 %d 条，单进程 %.1fh" % (sum(r[3] for r in rows),
                                        sum(r[3] * r[4] for r in rows) / 3600))

    for name, pred in PLANS.items():
        sel = [r for r in rows if pred(r[0], r[2], r[1])]
        n = sum(r[3] for r in sel)
        h = sum(r[3] * r[4] for r in sel) / 3600
        # 双车道：关键路径 = max(两车道负载)；近似取 总/1.9，且不低于最大单块
        wall = h / 1.9
        print("%-46s %5d 条  %6.1fh  → 双车道 %5.1fh" % (name, n, h, wall))

    print("\n④/⑤ 未覆盖的格子（会空着，需在报告里标注）：")
    for m in E.MODELS:
        miss = []
        for md in E.MODES:
            for i in E.ITEMS:
                done = got.get((m, i, md), (0, None))[0]
                if done < E.NEED[i] and not PLANS["② 论文够用：P² 全跑 + 2B 全跑 + 4B 的 Standard(MVR/Depth)"](m, i, md):
                    miss.append("%s/%s" % (md, i))
        if miss:
            print("  %-22s %d 格: %s" % (m, len(miss), ", ".join(miss[:10])
                                        + (" …" if len(miss) > 10 else "")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
