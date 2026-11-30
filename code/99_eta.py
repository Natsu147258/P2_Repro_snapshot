"""ETA 三档情景（1.5 / 1.75 / 2.0 的 4B/2B 倍率），口径见 eta_core.py。

用法：python code/99_eta.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import eta_core as E  # noqa: E402


def main() -> int:
    got = E.gather()
    res = {f: E.estimate(got, f) for f in (1.5, 1.75, 2.0)}
    print("%-22s %-9s %8s %8s %8s" % ("模型", "模式", "×1.50", "×1.75", "×2.00"))
    for model in E.MODELS:
        for mode in E.MODES:
            print("%-22s %-9s %8.1f %8.1f %8.1f"
                  % (model, mode, res[1.5][1][(model, mode)],
                     res[1.75][1][(model, mode)], res[2.0][1][(model, mode)]))
    print("-" * 62)
    for f in (1.5, 1.75, 2.0):
        print("总剩余 ×%.2f = %.1f h = %.1f 天" % (f, res[f][0], res[f][0] / 24))
    print("\n最贵的 8 格（×1.75 口径）：")
    det = res[1.75][2]
    for (model, mode, item), (per, src, remain) in sorted(
            det.items(), key=lambda kv: -kv[1][0] * kv[1][2])[:8]:
        print("  %-22s %-8s %-22s %5.0fs×%3d = %5.1fh   %s"
              % (model, mode, item, per, remain, per * remain / 3600, src))
    return 0


if __name__ == "__main__":
    sys.exit(main())
