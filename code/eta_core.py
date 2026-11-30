"""剩余机时精算核心（被 97_progress.py 与 99_eta.py 共用）。

口径（已用数据验证）：结果文件里每条的 `sec` 就是真实墙钟/条
—— 文件 ctime→mtime 的跨度 ≈ sum(sec)，说明它已包含图像加载/切图/vision encoder。
所以不必再加"开销系数"，直接 Σ(剩余条数 × 均 sec) 就是机时。

4B 与 2B 的 tool/standard 尚无实测，走代理链（每级都标明来源）：
  1. 同 (模型, 任务, 模式) 实测且 n>=10        → 直接用
  2. 同 (任务, 模式) 的 2B 实测 × FACTOR       → 4B 用 1.75，Qwen 用 1.75
  3. 同 (模型, 任务) 的 pp 实测 × 模式倍率
  4. 同 (任务) 别的模型的 pp × 模式倍率 × 模型倍率
  5. 兜底 40s × 模式倍率
"""
import json
import os
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent

PAPER2B = "InternVL3_5-2B-MPO"
IVL4B = "InternVL3_5-4B-MPO"
QWEN = "Qwen3-VL-4B-Thinking"
MODELS = [PAPER2B, IVL4B, QWEN]
MODES = ["pp", "tool", "standard"]
NEED = {"mvr": 133, "d3": 115, "d4": 119, "d5": 112, "Jigsaw": 150,
        "Object_Localization": 122, "Semantic_Correspondence": 139,
        "Visual_Correspondence": 172}
ITEMS = ["mvr", "d3", "d4", "d5", "Jigsaw", "Object_Localization",
         "Semantic_Correspondence", "Visual_Correspondence"]
FACTOR = 1.75
# 模式相对 pp 的倍率
#  · mvr / depth：两种模型都实测过三模式，用实测倍率
#  · task：实测 2B tool 远快于 pp（Jigsaw 6.1s vs 19.2s，ObjLoc 15.6s vs 22.7s），
#    与 mvr 的"tool 更慢"完全相反，所以任务单独一套表（standard 待实测，暂按 depth 的 ~1.4）
MODE_F = {PAPER2B: {"pp": 1.0, "tool": 1.80, "standard": 2.17},
          IVL4B: {"pp": 1.0, "tool": 1.80, "standard": 2.17},
          QWEN: {"pp": 1.0, "tool": 1.66, "standard": 1.13}}
TASK_MODE_F = {"pp": 1.0, "tool": 0.55, "standard": 1.40}
KIND = {"mvr": "mvr", "d3": "depth", "d4": "depth", "d5": "depth",
        "Jigsaw": "task", "Object_Localization": "task",
        "Semantic_Correspondence": "task", "Visual_Correspondence": "task"}


def mode_factor(model, item, mode):
    if KIND.get(item) == "task":
        return TASK_MODE_F[mode]
    return MODE_F[model][mode]


# ── 范围（2026-11-21 23:45 用户决定："跟论文差不多就行，不要求全跑完"）──
# ③ = P²(pp) 六任务全跑 + 2B 全部补齐；砍 4B 的 tool/standard、Qwen 四任务的 tool/standard
# 砍掉的格子随时可补跑（--resume），不删除任何已有结果。
def in_scope(model, mode) -> bool:
    return mode == "pp" or model == PAPER2B


def load_env() -> None:
    f = ROOT / ".p2_env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def parse_name(name: str):
    if "__" in name:
        return None
    m = re.match(r"^mvr_(.+?)_(pp|tool|standard)\.jsonl$", name)
    if m:
        return m.group(1), "mvr", m.group(2)
    m = re.match(r"^depth_(.+?)_(\d)p_(pp|tool|standard)\.jsonl$", name)
    if m:
        return m.group(1), "d%s" % m.group(2), m.group(3)
    m = re.match(r"^task_(Jigsaw|Object_Localization|Semantic_Correspondence|"
                 r"Visual_Correspondence)_(.+?)_(pp|tool|standard)\.jsonl$", name)
    if m:
        return m.group(2), m.group(1), m.group(3)
    return None


REMOTE = r'''
import glob, json, os, time
W = "/root/autodl-tmp/p2/results"
out = {}
for p in glob.glob(W + "/*.jsonl"):
    rows = []
    try:
        with open(p, encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    except Exception:
        continue
    secs = [r.get("sec") for r in rows
            if isinstance(r.get("sec"), (int, float)) and r.get("sec", 0) > 0]
    if secs:
        tail = secs[-30:]
        age = (time.time() - os.stat(p).st_mtime) / 60.0
        out[os.path.basename(p)] = [len(rows), sum(secs) / len(secs),
                                    sum(tail) / len(tail), age]
print("@" + json.dumps(out))
'''


def gather() -> dict:
    """一次 SSH 拿全部文件的 (条数, 均 sec)。"""
    import paramiko
    load_env()
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kw = dict(hostname=os.environ["P2_HOST"], port=int(os.environ.get("P2_PORT", 22)),
              username=os.environ.get("P2_USER", "root"), timeout=25,
              banner_timeout=30, auth_timeout=30, look_for_keys=False, allow_agent=False)
    if os.environ.get("P2_KEY"):
        kw["key_filename"] = os.environ["P2_KEY"]
    else:
        kw["password"] = os.environ.get("P2_PASS")
    c.connect(**kw)
    sftp = c.open_sftp()
    with sftp.file("/tmp/_eta_core.py", "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    chan = c.get_transport().open_session()
    chan.settimeout(240)
    chan.set_combine_stderr(True)
    chan.exec_command("/root/miniconda3/bin/python /tmp/_eta_core.py")
    txt = "".join(chan.makefile("r", -1))
    c.close()
    for line in txt.splitlines():
        if line.startswith("@"):
            raw = json.loads(line[1:])
            got = {}
            for name, val in raw.items():
                n, mean = val[0], val[1]
                k = parse_name(name)
                if not k:
                    continue
                got[k] = (n, mean)
                # 近 30 条均值：4B 从「和 Qwen4B 抢卡」变成「和 2B 搭档」后快了 2 倍，
                # 全程均值会把旧速度一直带下去，所以活跃文件优先用近 30 条。
                if len(val) >= 4 and n >= 40:
                    got[("tail",) + k] = (n, val[2], val[3])
            return got
    raise RuntimeError("[eta_core 拉取失败] " + txt[-400:])


def per_record(got, model, item, mode, factor=FACTOR):
    """→ (秒/条, 来源)。条数 <10 的不算实测（烟测残留）。

    2026-11-22 修订：实测发现 4B/2B 的倍率远不止 1.75（MVR pp 115.8/30.9=3.75，
    深度 pp 367/62.7=5.85），原代理链把 4B 的深度与四任务 pp 严重低估。
    改为优先用「同模型已实测的兄弟项」外推：
      A) 深度：同模型同模式的 3p 实测 × 2B 的 4p/3p（5p/3p）比值
      B) 其它：同模型同模式的 MVR 实测 ÷ 2B 同格 MVR 实测 = 实测模型倍率
    """
    t = got.get(("tail", model, item, mode))
    if t and t[2] <= 120:
        return t[1], "实测近30条"
    if (model, item, mode) in got and got[(model, item, mode)][0] >= 10:
        return got[(model, item, mode)][1], "实测"
    # A) 深度按 2B 的分点比例缩放同模型的 3p 实测
    # 2026-11-22 修订：base 也必须优先「近 30 条」。4B 3p 的全程均值 304.9s 含
    # 「和 Qwen4B 抢卡」时段，近 30 条实测只有 177.3s；用全程均值会把 5p 估成
    # 414.7s/条（12.9h），实际约 241s/条（7.5h），车道 A 因此虚高 5.4h。
    if (KIND.get(item) == "depth" and item != "d3"
            and (model, "d3", mode) in got and got[(model, "d3", mode)][0] >= 10
            and (PAPER2B, "d3", mode) in got and (PAPER2B, item, mode) in got
            and got[(PAPER2B, "d3", mode)][0] >= 10):

        def _best(m, it):
            t_ = got.get(("tail", m, it, mode))
            return t_[1] if (t_ and t_[2] <= 120) else got[(m, it, mode)][1]

        r = _best(PAPER2B, item) / _best(PAPER2B, "d3")
        base = _best(model, "d3")
        t3 = got.get(("tail", model, "d3", mode))
        tag = "d3近30" if (t3 and t3[2] <= 120) else "d3实测"
        return base * r, tag + "×%.2f" % r
    # B) 用同模型同模式的 MVR 实测推出真实模型倍率
    if (model != PAPER2B and (model, "mvr", mode) in got and got[(model, "mvr", mode)][0] >= 10
            and (PAPER2B, "mvr", mode) in got and (PAPER2B, item, mode) in got
            and got[(PAPER2B, item, mode)][0] >= 10):
        ratio = got[(model, "mvr", mode)][1] / got[(PAPER2B, "mvr", mode)][1]
        return got[(PAPER2B, item, mode)][1] * ratio, "2B×实测倍率%.2f" % ratio
    if model != PAPER2B and (PAPER2B, item, mode) in got and got[(PAPER2B, item, mode)][0] >= 10:
        f = factor
        return got[(PAPER2B, item, mode)][1] * f, "2B×%.2f" % f
    if (model, item, "pp") in got and got[(model, item, "pp")][0] >= 10:
        f = mode_factor(model, item, mode)
        return got[(model, item, "pp")][1] * f, "pp×%.2f" % f
    if (PAPER2B, item, "pp") in got:
        f = mode_factor(model, item, mode) * factor
        return got[(PAPER2B, item, "pp")][1] * f, "2Bpp×%.2f" % f
    return 40.0 * mode_factor(model, item, mode), "兜底"


def estimate(got=None, factor=FACTOR):
    """→ (总小时, {(model, mode): 小时}, {(model, mode, item): (秒/条, 来源, 剩余条数)})"""
    got = got if got is not None else gather()
    total = 0.0
    rows, detail = {}, {}
    for model in MODELS:
        for mode in MODES:
            sub = 0.0
            if in_scope(model, mode):
                for item in ITEMS:
                    done = min(got.get((model, item, mode), (0, 0))[0], NEED[item])
                    remain = NEED[item] - done
                    if remain <= 0:
                        continue
                    per, src = per_record(got, model, item, mode, factor)
                    sub += remain * per
                    detail[(model, mode, item)] = (per, src, remain)
            rows[(model, mode)] = sub / 3600.0
            total += sub
    return total / 3600.0, rows, detail
