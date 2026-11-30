"""P² 复刻进度总览（每 30 分钟巡检用）：一次 SSH 往返出全表 + 缺口 + ETA + 异常。

用法：
    python code/97_progress.py            # 只看
    python code/97_progress.py --heal     # 看 + 自动修复（队列死了才拉起 queue_v4.sh）

输出内容：
  1) 进程 / GPU
  2) 逐 (模型, 模式) 的单元格矩阵：done/need（论文分母）
  3) 剩余条数与粗估机时
  4) 异常：进程活着但结果文件不增长（卡死）、撞顶比例骤增、错误文件增长

异常判定口径：
  - 有 runner 在跑，但全部 results/*.jsonl 在 STALL_MIN 分钟内都没增长 → 卡死
  - 无 runner 且无 queue_v4.sh → 编排断了
"""
import datetime
import json
import os
import pathlib
import re
import statistics
import sys
import time

import paramiko

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = "/root/autodl-tmp/p2"
STALL_MIN = 25

MVR_NEED = 133
SPLIT_NEED = {3: 115, 4: 119, 5: 112}
TASK_NEED = {"Jigsaw": 150, "Object_Localization": 122,
             "Semantic_Correspondence": 139, "Visual_Correspondence": 172}

# 论文里要的 5 个模型；Instruct 只作参考不进缺口
MODELS = [
    ("InternVL3_5-2B-MPO", 1.0),
    ("InternVL3_5-4B-MPO", 2.5),
    ("Qwen3-VL-4B-Thinking", 1.6),
]
MODES = ("pp", "tool", "standard")

# 缺文件时按任务给的保底秒数（2B 口径），再乘模型系数
FALLBACK_SEC = {"mvr": 25, "Jigsaw": 14, "Object_Localization": 16,
                "Semantic_Correspondence": 27, "Visual_Correspondence": 32}
# 深度三模式差异极大（standard 走 CoT，pp 要读网格），必须按模式给保底
DEPTH_FALLBACK = {"pp": 45, "tool": 13, "standard": 135}


def load_env() -> None:
    f = ROOT / ".p2_env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


REMOTE = r'''
import glob, json, os, re, statistics, subprocess, time
W = "/root/autodl-tmp/p2"
out = {"files": [], "procs": [], "now": time.strftime("%m-%d %H:%M:%S")}

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=40).stdout.strip()
    except Exception as e:
        return "ERR:" + str(e)

PAT = re.compile(r"queue_v4\.sh|\b\d+_run_\w+\.py\b|watchdog\w*\.sh")
for line in sh("ps -eo pid,etime,cmd --no-headers").splitlines():
    if PAT.search(line):
        p = line.split(None, 2)
        if len(p) == 3:
            out["procs"].append({"pid": p[0], "etime": p[1], "cmd": p[2][:200]})

g = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,"
       "power.draw,temperature.gpu --format=csv,noheader,nounits")
out["gpu"] = [x.strip() for x in g.split(",")] if g and "," in g else []
out["pause"] = os.path.exists(os.path.join(W, "PAUSE"))
out["disk"] = sh("df -h /root/autodl-tmp | tail -1").split()

now = time.time()
for f in sorted(glob.glob(os.path.join(W, "results", "*.jsonl"))):
    rows = []
    try:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    except Exception:
        continue
    secs = [r.get("sec") for r in rows if isinstance(r.get("sec"), (int, float)) and r.get("sec", 0) > 0]
    out["files"].append({
        "name": os.path.basename(f),
        "n": len(rows),
        "sec": round(statistics.median(secs), 1) if secs else 0,
        # 撞顶阈值取该条自己记录的 budget（Qwen VisCorr 现在给 32768，若仍按 8192 判
        # 会把「正常写满 8k」误报成退化循环）；老文件无 budget 字段时退回固定值。
        "trunc": sum(1 for r in rows if (r.get("n_out_tokens") or 0) >=
                     (r.get("budget") or (4600 if "InternVL" in f else 8192)) - 8),
        "age": round((now - os.stat(f).st_mtime) / 60.0, 1),
    })

tail = sh("tail -6 %s/logs/queue_v4.log 2>/dev/null" % W)
out["qlog"] = tail.splitlines()
errs = sh("ls -l %s/logs/*.errors.jsonl 2>/dev/null | tail -5" % W)
out["errs"] = errs.splitlines()
print("@@" + json.dumps(out))
'''


def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kw = dict(hostname=os.environ.get("P2_HOST"),
              port=int(os.environ.get("P2_PORT", 22)),
              username=os.environ.get("P2_USER", "root"),
              timeout=25, banner_timeout=30, auth_timeout=30,
              look_for_keys=False, allow_agent=False)
    if os.environ.get("P2_KEY"):
        kw["key_filename"] = os.environ["P2_KEY"]
    else:
        kw["password"] = os.environ.get("P2_PASS")
    c.connect(**kw)
    return c


def run(c, cmd, timeout=240):
    chan = c.get_transport().open_session()
    chan.settimeout(timeout)
    chan.set_combine_stderr(True)
    chan.exec_command(cmd)
    buf = []
    for line in iter(chan.makefile("r", -1).readline, ""):
        buf.append(line)
    return chan.recv_exit_status(), "".join(buf)


def parse_name(name):
    """→ (kind, model, sub, mode)；kind ∈ mvr/depth/task

    带 __tag 的是 A/B 实验文件（__rel / __noRel，秒数 300s 级别，会污染中位数），
    不进矩阵也不进耗时统计。
    """
    if "__" in name:
        return None
    m = re.match(r"^mvr_(.+?)_(pp|tool|standard)\.jsonl$", name)
    if m:
        return "mvr", m.group(1), None, m.group(2)
    m = re.match(r"^depth_(.+?)_(\d)p_(pp|tool|standard)(?:__\w+)?\.jsonl$", name)
    if m:
        return "depth", m.group(1), int(m.group(2)), m.group(3)
    m = re.match(r"^task_(Jigsaw|Object_Localization|Semantic_Correspondence|"
                 r"Visual_Correspondence)_(.+?)_(pp|tool|standard)\.jsonl$", name)
    if m:
        return "task", m.group(2), m.group(1), m.group(3)
    return None


def throughput():
    """从 progress_log 读真实吞吐 → (最近 1 小时, 前 1–5 小时) 条/小时。

    只看进程和 GPU 判不出「在烧但烧废了」（例如输出打满 token 的死循环），
    所以加这条按完成条数的趋势判断。done 会因文件改名下降（隔离坏结果），这类区间跳过。
    """
    p = ROOT / "logs" / "progress_log.txt"
    rows = []
    try:
        with open(p, encoding="utf-8") as fh:
            for ln in fh:
                m = re.search(r"(\d\d)-(\d\d) (\d\d):(\d\d) done=(\d+)/", ln)
                if not m:
                    continue
                mo, dy, hh, mm, n = map(int, m.groups())
                rows.append((datetime.datetime(2026, mo, dy, hh, mm), n))
    except OSError:
        return None
    dedup = []
    for t, n in rows:
        if dedup and t == dedup[-1][0]:
            continue
        dedup.append((t, n))
    # 只保留最后一段单调不减的序列：文件改名/隔离会让 done 瞬时下降，不能当成负产出
    keep = []
    for row in dedup:
        if keep and row[1] < keep[-1][1]:
            keep = []
        keep.append(row)
    rows = keep
    if len(rows) < 4:
        return None
    last = rows[-1][0]

    def rate(lo, hi):
        seg = [(t, n) for t, n in rows if lo <= (last - t).total_seconds() / 60.0 <= hi]
        if len(seg) < 2:
            return None
        dt = (seg[-1][0] - seg[0][0]).total_seconds() / 3600.0
        dn = seg[-1][1] - seg[0][1]
        # 窗口太短时速率噪声极大，不报
        return dn / dt if dt >= 0.5 and dn >= 0 else None

    return rate(0, 70), rate(70, 300)


def main() -> int:
    load_env()
    heal = "--heal" in sys.argv
    t0 = time.time()
    c = connect()
    sftp = c.open_sftp()
    with sftp.file("/tmp/p2_prog.py", "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    rc, txt = run(c, "cd %s && /root/miniconda3/bin/python /tmp/p2_prog.py" % WORK)
    data = None
    for line in txt.splitlines():
        if line.startswith("@@"):
            data = json.loads(line[2:])
    if data is None:
        print("[采集失败] rc=%s\n%s" % (rc, txt[-1500:]))
        c.close()
        return 1

    procs, gpu, files = data["procs"], data["gpu"], data["files"]
    runners = [p for p in procs if re.search(r"\d+_run_\w+\.py", p["cmd"])]
    queues = [p for p in procs if "queue_v4.sh" in p["cmd"]]

    # 机时统一交给 eta_core 算（用均 sec 而非中位，4B 用代理链，口径见该文件头）
    rows_h, det = {}, {}
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import eta_core as _E
        _, rows_h, det = _E.estimate()
    except Exception as e:  # noqa: BLE001
        print("[ETA 计算失败，只报进度] %s" % e)

    print("=" * 92)
    print("P² 进度  %s   本地 %s   往返 %.1fs"
          % (data["now"], time.strftime("%m-%d %H:%M"), time.time() - t0))
    if gpu:
        print("GPU %s%%  %.0f/%.0f MiB  %.0fW  %s°C   磁盘 %s"
              % (gpu[0], float(gpu[1]), float(gpu[2]), float(gpu[3]), gpu[4],
                 (data.get("disk") or ["", "", "", "", "?"])[3] if data.get("disk") else "?"))
    for p in queues:
        print("  队列 queue_v4.sh  %s" % p["etime"])
    for p in runners:
        print("  推理 %-11s %s" % (p["etime"], p["cmd"][:78]))
    if not runners:
        print("  ✗ 没有 runner 在跑")
    print("-" * 92)

    # ── 汇总 ──
    cell = {}      # (model, mode) -> {"mvr":n, "d3":n..., "Jigsaw":n...}
    secs = {}      # (kind/sub, model) -> [sec...]
    trunc = {}
    for f in files:
        k = parse_name(f["name"])
        if not k:
            continue
        kind, model, sub, mode = k
        d = cell.setdefault((model, mode), {})
        if kind == "mvr":
            d["mvr"] = max(d.get("mvr", 0), f["n"])
            key = ("mvr", model)
        elif kind == "depth":
            d["d%d" % sub] = max(d.get("d%d" % sub, 0), f["n"])
            key = ("depth", model, mode)
        else:
            d[sub] = max(d.get(sub, 0), f["n"])
            key = (sub, model)
        secs.setdefault(key, []).append(f["sec"])
        trunc[(model, mode)] = trunc.get((model, mode), 0) + f["trunc"]

    def need(kind, sub, model, mode):
        # 范围③：4B / Qwen 只跑 pp（P²），2B 全跑；其余格不计入分母
        if mode != "pp" and model != "InternVL3_5-2B-MPO":
            return 0
        if kind == "mvr":
            return MVR_NEED
        if kind == "depth":
            return SPLIT_NEED[sub]
        return TASK_NEED[sub]

    def sec_of(kind, sub, model, mode, scale):
        if kind == "mvr":
            key, fb = ("mvr", model), FALLBACK_SEC["mvr"]
        elif kind == "depth":
            key, fb = ("depth", model, mode), DEPTH_FALLBACK[mode]
        else:
            key, fb = (sub, model), FALLBACK_SEC[sub]
        v = [s for s in secs.get(key, []) if s]
        base = sum(v) / len(v) if v else fb
        return base * scale

    print("%-24s %-9s %-7s %-7s %-7s %-7s %-7s %-7s %-7s %11s %7s"
          % ("模型", "模式", "MVR", "d3", "d4", "d5", "Jig", "Obj", "Sem/Vs", "合计", "ETA h"))
    total_need = total_done = 0
    row_costs = []
    for model, _scale in MODELS:
        for mode in MODES:
            d = cell.get((model, mode), {})
            cols, dsum, nsum = [], 0, 0
            for kind, sub in (("mvr", None), ("depth", 3), ("depth", 4), ("depth", 5),
                              ("task", "Jigsaw"), ("task", "Object_Localization")):
                got = d.get("mvr" if kind == "mvr" else ("d%d" % sub if kind == "depth" else sub), 0)
                nd = need(kind, sub, model, mode)
                dsum += min(got, nd)
                nsum += nd
                cols.append(("%d/%d" % (got, nd) if got else "·%d" % nd) if nd else "—")
            sem = max(d.get("Semantic_Correspondence", 0), 0)
            vis = max(d.get("Visual_Correspondence", 0), 0)
            sem_need = need("task", "Semantic_Correspondence", model, mode)
            vis_need = need("task", "Visual_Correspondence", model, mode)
            dsum += min(sem, sem_need) + min(vis, vis_need)
            nsum += sem_need + vis_need
            total_need += nsum
            total_done += dsum
            row_h = rows_h.get((model, mode), 0.0)
            mark = "" if dsum >= nsum else ("← %d" % (nsum - dsum))
            print("%-24s %-9s %-7s %-7s %-7s %-7s %-7s %-7s %-7s %5d/%-5d %5.1f  %s"
                  % (model, mode, *cols, "%d/%d" % (sem, vis), dsum, nsum, row_h, mark))
            if row_h:
                row_costs.append((row_h, "%s/%s" % (model, mode)))
        print()

    remain_sec = sum(rows_h.values()) * 3600
    pct = 100.0 * total_done / max(total_need, 1)
    print("-" * 92)
    print("开源三模型总进度 %d/%d = %.1f%%   剩余 %d 条  粗估 %.1f 小时（%.1f 天）"
          % (total_done, total_need, pct, total_need - total_done,
             remain_sec / 3600, remain_sec / 3600 / 24))
    if row_costs:
        row_costs.sort(reverse=True)
        print("最贵的 3 格：" + "；".join("%s ≈%.1fh" % (n, h) for h, n in row_costs[:3]))
    if remain_sec > 0:
        print("口径：Σ(剩余条数 × 均 sec/条)；均 sec 已验证等于真实墙钟（含图像预处理），")
        print("      活跃文件的 4B 用「近 30 条均值」（换搭档后速度会变），详见 code/eta_core.py。")

    # ── 异常 ──
    warn = []
    fresh = [f for f in files if f["age"] <= STALL_MIN and f["n"]]
    if runners and not fresh:
        warn.append("runner 在跑但 %d 分钟内无任何结果文件增长（疑似卡死/等显存）" % STALL_MIN)
    if not runners and not queues and not data.get("pause"):
        warn.append("runner 与 queue_v4 都不在（编排断了）")
    if runners and fresh:
        cur = min(fresh, key=lambda x: x["age"])
        print("正在写：%s  %d 条  %.0f 秒前更新  %s/条  撞顶 %d"
              % (cur["name"], cur["n"], cur["age"], cur["sec"], cur["trunc"]))
    print("runner 数：%d（双车道正常应为 2）" % len(runners))
    # 双车道不是「总机时 ÷ 1.9」——4B 必须独占一条车道，工期由较晚结束的那条决定。
    lane_a = rows_h.get(("InternVL3_5-4B-MPO", "pp"), 0.0)
    lane_b = sum(v for (m, md), v in rows_h.items()
                 if not (m == "InternVL3_5-4B-MPO" and md == "pp"))
    crit_h = max(lane_a, lane_b)
    if remain_sec:
        print("车道A（4B 独占）≈ %.1fh　车道B（2B+Qwen）≈ %.1fh　→ 工期取晚者 **%.1fh**"
              % (lane_a, lane_b, crit_h))
        print("      到点：%s" % (time.strftime("%m-%d %H:%M",
              time.localtime(time.time() + crit_h * 3600))))
    if len(runners) == 1 and not data.get("pause"):
        warn.append("只有 1 个 runner（双车道应 2 个，另一条可能已退出）")
    tot_tr = sum(trunc.values())
    print("撞顶合计 %d 条" % tot_tr)
    for f in sorted(files, key=lambda x: -(x["trunc"] / max(x["n"], 1)))[:4]:
        if "__" in f["name"]:
            continue
        if f["n"] >= 20 and f["trunc"] / f["n"] >= 0.25:
            warn.append("%s 撞顶 %.0f%%（%d/%d），疑似退化循环、白烧算力"
                        % (f["name"], 100.0 * f["trunc"] / f["n"], f["trunc"], f["n"]))
    tp = throughput()
    if tp and tp[0] is not None:
        recent, base = tp
        print("实际吞吐：最近 1 小时 %.0f 条/小时%s"
              % (recent, "（前 1–5 小时 %.0f 条/小时）" % base if base else ""))
        if base and base >= 8 and recent < 0.6 * base:
            warn.append("吞吐掉到基线 %.0f%%（%.0f→%.0f 条/小时）：不是卡死，"
                        "而是可能在白烧算力，查在写文件的 秒/条 与撞顶率"
                        % (100.0 * recent / base, base, recent))
    if data.get("qlog"):
        print("队列日志尾部：")
        for ln in data["qlog"][-4:]:
            print("  " + ln)
    if data.get("errs"):
        print("错误文件：")
        for ln in data["errs"][-3:]:
            print("  " + ln)
    if data.get("pause"):
        warn.append("PAUSE 文件存在（人工调试中，自愈跳过）")

    if heal and not data.get("pause"):
        if runners:
            print("自愈：推理在跑，不动")
        elif queues:
            print("自愈：队列在但无 runner，等它自己起下一步（不改动）")
            # 队列卡在 wait_mem 超过 30 分钟才介入
            if queues and int(queues[0]["etime"].split(":")[0]) >= 1 and not fresh:
                warn.append("队列在但 1 小时无进展，需人工看 logs/queue_v4.log")
        else:
            print("自愈：拉起 queue_v4.sh（缺口驱动，--resume 续跑）")
            run(c, "cd %s && (setsid nohup bash ./queue_v4.sh >> logs/queue_v4.log 2>&1"
                   " < /dev/null &)" % WORK, 30)
            time.sleep(10)
            _, t2 = run(c, "pgrep -af 'queue_v4|_run_' | head -3", 30)
            print("  " + (t2.strip().replace("\n", "\n  ") or "仍未出现，需人工"))

    print("-" * 92)
    print("⚠️  " + "；".join(warn) if warn else "✓ 无异常")

    try:
        logdir = ROOT / "logs"
        logdir.mkdir(exist_ok=True)
        st = " ".join(["%s" % time.strftime("%m-%d %H:%M"),
                       "done=%d/%d" % (total_done, total_need),
                       "pct=%.1f" % pct,
                       "eta=%.1fh" % crit_h,
                       "laneA=%.1f" % lane_a,
                       "laneB=%.1f" % lane_b,
                       "run=%d" % len(runners),
                       "q=%d" % len(queues)])
        if gpu:
            st += " gpu=%s%%/%.0fMiB" % (gpu[0], float(gpu[1]))
        if warn:
            st += " WARN:" + "|".join(warn)
        with open(logdir / "progress_log.txt", "a", encoding="utf-8") as fh:
            fh.write(st + "\n")
        # 给人看的一页纸（每次覆盖），自动化跑在独立会话里，用户随时打开这个文件即可
        md = ROOT / "docs" / "progress_latest.md"
        md.parent.mkdir(exist_ok=True)
        lines = ["# P² 复刻 · 最新巡检", "",
                 "- 时间：%s" % time.strftime("%Y-%m-%d %H:%M"),
                 "- 进度：**%.1f%%**（%d/%d），剩 **%d 条**"
                 % (pct, total_done, total_need, total_need - total_done),
                 "- 单进程机时：%.1fh　双车道折算：%.1fh"
                 % (remain_sec / 3600, remain_sec / 3600 / 1.9),
                 "- runner：%d　队列：%d　GPU：%s"
                 % (len(runners), len(queues),
                    "%s%% / %.0fMiB" % (gpu[0], float(gpu[1])) if gpu else "?"),
                 "", "## 异常", ""]
        lines += ["- ⚠️ " + w for w in warn] or ["- 无"]
        lines += ["", "## 最近 10 次巡检", "", "```"] + \
                 open(logdir / "progress_log.txt", encoding="utf-8").read().strip().splitlines()[-10:] + ["```"]
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception:
        pass

    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
