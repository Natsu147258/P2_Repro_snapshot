"""一键巡检云机：一次 SSH 往返拿到进程/GPU/结果，打印可读报告。

用法：
    python code/check_status.py            # 只看
    python code/check_status.py --heal     # 看 + 守卫与推理都死了就自动拉起

自愈规则：
    - 云机存在 /root/autodl-tmp/p2/PAUSE → 一律不介入（人工调试期间用）
    - 推理在跑 → 什么都不做
    - 推理不在但 watchdog_depth.sh 在 → 什么都不做（它自己会补）
    - 两者都不在 → setsid 拉起 watchdog_depth.sh，12 秒后复查

连接参数：优先读 ../.p2_env（KEY=VALUE），其次环境变量。
"""
import json
import os
import pathlib
import re
import sys
import time

import paramiko

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = "/root/autodl-tmp/p2"
STALE_MIN = 30          # 当前写入文件超过这么久没动 → 报警
CAP = 8192              # Qwen 的 max_new_tokens

# split 的“可跑条数”= 有标注的条数（未标注的会被 runner 跳过）
RUNNABLE = {3: 115, 4: 119, 5: 112}
TOTAL = sum(RUNNABLE.values())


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
import glob, json, os, re, subprocess, time, statistics
WORK = "/root/autodl-tmp/p2"
CAP = int(os.environ.get("CAP", 8192))
out = {"files": [], "procs": []}

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as e:
        return "ERR:" + str(e)

def pred_of(out):
    # 与 runner 同款正则；旧记录（correct=False 混了 None）一律按 output 重判
    m = re.findall(r"(?<!\w)\(\s*([A-Ea-e])\s*\)(?!\w)", out or "")
    return ("(%s)" % m[-1].upper()) if m else None

PROC_PAT = re.compile(r"watchdog\w*\.sh|\b\d+_run_\w+\.py\b|\b(?:queue|chain|master)_\w+\.sh\b")
for line in sh("ps -eo pid,etime,cmd --no-headers").splitlines():
    if PROC_PAT.search(line):
        p = line.split(None, 2)
        if len(p) == 3:
            out["procs"].append({"pid": p[0], "etime": p[1], "cmd": p[2][:120]})

g = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,"
       "power.draw,temperature.gpu --format=csv,noheader,nounits")
out["gpu"] = [x.strip() for x in g.split(",")] if g and "," in g else []
out["pause"] = os.path.exists(os.path.join(WORK, "PAUSE"))
out["now"] = time.strftime("%m-%d %H:%M:%S")

for f in sorted(glob.glob(os.path.join(WORK, "results", "*.jsonl"))):
    name = os.path.basename(f)
    st = os.stat(f)
    recs = {}
    try:
        with open(f) as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                recs[r.get("qid", r.get("idx"))] = r
    except Exception as e:
        out["files"].append({"name": name, "err": str(e)[:60]})
        continue
    v = list(recs.values())
    if not v:
        out["files"].append({"name": name, "n": 0, "age": 0})
        continue
    secs = [r.get("sec", 0) for r in v]
    answered = trunc = ok = 0
    for r in v:
        if r.get("n_out_tokens", 0) >= CAP:
            trunc += 1
        p = r.get("pred") or pred_of(r.get("output"))
        if isinstance(p, str):
            m1 = re.fullmatch(r"\(?([A-Ea-e])\)?", p.strip())
            p = ("(%s)" % m1.group(1).upper()) if m1 else pred_of(p)
        if p is None:
            continue
        answered += 1
        ok += (p == (r.get("gold") or "").strip())
    out["files"].append({
        "name": name, "n": len(v), "answered": answered, "ok": ok,
        "trunc": trunc, "ntr_n": answered, "ntr_ok": ok,
        "age": round((time.time() - st.st_mtime) / 60.0, 1),
        "sec_med": round(statistics.median(secs), 0) if secs else 0,
    })

print("@@JSON@@" + json.dumps(out))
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


def run(c, cmd, timeout=180):
    chan = c.get_transport().open_session()
    chan.settimeout(timeout)
    chan.set_combine_stderr(True)
    chan.exec_command(cmd)
    buf = []
    for line in iter(chan.makefile("r", -1).readline, ""):
        buf.append(line)
    return chan.recv_exit_status(), "".join(buf)


def parse_name(name):
    """depth_Qwen3-VL-4B-Thinking_3p_pp.jsonl → (task, model, split, mode)"""
    m = re.match(r"^(depth|mvr)_(.+?)_(\d)p_(pp|tool|standard)\.jsonl$", name)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3)), m.group(4)


def main() -> int:
    load_env()
    heal = "--heal" in sys.argv
    t0 = time.time()
    c = connect()
    sftp = c.open_sftp()
    with sftp.file("/tmp/p2_status.py", "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    rc, txt = run(c, "cd %s && CAP=%d /root/miniconda3/bin/python /tmp/p2_status.py"
                  % (WORK, CAP), 240)

    data = None
    for line in txt.splitlines():
        if line.startswith("@@JSON@@"):
            data = json.loads(line[len("@@JSON@@"):])
    if data is None:
        print("[连接失败] rc=%s\n%s" % (rc, txt[-1200:]))
        c.close()
        return 1

    procs = data["procs"]
    gpu = data["gpu"]
    files = data["files"]
    alive = [p for p in procs if any(k in p["cmd"] for k in
             ("_run_depth", "_run_internvl", "_run_tasks", "_run_mvr"))]
    active_model = None
    for p in alive:
        m = re.search(r"--model\s+([\w./\-]+)", p["cmd"])
        if m:
            active_model = m.group(1).split("/")[-1]

    print("=" * 78)
    print("云机 %s   本地 %s   往返 %.1fs" % (data["now"], time.strftime("%m-%d %H:%M:%S"),
                                            time.time() - t0))
    if gpu:
        print("GPU  %s%%  %.0f/%.0f MiB  %.0fW  %s°C"
              % (gpu[0], float(gpu[1]), float(gpu[2]), float(gpu[3]), gpu[4]))
    print("-" * 78)
    if procs:
        for p in procs:
            print("  ▶ %-14s %s" % (p["etime"], p["cmd"][:62]))
    else:
        print("  ✗ 没有推理/守卫进程")
    print("-" * 78)

    # ── 按模型分组的矩阵 ──
    parsed = {}
    for f in files:
        if "err" in f or not f.get("n"):
            continue
        k = parse_name(f["name"])
        if k:
            parsed.setdefault(k[1], {}).setdefault(k[3], {})[k[2]] = f

    for model in sorted(parsed, key=lambda m: (m != active_model, m)):
        print("【%s】%s" % (model, "← 当前" if model == active_model else ""))
        print("  %-9s %-20s %-20s %-20s" % ("mode", "3点", "4点", "5点"))
        for mode in ("pp", "tool", "standard"):
            cells = []
            for sp in (3, 4, 5):
                f = parsed[model].get(mode, {}).get(sp)
                if not f:
                    cells.append("—")
                else:
                    txt = "%d/%d %.0f%%" % (f["ok"], f["answered"],
                                            100.0 * f["ok"] / max(f["answered"], 1))
                    if f["trunc"]:
                        txt += " t%d" % f["trunc"]
                    cells.append(txt)
            if any(c != "—" for c in cells):
                print("  %-9s %-20s %-20s %-20s" % (mode, *cells))
        print()

    # ── 当前文件的撞顶情况与 ETA ──
    warn = []
    if active_model:
        cur = None
        for mode, sps in parsed.get(active_model, {}).items():
            for sp, f in sps.items():
                if cur is None or f["age"] < cur["age"]:
                    cur = f
        if cur:
            print("【正在写】%s" % cur["name"])
            print("  %d 条  撞顶 %d (%.0f%%)  非撞顶 %.1f%% (%d 条)  全量 %.1f%%  中位 %.0fs"
                  % (cur["n"], cur["trunc"], 100.0 * cur["trunc"] / cur["n"],
                     100.0 * cur["ntr_ok"] / max(cur["ntr_n"], 1), cur["ntr_n"],
                     100.0 * cur["ok"] / cur["n"], cur["sec_med"]))
            k = parse_name(cur["name"])
            if k and k[0] == "depth":
                remain = RUNNABLE[k[2]] - cur["n"]
                if remain > 0 and cur["sec_med"]:
                    per = max(cur["sec_med"], 30)
                    print("  本 split 还剩 %d 条，按 %.0fs/条 ≈ %.1f 小时"
                          % (remain, per, remain * per / 3600))
            if cur["age"] > STALE_MIN and not any(
                    f.get("age", 9e9) <= STALE_MIN for f in files):
                warn.append("%s 已 %.0f 分钟无更新" % (cur["name"], cur["age"]))
            print()

    # ── A/B 等实验文件（带 __tag 后缀，不进主矩阵）──
    exp = [f for f in files if "__" in f.get("name", "") and f.get("n")]
    if exp:
        print("【实验文件】")
        for f in sorted(exp, key=lambda x: x["age"])[:4]:
            print("  %-46s %4d 条  撞顶 %d  非撞顶 %.1f%%  %.0f 分钟前"
                  % (f["name"][:46], f["n"], f["trunc"],
                     100.0 * f["ntr_ok"] / max(f["ntr_n"], 1), f["age"]))
        print()

    # ── 深度总进度 ──
    if active_model and "Thinking" in active_model:
        done = parsed.get(active_model, {})
        print("【深度总进度】按可跑条数 %d（=115+119+112，未标注的会跳过）" % TOTAL)
        for mode in ("pp", "tool", "standard"):
            hit = sum(f["n"] for f in done.get(mode, {}).values())
            print("  %-9s %4d/%d  %.0f%%" % (mode, hit, TOTAL, 100.0 * min(hit, TOTAL) / TOTAL))
        print("-" * 78)

    # ── 自愈 ──
    # 编排已统一到 queue_v4.sh（缺口驱动、串行、--resume）。旧的 watchdog_depth.sh
    # 只认深度，且会与 queue_v4 抢卡，因此这里只拉 queue_v4，且必须在
    # 「没有任何 runner、也没有 queue_v4 在跑」时才拉，避免双队列。
    if data.get("pause"):
        print("  ⏸  PAUSE 文件存在，跳过自愈")
    elif heal:
        if alive:
            print("  ✓ 推理在跑")
        elif any("queue_v4" in p["cmd"] for p in procs):
            print("  ✓ queue_v4 在跑，等它起下一步（不介入）")
        else:
            print("  ⟳ 推理与编排都不在，拉起 queue_v4.sh")
            run(c, "cd %s && (setsid nohup bash ./queue_v4.sh >> logs/queue_v4.log 2>&1"
                   " < /dev/null &)" % WORK, 30)
            time.sleep(12)
            _, t2 = run(c, "pgrep -af 'queue_v4|_run_' | head -3", 30)
            print("     " + (t2.strip().replace("\n", "\n     ") or "仍未出现，需人工查"))

    print("  %s" % ("⚠️  " + "；".join(warn) if warn else "✓ 无异常"))

    # 落一行历史，便于回溯趋势（用户随时问都能翻出曲线）
    try:
        logdir = ROOT / "logs"
        logdir.mkdir(exist_ok=True)
        parts = [time.strftime("%m-%d %H:%M")]
        if gpu:
            parts.append("gpu=%s%%/%.0fMiB/%.0fW"
                         % (gpu[0], float(gpu[1]), float(gpu[3])))
        parts.append("proc=%d" % len(alive))
        if active_model:
            parts.append("model=%s" % active_model)
            d = parsed.get(active_model, {})
            for mode in ("pp", "tool", "standard"):
                hit = sum(f["n"] for f in d.get(mode, {}).values())
                parts.append("%s=%d/%d" % (mode, hit, TOTAL))
        if warn:
            parts.append("WARN:" + "|".join(warn))
        with open(logdir / "status_log.txt", "a", encoding="utf-8") as fh:
            fh.write(" ".join(parts) + "\n")
    except Exception:
        pass

    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
