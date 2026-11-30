"""墙钟校准：把「逐条 sec」换算成「真实吞吐」。

跑 runner 时每条记录的 sec 只计 generate，不含图像加载/12 块切图/vision encoder
这些真实开销。所以用文件创建→最后写入的跨度除以条数，得到真实墙钟/条，
再用 开销 = 墙钟 - sec 去校正 97_progress.py 的 ETA。

用法：
    python code/98_eta.py
"""
import json
import os
import pathlib
import re
import statistics
import sys

import paramiko

ROOT = pathlib.Path(__file__).resolve().parent.parent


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
import glob, json, os, statistics
W = "/root/autodl-tmp/p2/results"
out = []
for p in sorted(glob.glob(W + "/*.jsonl")):
    b = os.path.basename(p)
    if "__" in b:
        continue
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
    if len(rows) < 15:
        continue
    secs = [r.get("sec") for r in rows
            if isinstance(r.get("sec"), (int, float)) and r.get("sec", 0) > 0]
    if not secs:
        continue
    st = os.stat(p)
    span = st.st_mtime - st.st_ctime
    n = len(rows)
    out.append({"name": b, "n": n, "mean": sum(secs) / len(secs),
                "med": statistics.median(secs), "span": span,
                "wall": span / n if n else 0})
print("@" + json.dumps(out))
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


def main() -> int:
    load_env()
    c = connect()
    sftp = c.open_sftp()
    with sftp.file("/tmp/p2_wall.py", "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    rc, txt = run(c, "cd /root/autodl-tmp/p2 && /root/miniconda3/bin/python /tmp/p2_wall.py")
    c.close()
    rows = None
    for line in txt.splitlines():
        if line.startswith("@"):
            rows = json.loads(line[1:])
    if rows is None:
        print("[失败] rc=%s %s" % (rc, txt[-800:]))
        return 1

    print("%-52s %4s %7s %7s %7s %6s" % ("文件", "n", "均sec", "中位", "墙钟/条", "开销%"))
    ov_ratio = []
    for r in sorted(rows, key=lambda x: x["wall"], reverse=True):
        ov = 100.0 * (r["wall"] - r["mean"]) / r["wall"] if r["wall"] else 0
        if 0 <= ov <= 90 and r["n"] >= 15:
            ov_ratio.append(ov)
        print("%-52s %4d %7.1f %7.1f %7.1f %5.0f%%"
              % (r["name"][:52], r["n"], r["mean"], r["med"], r["wall"], ov))
    if ov_ratio:
        print("\n开销占比：中位 %.0f%%   （= (墙钟-生成sec)/墙钟，图像加载+切图+vision encoder）"
              % statistics.median(ov_ratio))
        print("含义：97_progress.py 用 sec 估的 ETA 要乘 %.2f 才是真实墙钟"
              % (1.0 / (1 - statistics.median(ov_ratio) / 100.0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
