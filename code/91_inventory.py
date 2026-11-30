"""全量盘点：一遍 SSH 拿到「论文矩阵每一格」的进度与单条耗时，算出剩余机时。

用法：
    python code/91_inventory.py

输出三段：
  1) 每个 results/*.jsonl 的 条数 / 中位耗时 / 最近更新
  2) 每个输入集的可跑条数（论文分母）
  3) 按 (任务, 模式) 汇总的缺口表 + 剩余小时估计
"""
import json
import os
import pathlib
import sys

import paramiko

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = "/root/autodl-tmp/p2"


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
import glob, json, os, statistics, time
WORK = "/root/autodl-tmp/p2"
out = {"files": [], "inputs": {}, "procs": []}

for p in sorted(glob.glob(WORK + "/results/*.jsonl")):
    rows = []
    try:
        with open(p, encoding="utf-8") as fh:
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
    secs = [r.get("sec") or r.get("elapsed") for r in rows]
    secs = [s for s in secs if isinstance(s, (int, float)) and s > 0]
    cap = int(os.environ.get("CAP", 8192))
    trunc = sum(1 for r in rows
                if (r.get("n_out_tokens") or 0) >= cap - 8)
    out["files"].append({
        "name": os.path.basename(p),
        "n": len(rows),
        "age_min": round((time.time() - os.path.getmtime(p)) / 60, 1),
        "sec_per": round(statistics.median(secs), 1) if secs else None,
        "trunc": trunc,
        "size_mb": round(os.path.getsize(p) / 1e6, 1),
    })

pats = ["data/derived/tasks/*_inputs.jsonl",
        "data/derived/tasks_ivl/*_inputs.jsonl",
        "data/derived/mvr/*.jsonl",
        "data/derived/hardblink/*.jsonl",
        "data/derived/jigsaw/*.jsonl"]
for pat in pats:
    for p in sorted(glob.glob(WORK + "/" + pat)):
        k = p.replace(WORK + "/", "")
        try:
            with open(p, encoding="utf-8") as fh:
                out["inputs"][k] = sum(1 for l in fh if l.strip())
        except Exception:
            pass

import subprocess
try:
    ps = subprocess.run(["pgrep", "-af", "run_"], capture_output=True,
                        text=True).stdout
    out["procs"] = [l for l in ps.splitlines() if l.strip()]
except Exception:
    pass

print("@@JSON@@" + json.dumps(out))
'''


def main() -> int:
    load_env()
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=os.environ["P2_HOST"], port=int(os.environ.get("P2_PORT", "46939")),
              username=os.environ.get("P2_USER", "root"),
              password=os.environ.get("P2_PASS"), timeout=25,
              banner_timeout=30, auth_timeout=30, look_for_keys=False,
              allow_agent=False)
    tmp = "/tmp/p2_inv.py"
    sftp = c.open_sftp()
    with sftp.file(tmp, "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    chan = c.get_transport().open_session()
    chan.settimeout(300)
    chan.set_combine_stderr(True)
    chan.exec_command("cd %s && /root/miniconda3/bin/python %s" % (WORK, tmp))
    txt = chan.makefile("r", -1).read()
    if isinstance(txt, bytes):
        txt = txt.decode("utf-8", "replace")
    c.close()
    line = [l for l in txt.splitlines() if l.startswith("@@JSON@@")]
    if not line:
        print(txt[-2000:])
        return 1
    d = json.loads(line[0][len("@@JSON@@"):])

    print("=" * 96)
    print("【进程】")
    for p in d["procs"]:
        print("  " + p[:110])
    print("\n【输入集行数 = 论文分母】")
    for k, v in d["inputs"].items():
        print("  %-50s %5d" % (k, v))
    print("\n【结果文件】%d 个" % len(d["files"]))
    print("  %-58s %5s %6s %6s %7s %6s" % ("文件", "条数", "秒/条", "撞顶", "MB", "分钟前"))
    for f in sorted(d["files"], key=lambda x: x["age_min"]):
        if f["name"].startswith("_"):
            continue
        print("  %-58s %5d %6s %6d %7.1f %6.0f"
              % (f["name"][:58], f["n"], f["sec_per"], f["trunc"],
                 f["size_mb"], f["age_min"]))
    pathlib.Path(ROOT / "docs" / "inventory.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n已写入 docs/inventory.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
