"""深度任务成绩单：远程汇总 results/depth_*.jsonl，按 模型×模式×split 打印。

口径（与论文一致）：
  answered = pred 非空；correct = pred == gold；truncated = n_out_tokens 撞顶
  准确率报两个：全量（未答计错）与 仅作答（未答剔除）

用法：python code/92_depth_score.py
"""
import json
import os
import pathlib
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
import glob, json, os, re
out = {}
for p in sorted(glob.glob("/root/autodl-tmp/p2/results/depth_*.jsonl")):
    name = os.path.basename(p)
    if "__" in name or "Instruct" in name:
        continue
    m = re.match(r"depth_(.+?)_(\d)p_(pp|tool|standard)\.jsonl$", name)
    if not m:
        continue
    model, sp, mode = m.group(1), int(m.group(2)), m.group(3)
    rows = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    ans = [r for r in rows if r.get("pred")]
    ok = sum(1 for r in ans if r.get("correct"))
    tr = sum(1 for r in rows if r.get("status") == "truncated"
             or (r.get("n_out_tokens") or 0) >= (r.get("budget") or 8192) - 8)
    out.setdefault(model, {}).setdefault(mode, {})[sp] = {
        "n": len(rows), "ans": len(ans), "ok": ok, "tr": tr}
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
    sftp = c.open_sftp()
    with sftp.file("/tmp/p2_dsc.py", "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    ch = c.get_transport().open_session()
    ch.settimeout(300)
    ch.set_combine_stderr(True)
    ch.exec_command("cd /root/autodl-tmp/p2 && /root/miniconda3/bin/python /tmp/p2_dsc.py")
    txt = ch.makefile("r", -1).read()
    if isinstance(txt, bytes):
        txt = txt.decode("utf-8", "replace")
    c.close()
    ln = [l for l in txt.splitlines() if l.startswith("@@JSON@@")]
    if not ln:
        print(txt[-1500:])
        return 1
    d = json.loads(ln[0][len("@@JSON@@"):])

    for model, modes in d.items():
        print("=" * 88)
        print("【%s】" % model)
        print("  %-9s %-6s %-17s %-17s %-17s %s" %
              ("mode", "split", "n/ans/ok", "全量%", "仅作答%", "撞顶"))
        tot = {}
        for mode in ("pp", "tool", "standard"):
            accs_full, accs_ans = [], []
            for sp in (3, 4, 5):
                f = modes.get(mode, {}).get(str(sp))
                if not f:
                    print("  %-9s %-6s %s" % (mode, sp, "—"))
                    continue
                full = 100.0 * f["ok"] / max(f["n"], 1)
                only = 100.0 * f["ok"] / max(f["ans"], 1)
                accs_full.append(full)
                accs_ans.append(only)
                print("  %-9s %-6s %-17s %6.1f%% %14.1f%% %10d/%d"
                      % (mode, sp, "%d/%d/%d" % (f["n"], f["ans"], f["ok"]),
                         full, only, f["tr"], f["n"]))
                tot.setdefault(mode, [0, 0, 0])
                tot[mode][0] += f["n"]
                tot[mode][1] += f["ans"]
                tot[mode][2] += f["ok"]
            if accs_full:
                print("  %-9s %-6s %-17s %6.1f%% %14.1f%%"
                      % (mode, "均值", "", sum(accs_full) / len(accs_full),
                         sum(accs_ans) / len(accs_ans)))
        print("  " + "-" * 84)
        print("  加权全量：", "  ".join(
            "%s=%.1f%%" % (m, 100.0 * v[2] / max(v[0], 1)) for m, v in tot.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
