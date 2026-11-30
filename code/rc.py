"""rc = remote command：读 .p2_env 后跑远端命令 / 上传文件（remote.py 不读 env 文件）。

用法：
    python code/rc.py exec "nvidia-smi"
    python code/rc.py put local.py /tmp/local.py
    python code/rc.py run  local.py            # 上传到 /tmp/_rc_run.py 并执行
    python code/rc.py get  /root/x.jsonl ./x.jsonl
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))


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


if __name__ == "__main__":
    load_env()
    import remote

    op = sys.argv[1] if len(sys.argv) > 1 else "exec"
    tmo = int(os.environ.get("P2_TIMEOUT", "300"))
    if op == "exec":
        sys.exit(remote.run(sys.argv[2], timeout=tmo))
    elif op == "put":
        remote.put(sys.argv[2], sys.argv[3])
    elif op == "get":
        remote.get(sys.argv[2], sys.argv[3])
    elif op == "run":
        remote.put(sys.argv[2], "/tmp/_rc_run.py")
        extra = " ".join(sys.argv[3:])
        sys.exit(remote.run("cd /root/autodl-tmp/p2 && /root/miniconda3/bin/python "
                            "/tmp/_rc_run.py " + extra, timeout=tmo))
    else:
        print(__doc__)
        sys.exit(2)
