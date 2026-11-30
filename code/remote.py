"""远程机（3090 租用实例）驱动：执行命令 / 上传下载。

用法：
    python remote.py exec "nvidia-smi"
    python remote.py put local.txt /root/remote.txt
    python remote.py get /root/out.jsonl ./out.jsonl

连接参数从环境变量读取，避免把密码写进仓库：
    P2_HOST, P2_PORT, P2_USER, P2_PASS（或 P2_KEY 指定私钥路径）
"""
import os
import pathlib
import sys

import paramiko

HOST = os.environ.get("P2_HOST", "connect.westx.seetacloud.com")
PORT = int(os.environ.get("P2_PORT", "46939"))
USER = os.environ.get("P2_USER", "root")
PASS = os.environ.get("P2_PASS")
KEY = os.environ.get("P2_KEY")


def connect() -> paramiko.SSHClient:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kw = dict(hostname=HOST, port=PORT, username=USER, timeout=25,
              banner_timeout=30, auth_timeout=30)
    if KEY:
        kw["key_filename"] = KEY
        kw["look_for_keys"] = False
        kw["allow_agent"] = False
    else:
        kw["password"] = PASS
        kw["look_for_keys"] = False
        kw["allow_agent"] = False
    c.connect(**kw)
    return c


def run(cmd: str, timeout: int = 600, quiet: bool = False) -> int:
    c = connect()
    chan = c.get_transport().open_session()
    chan.settimeout(timeout)
    chan.set_combine_stderr(True)  # 关键：python -V / nvcc -V 都写 stderr
    chan.exec_command(cmd)
    try:
        for line in iter(chan.makefile("r", -1).readline, ""):
            if not quiet:
                sys.stdout.write(line)
                sys.stdout.flush()
    except Exception as e:
        print(f"[stream error] {e}")
    rc = chan.recv_exit_status()
    c.close()
    return rc


def put(local: str, remote: str) -> None:
    """上传。SFTP 不可用时自动回退到 base64-over-exec（某些环境 SFTP 子系统被裁掉）。"""
    local_p = pathlib.Path(local)
    files: list[tuple[pathlib.Path, str]] = []
    if local_p.is_dir():
        for p in sorted(local_p.rglob("*")):
            if p.is_file():
                rel = p.relative_to(local_p).as_posix()
                files.append((p, f"{remote.rstrip('/')}/{rel}"))
    else:
        files.append((local_p, remote))

    try:
        c = connect()
        sftp = c.open_sftp()
        for src, dst in files:
            _makedirs(sftp, str(pathlib.PurePosixPath(dst).parent))
            sftp.put(str(src), dst)
            print(f"  ↑ {dst}")
        sftp.close()
        c.close()
        return
    except Exception as e:  # noqa: BLE001
        print(f"[sftp 不可用: {type(e).__name__}: {e}] 回退 base64/exec")

    import base64
    for src, dst in files:
        b64 = base64.b64encode(src.read_bytes()).decode()
        parent = str(pathlib.PurePosixPath(dst).parent)
        cmd = f"mkdir -p {parent} && printf %s '{b64}' | base64 -d > {dst} && wc -c {dst}"
        if run(cmd, timeout=300) != 0:
            raise SystemExit(f"上传失败: {dst}")
        print(f"  ↑ {dst} (b64)")


def get(remote: str, local: str) -> None:
    c = connect()
    sftp = c.open_sftp()
    pathlib.Path(local).parent.mkdir(parents=True, exist_ok=True)
    sftp.get(remote, local)
    print(f"  ↓ {local}")
    sftp.close()
    c.close()


def _makedirs(sftp, path: str) -> None:
    if path in ("", "."):
        return
    parts, cur = path.strip("/").split("/"), ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    op = sys.argv[1]
    if op == "exec":
        sys.exit(run(sys.argv[2], timeout=int(os.environ.get("P2_TIMEOUT", "600"))))
    elif op == "put":
        put(sys.argv[2], sys.argv[3])
    elif op == "get":
        get(sys.argv[2], sys.argv[3])
    else:
        print(f"unknown op {op}")
        sys.exit(2)
