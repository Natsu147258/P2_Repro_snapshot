#!/usr/bin/env python3
"""从 ModelScope 拉 InternVL3.5 MPO 权重。

背景：HF 上这个权重走 Xet 存储，302 到 cas-bridge.xethub.hf.co，云机对该域名不可达
（curl 8s 超时 http_code=000），hf-mirror 因此下不动。ModelScope 有同一份 MPO 仓库。
"""
import sys
import os
import pathlib

from modelscope.hub.snapshot_download import snapshot_download

REPOS = {
    "2b": ("OpenGVLab/InternVL3_5-2B-MPO", "OpenGVLab--InternVL3_5-2B-MPO"),
    "4b": ("OpenGVLab/InternVL3_5-4B-MPO", "OpenGVLab--InternVL3_5-4B-MPO"),
}

tag = sys.argv[1]
repo, dirname = REPOS[tag]
dst = pathlib.Path("/root/autodl-tmp/p2/data/models/ivl/models") / dirname / "snapshots" / "master"
dst.mkdir(parents=True, exist_ok=True)

print(f"[{tag}] {repo} -> {dst}", flush=True)
p = snapshot_download(
    repo,
    local_dir=str(dst),
    ignore_file_pattern=[r".*\.pth", r".*\.gguf", r".*\.md"],
)
print("DONE", p, flush=True)

# 打印体积，便于核对是否完整
total = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
print(f"SIZE {total/2**30:.2f} GiB", flush=True)
