"""核对 pp 模式用的深度场与 tool 模式用的深度图是否同源。

上游 icl_qwen4b_pp_rde.py 的 depth_pp 来自官方 depth PNG：
    depth_img = cv2.imread(path, GRAYSCALE); depth_norm = depth_img / 255.0
我们 46_run_depth.py 的 pp 用的是 data/hardblink/depth/blink{n}/{qid}_depth.npy。
本脚本比对两者：形状、归一化后逐像素差异、以及「argmax patch 是否一致」。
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
import glob, json, os
import numpy as np
import cv2
from PIL import Image

HB = "/root/autodl-tmp/p2/data/hardblink/depth"
res = []
for split in (3, 4, 5):
    npys = sorted(glob.glob(HB + "/blink%d/*_depth.npy" % split))
    pngs = sorted(glob.glob(HB + "/blink%d/*_depth.png" % split))
    res.append({"split": split, "npy": len(npys), "png": len(pngs),
                "sample_npy": [os.path.basename(x) for x in npys[:3]],
                "sample_png": [os.path.basename(x) for x in pngs[:3]]})
    for p in npys[:5]:
        qid = os.path.basename(p).replace("_depth.npy", "")
        png = HB + "/blink%d/%s_depth.png" % (split, qid)
        if not os.path.exists(png):
            res.append({"split": split, "qid": qid, "err": "no png"})
            continue
        a = np.load(p).astype(np.float32)
        b = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        if b is None:
            res.append({"split": split, "qid": qid, "err": "png unreadable"})
            continue
        b = b.astype(np.float32) / 255.0
        # npy 可能已归一化到 0-1，也可能是 0-255
        a_n = a / 255.0 if a.max() > 1.5 else a
        if a_n.shape != b.shape:
            b2 = cv2.resize(b, (a_n.shape[1], a_n.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
        else:
            b2 = b
        diff = float(np.mean(np.abs(a_n - b2)))
        corr = float(np.corrcoef(a_n.ravel(), b2.ravel())[0, 1])
        # 10x10 patch 均值序列是否同序
        def patch_means(x):
            h, w = x.shape
            m = np.zeros((10, 10), np.float32)
            for i in range(10):
                for j in range(10):
                    m[i, j] = x[i*h//10:(i+1)*h//10, j*w//10:(j+1)*w//10].mean()
            return m
        ma, mb = patch_means(a_n), patch_means(b2)
        same_top = int(np.argmax(ma)) == int(np.argmax(mb))
        res.append({"split": split, "qid": qid, "shape_npy": list(a.shape),
                    "shape_png": list(b.shape), "npy_min": float(a_n.min()),
                    "npy_max": float(a_n.max()), "mae": round(diff, 4),
                    "corr": round(corr, 4), "same_argmax_patch": bool(same_top),
                    "argmax_a": int(np.argmax(ma)), "argmax_b": int(np.argmax(mb))})
print("@@JSON@@" + json.dumps(res))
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
    with sftp.file("/tmp/p2_dchk.py", "w") as fh:
        fh.write(REMOTE)
    sftp.close()
    ch = c.get_transport().open_session()
    ch.settimeout(300)
    ch.set_combine_stderr(True)
    ch.exec_command("cd /root/autodl-tmp/p2 && /root/miniconda3/bin/python /tmp/p2_dchk.py")
    txt = ch.makefile("r", -1).read()
    if isinstance(txt, bytes):
        txt = txt.decode("utf-8", "replace")
    c.close()
    ln = [l for l in txt.splitlines() if l.startswith("@@JSON@@")]
    if not ln:
        print(txt[-2000:])
        return 1
    for r in json.loads(ln[0][len("@@JSON@@"):]):
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
