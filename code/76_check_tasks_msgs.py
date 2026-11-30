"""本地校验 74_run_tasks_qwen 的 4 任务 × 3 模式 messages 构造（不需要 GPU）。"""
import importlib.util
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

spec = importlib.util.spec_from_file_location("m", ROOT / "code" / "74_run_tasks_qwen.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

for task, cfg in m.TASKS.items():
    df = pd.read_parquet(m.PARQ / f"{task}_val.parquet")
    pp_map = m.load_pp_map(task)
    row = df.iloc[0]
    idx = str(row["idx"])
    sample = {"idx": idx, "prompt": str(row["prompt"]),
              "question": str(row["question"]), "image_1": m.to_pil(row["image_1"])}
    if cfg["nimg"] >= 2:
        sample["image_2"] = m.to_pil(row["image_2"])
    if cfg["nimg"] >= 3:
        sample["image_3"] = m.to_pil(row["image_3"])

    for mode in ("pp", "tool", "standard"):
        if mode == "pp":
            pp = pp_map.get(idx)
            assert pp, f"{task} 缺 P²"
            msgs = (m.build_viscorr_pp(sample, pp) if task == "Visual_Correspondence"
                    else m.load_fn(*cfg["pp"])(sample, pp))
        elif mode == "tool":
            msgs = m.build_tool_msgs(task, sample, m.load_tool_imgs(task, idx))
        else:
            msgs = (m.build_viscorr_std(sample) if task == "Visual_Correspondence"
                    else m.load_fn(*cfg["std"])(sample))
        nimg = sum(1 for c in msgs[1]["content"] if c["type"] == "image")
        txt = "".join(c["text"] for c in msgs[1]["content"] if c["type"] == "text")
        print(f"{task:24s} {mode:9s} imgs={nimg} "
              f"sys={len(msgs[0]['content'][0]['text']):5d} user_text={len(txt):5d} "
              f"has_pp={'<perceptionprogram>' in txt}")
print("ALL OK")
