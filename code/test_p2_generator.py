"""P² 生成器的可证伪单测。

每个断言都对应上游实现里的一个具体行为（含若干反直觉的细节），
目的是保证"文本块格式"与论文/上游逐字一致 —— 模型对这个格式极其敏感。

运行：  G:\\P2_Repro\\venv\\Scripts\\python.exe -m pytest -q
"""
import re

import numpy as np
import pytest

import p2_generator as pp


# ---------- T1 网格切分与中心归一化 ----------
def test_grid_ids_and_centers():
    """10x10 网格在 1000x1000 图上：100 个 patch，首 [49,49]，末 [949,949]。

    注意中心用的是 (x0+x1-1)//2，不是浮点中点 —— 所以 1000 宽、10 格时
    中心是 49 而不是 50，末格是 949 而不是 950。这是上游的真实行为。
    """
    depth = np.linspace(0, 1, 1000 * 1000, dtype=np.float32).reshape(1000, 1000)
    text, prog = pp.emit_perception_program(
        modality="depth", field=depth, grid=(10, 10), add_relations=False)

    assert len(prog["items"]) == 100
    assert [it["p"] for it in prog["items"]] == list(range(1, 101))
    assert prog["items"][0]["c"] == [49, 49]
    assert prog["items"][-1]["c"] == [949, 949]
    assert prog["grid"] == {"rows": 10, "cols": 10}


# ---------- T2 深度读数格式 ----------
def test_depth_readout_is_min_max_4sigfig():
    """r 是 [min, max]，格式化为 4 位有效数字。"""
    depth = np.zeros((10, 10), dtype=np.float32)
    depth[0:5, 0:5] = 0.123456
    depth[0, 0] = 0.5678912

    text, prog = pp.emit_perception_program(
        modality="depth", field=depth, grid=(2, 2), add_relations=False)

    assert prog["items"][0]["r"] == [pytest.approx(0.123456, abs=1e-6),
                                     pytest.approx(0.5678912, abs=1e-6)]
    assert "r: [0.1235, 0.5679]" in text
    # 说明文字的语义方向不能反
    assert "0 (items in the back) and 1 (items in the front)" in text


# ---------- T3 光流符号判据 ----------
def test_flow_sign_convention():
    """mean(u) >= 0 -> right；mean(u) < 0 -> left。全部 100 格一致。"""
    pos = np.ones((100, 100, 2), dtype=np.float32)
    text_pos, _ = pp.emit_perception_program(
        modality="flow", field=pos, grid=(10, 10), add_relations=False)
    assert text_pos.count("r: right") == 100
    assert text_pos.count("r: left") == 0

    neg = -np.ones((100, 100, 2), dtype=np.float32)
    text_neg, _ = pp.emit_perception_program(
        modality="flow", field=neg, grid=(10, 10), add_relations=False)
    assert text_neg.count("r: left") == 100

    # 恰好 0 的边界按 right 处理
    zero = np.zeros((100, 100, 2), dtype=np.float32)
    text_zero, _ = pp.emit_perception_program(
        modality="flow", field=zero, grid=(10, 10), add_relations=False)
    assert text_zero.count("r: right") == 100


# ---------- T4 关系生成 + relation_cap 的隐性行为 ----------
def test_depth_relations_and_cap_quirk():
    """4 邻域、tau 门限；且 relation_cap=0 时因为 cap 检查在 append 之后，
    仍然会残留 1 条关系（上游的真实行为，复现时必须记录）。"""
    depth = np.zeros((10, 10), dtype=np.float32)
    depth[0:5, 0:5] = 0.9     # p1 近
    depth[0:5, 5:10] = 0.1    # p2 远
    depth[5:10, 0:5] = 0.9    # p3 近
    depth[5:10, 5:10] = 0.1   # p4 远

    text_full, prog_full = pp.emit_perception_program(
        modality="depth", field=depth, grid=(2, 2),
        add_relations=True, tau=0.15, relation_cap=1000)
    assert len(prog_full["relations"]) == 2
    assert ["p=1", "in_front_of", "p=2"] in prog_full["relations"]
    assert ["p=3", "in_front_of", "p=4"] in prog_full["relations"]
    assert "relations:" in text_full

    _, prog_cap0 = pp.emit_perception_program(
        modality="depth", field=depth, grid=(2, 2),
        add_relations=True, tau=0.15, relation_cap=0)
    assert len(prog_cap0["relations"]) == 1, "cap=0 仍会留下 1 条 —— 上游行为，勿'修'"


# ---------- T5 对应点归一化 ----------
def test_correspondence_normalization():
    field = {
        "kpts0": np.array([[320.0, 240.0], [0.0, 0.0]], dtype=np.float32),
        "kpts1": np.array([[128.0, 96.0], [640.0, 480.0]], dtype=np.float32),
        "W1": 640, "H1": 480, "W2": 640, "H2": 480,
    }
    text, prog = pp.emit_perception_program(modality="correspondence", field=field)
    assert prog["items"][0]["c"] == [500, 500]
    assert prog["items"][0]["r"] == [200, 200]
    assert prog["items"][1]["r"] == [1000, 1000]
    for it in prog["items"]:
        for v in it["c"] + it["r"]:
            assert 0 <= v <= 1000
    assert "granularity: keypoint" in text


def test_correspondence_zero_matches_does_not_crash():
    """上游这里会 UnboundLocalError；移植版必须能产出合法的空块。"""
    field = {
        "kpts0": np.zeros((0, 2), dtype=np.float32),
        "kpts1": np.zeros((0, 2), dtype=np.float32),
        "W1": 640, "H1": 480, "W2": 640, "H2": 480,
    }
    text, prog = pp.emit_perception_program(modality="correspondence", field=field)
    assert prog["items"] == []
    assert text.startswith("<perceptionprogram>")
    assert text.endswith("</perceptionprogram>")


# ---------- T6 目标检测字段序 ----------
def test_object_detection_field_order():
    dets = [
        {"label": "cup", "confidence": 0.91234, "bbox": [10, 20, 110, 220]},
        {"label": "box", "confidence": 0.45678, "bbox": [0, 0, 1000, 1000]},
    ]
    text, prog = pp.emit_perception_program(
        modality="object-detection", field=dets)

    assert prog["items"][0] == {"p": 1, "c": [10, 20, 110, 220],
                                "r": pytest.approx(0.91234), "b": "cup"}
    assert "r: 0.9123" in text and "r: 0.4568" in text
    assert 'b: "cup"' in text

    block = text.split("items:")[1]
    fields = re.findall(r"^    (\w):", block, flags=re.M)
    assert fields[:4] == ["c", "r", "b", "c"], fields
