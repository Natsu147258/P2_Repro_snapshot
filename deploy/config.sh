#!/usr/bin/env bash
# 全局配置：只改这一个文件
# 机器：AutoDL / RTX 3090 24G / CUDA 12.1 / Python 3.10.8

export WORK=/root/autodl-tmp/p2
export DATA=$WORK/data
export MODELS=$DATA/models
export HF_HOME=$DATA/hf
export HF_ENDPOINT=https://hf-mirror.com          # HF 直连超时，走镜像
export HF_HUB_ENABLE_HF_TRANSFER=0
export PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export TORCH_INDEX=https://download.pytorch.org/whl/cu121

# 镜像里自带 torch 2.1.2+cu121；升级到 2.4.1 以匹配 transformers 4.57 与 flash-attn 2.7
export TORCH_VER=2.4.1
export TV_VER=0.19.1

export PY=/root/miniconda3/bin/python
export PIP="$PY -m pip"

# 复刻用的模型（三个开源）
export QWEN_MODEL=Qwen/Qwen3-VL-4B-Instruct
export IVL_4B=OpenGVLab/InternVL3_5-4B
export IVL_2B=OpenGVLab/InternVL3_5-2B

mkdir -p "$WORK" "$DATA" "$MODELS" "$HF_HOME" "$WORK/results" "$WORK/logs"
