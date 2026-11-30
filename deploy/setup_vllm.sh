#!/bin/bash
# 独立 vLLM 环境（绝不碰生产 conda 环境）
set -x
PY=/root/miniconda3/bin/python
ENV=/root/autodl-tmp/vllm_env
rm -rf /root/vllm_env
$PY -m venv "$ENV"
"$ENV/bin/pip" install -q -U pip
"$ENV/bin/pip" install vllm==0.31.0
echo "INSTALL_RC=$?"
"$ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "DONE"
