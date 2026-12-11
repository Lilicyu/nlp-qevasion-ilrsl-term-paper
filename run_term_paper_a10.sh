#!/usr/bin/env bash
set -euo pipefail

echo "================ 1. 检查 GPU 与环境 ================"
nvidia-smi || true
python3 --version

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "================ 2. 安装/校验依赖包 ================"
pip install -q -U "transformers>=4.41.0" "datasets>=2.19.0" "accelerate>=0.30.0" \
    "scikit-learn>=1.4.0" "scipy>=1.11.0" "sentencepiece" "protobuf" "pyyaml" "pandas" "tqdm" "matplotlib" "seaborn"

echo "================ 3. 一键启动期末大作业全套 A10 实验（支持断点续跑） ================"
python3 -m term_paper.run_term_paper_cloud --use_mirror

echo "================ 4. 完成！请下载 term_paper_results_a10.zip 回本地 ================"
ls -lh term_paper_results_a10.zip
