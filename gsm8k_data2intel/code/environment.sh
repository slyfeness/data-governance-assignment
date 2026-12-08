#!/bin/bash
export GSM8K_PROJECT_ROOT="/file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel"
export GSM8K_PYTHON="$GSM8K_PROJECT_ROOT/assets/venv/bin/python"
export GSM8K_SHARED_PYTHON="/file_storage01/home/weiyu/lanyi/envs/successful_phase05_20261007/bin/python"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_ENDPOINT=https://hf-mirror.com HF_HOME="$GSM8K_PROJECT_ROOT/assets/hf" HF_HUB_DISABLE_XET=1
export HF_DATASETS_CACHE="$HF_HOME/datasets" HF_HUB_ETAG_TIMEOUT=15 HF_HUB_DOWNLOAD_TIMEOUT=90
export XDG_CACHE_HOME="$GSM8K_PROJECT_ROOT/assets/cache" VLLM_CACHE_ROOT="$GSM8K_PROJECT_ROOT/assets/vllm"
export TORCHINDUCTOR_CACHE_DIR="$GSM8K_PROJECT_ROOT/assets/torchinductor" MPLCONFIGDIR="$GSM8K_PROJECT_ROOT/assets/matplotlib"
export PIP_CACHE_DIR="$GSM8K_PROJECT_ROOT/assets/pip" TMPDIR="$GSM8K_PROJECT_ROOT/assets/tmp"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export no_proxy='*' NO_PROXY='*'
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR"
