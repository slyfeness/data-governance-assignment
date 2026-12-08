#!/bin/bash
set -euo pipefail
umask 077
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
test -f assets/ENV_READY
"$GSM8K_PYTHON" code/prepare_assets.py
touch assets/MODELS_READY
