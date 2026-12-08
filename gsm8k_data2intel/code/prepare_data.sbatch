#!/bin/bash
set -euo pipefail
umask 077
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
for tries in $(seq 1 120); do
    [[ -f assets/ENV_READY ]] && break
    sleep 5
done
test -f assets/ENV_READY
"$GSM8K_PYTHON" -u code/01_data.py --download-only
touch assets/DATA_READY
