#!/bin/bash
set -euo pipefail
umask 077
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
for host in modelscope.cn hf-mirror.com; do
  curl --noproxy '*' --proto '=https' -fsS -o /dev/null --max-time 20 -w "$host direct %{remote_ip} %{http_code}\n" "https://$host/"
done
"$GSM8K_SHARED_PYTHON" -m venv --without-pip assets/venv
base=$("$GSM8K_SHARED_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base" > assets/venv/lib/python3.11/site-packages/gsm8k_cuda.pth
"$GSM8K_PYTHON" -m pip --isolated install --index-url https://mirrors.aliyun.com/pypi/simple/ --disable-pip-version-check datasketch seaborn
"$GSM8K_PYTHON" -m pip freeze > requirements.txt
"$GSM8K_PYTHON" code/common.py --smoke
"$GSM8K_PYTHON" -c 'from importlib.metadata import version; print({x:version(x) for x in ("torch","transformers","vllm","datasets","accelerate","datasketch","pandas","numpy","scipy","matplotlib","seaborn","tqdm")})'
touch assets/ENV_READY
"$GSM8K_PYTHON" code/prepare_assets.py
touch assets/MODELS_READY
