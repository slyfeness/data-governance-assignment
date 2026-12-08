#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
repo=Qwen/Qwen2.5-7B-Instruct
file=model-00001-of-00004.safetensors
rev=a09a35458c702b33eeacc393d103063234e8bc28
m="https://modelscope.cn/api/v1/models/$repo/repo?Revision=master&FilePath=$file"
h="https://hf-mirror.com/$repo/resolve/$rev/$file"
for mirror in m h; do
  (
  set +e
  curl --noproxy '*' --proto '=https' --proto-redir '=https' --connect-timeout 8 --max-time 35 --range 7340032-9437183 -sSL --fail --max-filesize 2200000 -o /dev/null \
    -w "$mirror http=%{http_code} bytes=%{size_download} rate=%{speed_download} ip=%{remote_ip} time=%{time_total}\n" "${!mirror}"
  ) &
done
wait
