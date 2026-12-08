#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
repo=Qwen/Qwen2.5-7B-Instruct
file=model-00001-of-00004.safetensors
for host in modelscope.cn www.modelscope.cn; do
  for kind in api resolve; do
    case "$kind" in
      api) url="https://$host/api/v1/models/$repo/repo?Revision=master&FilePath=$file";;
      resolve) url="https://$host/models/$repo/resolve/master/$file";;
    esac
    (
    curl --noproxy '*' --http1.1 --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 55 \
      --range 23068672-24117247 -sSL --fail --max-filesize 1100000 -o /dev/null \
      -w "$host $kind http=%{http_code} bytes=%{size_download} rate=%{speed_download} ip=%{remote_ip} time=%{time_total}\n" "$url"
    ) &
  done
done
wait
