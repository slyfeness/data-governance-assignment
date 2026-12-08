#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
for root in /file_storage01/home/weiyu/lanyi /persist_data/home/weiyu/lanyi; do
  find "$root" -maxdepth 9 \( -path '*/gsm8k_data2intel' -o -path '*/lib/python3.11/site-packages' -o -name '.git' \) -prune -o \( -iname '*qwen2.5-7b*' -o -iname 'models--qwen--qwen2.5-1.5b*' -o -iname 'models--qwen--qwen2.5-0.5b*' \) -print
done
