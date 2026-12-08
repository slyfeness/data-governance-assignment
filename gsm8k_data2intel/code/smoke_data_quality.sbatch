#!/bin/bash
set -euo pipefail
umask 077
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$GSM8K_PYTHON" -u code/01_data.py --smoke
wc -l smoke/data/splits/*.jsonl
"$GSM8K_PYTHON" -u code/02_quality.py --smoke
cat smoke/outputs/tables/quality_summary.csv
"$GSM8K_PYTHON" - <<'PY'
from collections import Counter
from pathlib import Path
import json
x=json.loads(Path("smoke/data/splits/gsm_plus_unscorable.json").read_text())
print({k:x[k] for k in ("official_selected_rows","scorable_rows")})
print(Counter(str(row["raw_gold"]) for row in x["excluded"]))
print("rational converted",len(x["rational_labels_converted_to_float"]))
PY
