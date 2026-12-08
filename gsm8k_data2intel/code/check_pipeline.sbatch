#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
"$GSM8K_PYTHON" - <<'PY'
import ast
from pathlib import Path
for path in sorted(Path("code").glob("*.py")):
    ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
print("all source parses")
PY
for code in 01_data 02_quality 03_select_student 04_teacher_generate 05_build_datasets 06_train_sft 07_run_grid 08_evaluate 09_stats 10_error_analysis 11_plots 12_report; do
    "$GSM8K_PYTHON" -u "code/$code.py" --help >/dev/null
done
"$GSM8K_PYTHON" code/common.py --smoke
touch code/PIPELINE_READY
