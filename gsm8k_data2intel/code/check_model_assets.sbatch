#!/bin/bash
set -euo pipefail
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$GSM8K_PYTHON" - <<'PY'
import ast, hashlib, sys
from pathlib import Path
sys.path.insert(0,"code")
from common import model_path, read_jsonl
from transformers import AutoTokenizer, AutoModelForCausalLM
from vllm import LLM, SamplingParams
from inference import TEACHER_TEMPLATE, EVAL_STOPS
tokenizers=[]
for name in ("0.5B","1.5B"):
    t=AutoTokenizer.from_pretrained(model_path(name),local_files_only=True)
    tokenizers.append(t)
assert tokenizers[0].get_vocab()==tokenizers[1].get_vocab()
assert tokenizers[0].eos_token_id==tokenizers[1].eos_token_id
for q in read_jsonl(Path("smoke/data/splits/train_pool.jsonl")):
    assert tokenizers[0](q["question"])["input_ids"]==tokenizers[1](q["question"])["input_ids"]
    assert '{question}' not in TEACHER_TEMPLATE.format(question=q["question"])
assert EVAL_STOPS==["\nQuestion:","\n\nQuestion:"]
for path in Path("code").glob("*.py"):
    ast.parse(path.read_text(encoding="utf-8"),filename=str(path))
print("vLLM, transformers and both base tokenizers validated; no model loaded or generated")
PY
