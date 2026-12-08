import contextlib
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import time
import uuid

ROOT=Path(os.environ.get("GSM8K_PROJECT_ROOT",Path(__file__).resolve().parents[1]))
MODELS={"teacher":"Qwen2.5-7B-Instruct","0.5B":"Qwen2.5-0.5B","1.5B":"Qwen2.5-1.5B"}
SETS=("val","test","platinum","gsm_plus","svamp")
NUMBER=re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CALCULATOR=re.compile(r"<<[^>]*>>")
STEP_GROUPS=("1–2","3","4","5","6+")


def root_path(smoke=False):
    return ROOT/"smoke" if smoke else ROOT


def init_dirs(root):
    for name in ("data/raw","data/splits","data/teacher_samples","data/processed","outputs/tables",
                 "outputs/figures","outputs/preds","outputs/logs/csv","outputs/models","report"):
        (Path(root)/name).mkdir(parents=True,exist_ok=True)


def model_path(model):
    return str(ROOT/"assets/models"/MODELS[model])


def parse_gold(value,gsm=False):
    if gsm:
        value=str(value).rsplit("####",1)
        if len(value)!=2:
            raise ValueError("GSM8K reference answer has no #### delimiter")
        value=value[1]
    number=float(re.sub(r"[,\s]","",str(value)))
    if not math.isfinite(number):
        raise ValueError("Non-finite reference answer")
    return number


def parse_prediction(text):
    if "####" in text:
        match=NUMBER.search(text.rsplit("####",1)[1])
        value=match.group() if match else None
    else:
        matches=NUMBER.findall(text)
        value=matches[-1] if matches else None
    if value is None:
        return None
    number=float(value.replace(",",""))
    return number if math.isfinite(number) else None


def is_correct(pred,gt):
    return pred is not None and abs(pred-gt)<1e-4


def format_number(n):
    return str(int(n)) if float(n).is_integer() else str(float(n))


def clean_human(solution):
    answer=parse_gold(solution,gsm=True)
    prefix=CALCULATOR.sub("",solution.rsplit("####",1)[0]).rstrip()
    return (prefix+"\n" if prefix else "")+f"#### {format_number(answer)}"


def step_group(n):
    if n==0:
        return None
    if n<=2:
        return STEP_GROUPS[0]
    if n>=6:
        return STEP_GROUPS[-1]
    return str(n)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def atomic_text(path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w",encoding="utf-8") as stream:
            yield stream
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path,value):
    with atomic_text(path) as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2)
        stream.write("\n")


def write_jsonl(path,rows):
    with atomic_text(path) as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def _append_unique(path,text,key=None):
    with path.open("a+",encoding="utf-8") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        stream.seek(0)
        lines=stream.read()
        if not lines:
            stream.write(f"# {path.stem}\n")
        if key is None or key not in lines:
            stream.write(text+"\n")
            stream.flush()


def add_decision(root,problem,action,reason):
    path=Path(root)/"outputs/decisions.md"
    path.parent.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    key=f" — {problem} — {action} — {reason}"
    _append_unique(path,f"- {now}{key}",key)


def log_event(root,message):
    path=Path(root)/"outputs/run_log.md"
    path.parent.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    job=os.environ.get("SLURM_JOB_ID","development")
    _append_unique(path,f"- {now} [job {job}] {message}")


def test_answer_parse():
    assert parse_gold("calc <<1+1=2>>\n####  1,250.5 ",True)==1250.5
    assert parse_gold(" -2,009.25 ")==-2009.25
    assert parse_prediction("3 then -4.25")==-4.25
    assert parse_prediction("#### 1\n#### The answer is -2,100.5; 4")==-2100.5
    assert parse_prediction("5\n#### No answer")==None
    assert parse_prediction("nothing")==None
    assert parse_prediction("before 234\n#### answer 1,250 units")==1250
    assert parse_prediction("#### -1,000")==-1000
    assert is_correct(1.00001,1) and not is_correct(1.001,1) and not is_correct(None,1)
    assert clean_human("2 + 5 = <<2+5=7>>7\n#### 7")=="2 + 5 = 7\n#### 7"
    assert clean_human("#### 1,000.00")=="#### 1000"
    assert step_group(0) is None and step_group(1)=="1–2" and step_group(6)=="6+"


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.parse_args()
    test_answer_parse()
    print("answer parse tests passed")

