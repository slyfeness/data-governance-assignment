#!/bin/bash
set -euo pipefail
umask 077
cd /file_storage01/home/weiyu/lanyi/projects/gsm8k_data2intel
source code/environment.sh

if [[ -z ${SLURM_JOB_ID:-} ]]; then
    options=()
    deps=${GSM8K_PREP_JOBS:-}
    if [[ -z "$deps" ]]; then
        if [[ ! -f assets/MODELS_READY ]]; then
            if [[ -f assets/ENV_READY ]]; then prep=code/resume_models.sbatch
            else prep=code/prepare_environment.sbatch
            fi
            deps=$(sbatch --parsable -p gre -A professors -c 12 --mem=16G --time=03:30:00 --job-name=gsm8k-assets \
                --output="$PWD/outputs/logs/assets-%j.log" "$prep")
            deps=${deps%%;*}
        fi
        if [[ ! -f assets/DATA_READY ]]; then
            datajob=$(sbatch --parsable -p gre -A professors -c 4 --mem=8G --time=01:30:00 --job-name=gsm8k-data \
                --output="$PWD/outputs/logs/data-%j.log" code/prepare_data.sbatch)
            deps="${deps:+$deps:}${datajob%%;*}"
        fi
    fi
    if [[ -n "$deps" ]]; then options+=(--dependency="afterok:$deps"); fi
    exec sbatch --parsable -p gre -A professors -N 1 -n 1 -c 24 --mem=384G --gres=gpu:4 --time=48:00:00 \
        --job-name=gsm8k-data2intel --output="$PWD/outputs/logs/workflow-%j.log" "${options[@]}" "$PWD/run_all.sh" "$@"
fi

only_smoke=0
if [[ ${1:-} == --smoke ]]; then only_smoke=1; shift; fi
if [[ $# != 0 ]]; then printf 'unexpected arguments\n' >&2; exit 2; fi
test -f assets/ENV_READY
test -f assets/MODELS_READY
test -f assets/DATA_READY
test -f code/PIPELINE_READY
test -s requirements.txt
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec 9>outputs/workflow.lock
flock -n 9
mkdir -p outputs/state smoke/outputs/state
stamp() { date -u +'%Y-%m-%dT%H:%M:%SZ'; }
notice() { printf '%s %s\n' "$(stamp)" "$*"; }
trap 'rc=$?; if [[ "$rc" != 0 ]]; then notice "workflow failed at line $LINENO exit=$rc"; fi; exit "$rc"' EXIT
nvidia-smi | tee "outputs/logs/nvidia-smi-${SLURM_JOB_ID}.txt"
"$GSM8K_PYTHON" - <<'PY'
from pathlib import Path
import importlib.metadata, json, os, platform, torch
import sys
sys.path.insert(0,"code")
from common import write_json
devices=[{"label":torch.cuda.get_device_name(i),"memory_bytes":torch.cuda.get_device_properties(i).total_memory}
         for i in range(torch.cuda.device_count())]
print(devices)
if len(devices)!=4 or any("A800" not in d["label"] or d["memory_bytes"]<78*10**9 for d in devices):
    raise SystemExit("This job was not allocated four A800 80GB devices")
write_json(Path("outputs")/"environment.json",{"devices":devices,"job":os.environ["SLURM_JOB_ID"],
           "python":platform.python_version(),"cuda":torch.version.cuda,"torch":torch.__version__,
           "vllm":importlib.metadata.version("vllm"),"transformers":importlib.metadata.version("transformers")})
PY

if [[ ! -s outputs/state/wallclock_start_epoch ]]; then date +%s > outputs/state/wallclock_start_epoch; fi

stage() {
    local phase="$1"; shift
    if [[ -s "$state_dir/$phase.ok" ]]; then notice "reuse $mode/$phase"; return; fi
    local logfile="$log_dir/$phase-$SLURM_JOB_ID.log"
    notice "begin $mode/$phase"
    if ! "$@" >>"$logfile" 2>&1; then
        notice "retry $mode/$phase after failure; see $logfile"
        printf '\n- %s job %s %s 初次失败，保留日志并重新执行同一配置（%s）。\n' "$(stamp)" "$SLURM_JOB_ID" "$phase" "$logfile" >>"$work_root/outputs/run_log.md"
        "$@" >>"$logfile" 2>&1
    fi
    stamp > "$state_dir/$phase.ok"
    notice "done $mode/$phase"
}

phase_python() {
    local phase="$1"; shift
    local script="$1"; shift
    stage "$phase" "$GSM8K_PYTHON" -u "code/$script" "${flag[@]}" "$@"
}

maybe_supplement() {
    if [[ -s "$work_root/data/teacher_samples/supplemental_pool.jsonl" ]]; then
        "$GSM8K_PYTHON" -u code/04_teacher_generate.py "${flag[@]}" --supplement
    fi
}

select_mode() {
    mode="$1"
    if [[ "$mode" == smoke ]]; then work_root="$PWD/smoke"; flag=(--smoke); smoke_seeds=(--seeds 1)
    else work_root="$PWD"; flag=(); smoke_seeds=()
    fi
    log_dir="$work_root/outputs/logs"
    state_dir="$work_root/outputs/state"
    mkdir -p "$log_dir" "$state_dir"
}

workflow() {
    phase_python 01_data 01_data.py
    phase_python 02_quality 02_quality.py
    phase_python 03_select_student 03_select_student.py
    phase_python 04_teacher 04_teacher_generate.py
    phase_python 05_prepare 05_build_datasets.py --prepare
    stage 05_supplement maybe_supplement
    phase_python 05_construct 05_build_datasets.py
    phase_python 06_learning_rate 07_run_grid.py lr
    phase_python 07_train_all 07_run_grid.py train "${smoke_seeds[@]}"
    phase_python 08_evaluate_all 07_run_grid.py eval "${smoke_seeds[@]}"
    phase_python 08_evaluate_d0 08_evaluate.py --config D0 --seed 0
    phase_python 08_evaluate_teacher 08_evaluate.py --config TEACHER --seed 0
    phase_python 09_stats 09_stats.py
    phase_python 10_error_analysis 10_error_analysis.py
    phase_python 11_plots 11_plots.py
    phase_python 12_report 12_report.py
}

select_mode smoke
stage 00_answer_unit_tests "$GSM8K_PYTHON" -u code/common.py --smoke
workflow
if [[ "$only_smoke" == 1 ]]; then exit 0; fi
select_mode full
workflow
"$GSM8K_PYTHON" -u code/12_report.py --terminal-summary

