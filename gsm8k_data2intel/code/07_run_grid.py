"""Run the validation-only LR selection and the frozen training/evaluation grid."""
import argparse
import concurrent.futures
import csv
import importlib
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone

from common import add_decision, atomic_text, init_dirs, log_event, read_json, read_jsonl, root_path, write_json


TRAIN = importlib.import_module("06_train_sft")
SETS = ("val", "test", "platinum", "gsm_plus", "svamp")
SEEDS = (1, 2, 3)
BASE_CONFIGS = ("D1", "D2", "D3", "D4", "D5_10", "D5_25", "D5_50", "D6")
GPU_COUNT = 4
LOG_LOCK = threading.Lock()


def write_table(path, rows, fields):
    with atomic_text(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report_run(root, message):
    with LOG_LOCK:
        log_event(root, message)


def run_child(root, device, script, arguments, log_name, smoke):
    code = Path(__file__).resolve().parent
    command = [sys.executable, "-u", str(code / script), *arguments]
    if smoke:
        command.append("--smoke")
    logfile = root / "outputs/logs" / log_name
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    for attempt in (1, 2):
        message = f"{datetime.now(timezone.utc).isoformat()} {script} attempt={attempt} gpu={device}"
        print(f"{log_name}: {message}", flush=True)
        with logfile.open("a", encoding="utf-8") as handle:
            handle.write("\n" + message + "\n")
            handle.flush()
            status = subprocess.call(command, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        if status == 0:
            return
        action = "按相同配置重试" if attempt == 1 else "保留日志并停止当前阶段"
        report_run(root, f"{log_name} 的 {script} 退出码 {status}。{action}。")
    raise RuntimeError(f"{script} failed twice: {logfile}")


def run_queue(tasks, devices, worker):
    queue = Queue()
    for task in tasks:
        queue.put(task)

    def run_device(device):
        results = []
        while True:
            try:
                task = queue.get_nowait()
            except Empty:
                return results
            results.append(worker(device, *task))

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_device, device) for device in devices]
        return [result for future in futures for result in future.result()]


def gpu_devices(smoke):
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [value.strip() for value in raw.split(",") if value.strip()]
    if not os.environ.get("SLURM_JOB_ID") or not devices or len(set(devices)) != len(devices):
        raise RuntimeError("Run under Slurm with explicit, distinct visible GPUs")
    if not smoke and len(devices) != GPU_COUNT:
        raise RuntimeError("The full grid requires four allocated GPUs")
    if len(devices) > GPU_COUNT:
        raise RuntimeError("At most four GPUs are allowed")
    return devices


def expected_splits(root, sets):
    splits = {}
    for name in sets:
        path = root / "data/splits" / f"{name}.jsonl"
        if not path.exists() and name not in ("val", "test"):
            continue
        rows = list(read_jsonl(path))
        by_id = {row["id"]: row["gt"] for row in rows}
        if not by_id or len(by_id) != len(rows):
            raise ValueError(f"Empty split or duplicate ids in {path}")
        splits[name] = by_id
    return splits


def validate_predictions(root, config, seed, expected):
    outputs = {}
    fields = {"id", "output", "pred", "gt", "correct", "format_fail", "truncated", "n_tokens"}
    for name, ids in expected.items():
        path = root / "outputs/preds" / f"{config}_s{seed}_{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = list(read_jsonl(path))
        actual = {row["id"]: row["gt"] for row in rows}
        if actual != ids or len(actual) != len(rows):
            raise ValueError(f"Unexpected id, ground truth, or coverage in {path}")
        if any(fields - row.keys() or type(row["correct"]) is not bool for row in rows):
            raise ValueError(f"Malformed prediction row in {path}")
        outputs[name] = rows
    return outputs


def final_path(root, config, seed):
    return root / "outputs/models" / f"{config}_s{seed}" / "final"


def train_one(root, device, config, seed, lr, smoke, dataset=None):
    args = ["--config", config, "--seed", str(seed), "--lr", str(lr)]
    if dataset is not None:
        args.extend(["--dataset", dataset])
    run_child(root, device, "06_train_sft.py", args, f"{config}_s{seed}.log", smoke)
    return read_json(root / "outputs/logs" / f"{config}_s{seed}.metrics.json")


def evaluate_one(root, device, config, seed, expected, smoke, prune=False):
    model = final_path(root, config, seed)
    try:
        outputs = validate_predictions(root, config, seed, expected)
    except FileNotFoundError:
        if not model.is_dir():
            raise FileNotFoundError(f"No final model for unfinished evaluation: {model}") from None
        arguments = ["--config", config, "--seed", str(seed), "--model", str(model), "--sets", *expected]
        run_child(root, device, "08_evaluate.py", arguments, f"{config}_s{seed}_eval.log", smoke)
        outputs = validate_predictions(root, config, seed, expected)
    if prune and seed != 1 and model.exists():
        if model.is_symlink() or model.resolve().parent.parent != (root / "outputs/models").resolve():
            raise ValueError(f"Refusing to remove unexpected model path {model}")
        if not (model / "training_metrics.json").is_file():
            raise ValueError(f"Refusing to remove unrecognised model {model}")
        shutil.rmtree(model)
        report_run(root, f"{config} seed {seed} 的全部评估集逐题文件已校验，已清理其最终权重。")
    return outputs


def select_lr(root, devices, smoke):
    expected = expected_splits(root, ["val"])
    candidates = (("LR_1e-5", 1e-5), ("LR_2e-5", 2e-5))

    def trial(device, config, lr):
        if not final_path(root, config, 1).is_dir():
            train_one(root, device, config, 1, lr, smoke, dataset="D1_human")
        preds = evaluate_one(root, device, config, 1, expected, smoke)["val"]
        return {
            "config": config,
            "learning_rate": lr,
            "val_n": len(preds),
            "val_correct": sum(row["correct"] for row in preds),
            "val_accuracy": sum(row["correct"] for row in preds) / len(preds),
        }

    rows = sorted(run_queue(candidates, devices, trial), key=lambda row: row["learning_rate"])
    chosen = max(rows, key=lambda row: (row["val_correct"], -row["learning_rate"]))
    for row in rows:
        row["selected"] = row is chosen
    write_table(root / "outputs/tables/learning_rate_selection.csv", rows, list(rows[0]))
    receipt = {"lr": chosen["learning_rate"], "selected_lr": chosen["learning_rate"], "trials": rows}
    path = root / "outputs/lr.json"
    previous = read_json(path) if path.is_file() else None
    if previous is not None and previous != receipt:
        raise RuntimeError("New values differ from the frozen learning-rate decision")
    write_json(path, receipt)
    if previous is None:
        accuracy = "、".join(
            f"{row['learning_rate']:g} 得 {row['val_correct']}/{row['val_n']}"
            for row in rows
        )
        add_decision(
            root,
            "训练学习率",
            f"冻结为 {chosen['learning_rate']:g}",
            f"仅用 D1_human、seed 1 的验证集。{accuracy}。平分选 1e-5。",
        )


def training_table(root, mapping):
    logs = root / "outputs/logs"
    rows = [
        read_json(logs / f"{config}_s{seed}.metrics.json")
        for config in mapping
        for seed in SEEDS
        if (logs / f"{config}_s{seed}.metrics.json").is_file()
    ]
    fields = (
        "config", "seed", "student", "dataset", "learning_rate", "train_rows", "val_rows",
        "train_truncated", "val_truncated", "train_boundary_split", "val_boundary_split",
        "global_step", "optimizer_steps", "steps_per_epoch", "epochs", "sequences_seen",
        "supervised_tokens_seen", "micro_batch_size", "effective_batch_size", "max_seq_len",
        "warmup_steps", "optimizer", "gpu", "train_seconds",
    )
    write_table(root / "outputs/tables/training_runs.csv", rows, fields)


def write_val_monitor(root, mapping):
    rows = []
    for config in mapping:
        for seed in SEEDS:
            path = root / "outputs/logs" / f"{config}_s{seed}.metrics.json"
            if path.is_file():
                rows.extend(
                    {"config": config, "seed": seed, **row}
                    for row in read_json(path)["val_history"]
                )
    write_table(root / "outputs/tables/validation_loss.csv", rows, ("config", "seed", "epoch", "step", "val_loss"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lr", "train", "eval"))
    parser.add_argument("--configs", nargs="+", help="Limit training/evaluation to existing frozen configs")
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=list(SEEDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = root_path(args.smoke)
    init_dirs(root)
    devices = gpu_devices(args.smoke)
    if args.phase == "lr":
        if args.configs or args.seeds != list(SEEDS):
            parser.error("The LR phase uses the exact two D1_human trials with seed 1")
        select_lr(root, devices, args.smoke)
        return

    mapping = read_json(root / "data/processed/datasets.json")
    if not set(BASE_CONFIGS).issubset(mapping):
        raise ValueError("The dataset mapping is missing required configs")
    unknown = set(args.configs or ()) - mapping.keys()
    if unknown:
        parser.error(f"Unrecognised config(s): {unknown}")
    configs = list(dict.fromkeys(args.configs or mapping))
    seeds = list(dict.fromkeys(args.seeds))
    expected = expected_splits(root, SETS)
    # Larger work first reduces the four-card tail without changing run definitions.
    if "D6" in configs:
        configs.remove("D6")
        configs.insert(0, "D6")
    tasks = [(config, seed) for config in configs for seed in seeds]

    if args.phase == "train":
        lr = read_json(root / "outputs/lr.json")["lr"]
        if lr not in TRAIN.LEARNING_RATES:
            raise ValueError("Invalid frozen learning rate")

        def run(device, config, seed):
            metrics = root / "outputs/logs" / f"{config}_s{seed}.metrics.json"
            if seed != 1 and not final_path(root, config, seed).exists() and metrics.exists():
                try:
                    validate_predictions(root, config, seed, expected)
                    return read_json(metrics)
                except FileNotFoundError:
                    pass
            return train_one(root, device, config, seed, lr, args.smoke)

        run_queue(tasks, devices, run)
        training_table(root, mapping)
        write_val_monitor(root, mapping)
    else:
        run_queue(
            tasks,
            devices,
            lambda device, config, seed: evaluate_one(
                root, device, config, seed, expected, args.smoke, prune=True
            ),
        )
    report_run(root, f"{args.phase} 阶段完成 {len(tasks)} 个配置与种子组合。")


if __name__ == "__main__":
    main()

