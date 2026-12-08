"""Select the frozen student on validation only."""
import argparse
import csv
import json
import random
from pathlib import Path

from common import add_decision, init_dirs, log_event, model_path, read_jsonl, root_path, write_json, write_jsonl
from inference import (generate, gpu_visibility, greedy_parameters, make_engine, prediction_rows,
                       render_student, shot_prefix, start_gpu_workers, validate_predictions)


CANDIDATES = ("0.5B", "1.5B")


def selection_path(root, candidate):
    return root / "outputs" / "preds" / f"selection_{candidate}_val.jsonl"


def freeze_shots(root):
    directory = root / "data" / "splits"
    pool = read_jsonl(directory / "train_pool.jsonl")
    validation = read_jsonl(directory / "val.jsonl")
    if {r["id"] for r in pool} & {r["id"] for r in validation}:
        raise RuntimeError("Training and validation IDs overlap")
    chosen = random.Random(123).sample(pool, 8)
    ids = [row["id"] for row in chosen]
    ids_path = directory / "few_shot_ids.json"
    rows_path = directory / "few_shot.jsonl"
    if ids_path.exists() and json.loads(ids_path.read_text(encoding="utf-8")) != ids:
        raise RuntimeError(f"Frozen demonstration IDs differ from seed 123: {ids_path}")
    if rows_path.exists() and read_jsonl(rows_path) != chosen:
        raise RuntimeError(f"Frozen demonstration data differ from seed 123: {rows_path}")
    write_jsonl(rows_path, chosen)
    write_json(ids_path, ids)


def evaluate_candidate(root, candidate):
    validation = read_jsonl(root / "data" / "splits" / "val.jsonl")
    shots = read_jsonl(root / "data" / "splits" / "few_shot.jsonl")
    path = selection_path(root, candidate)
    if path.exists():
        validate_predictions(read_jsonl(path), validation, path)
        return
    engine = make_engine(model_path(candidate), root / "outputs" / "logs" / f"selection_{candidate}_engine.json")
    prefix = shot_prefix(engine, shots)
    prompts = [prefix + render_student(row["question"]) for row in validation]
    outputs = generate(engine, prompts, greedy_parameters(evaluation=True))
    rows = list(prediction_rows(validation, outputs))
    validate_predictions(rows, validation, path)
    write_jsonl(path, rows)


def select(root, smoke):
    freeze_shots(root)
    available = gpu_visibility()
    if len(available) < len(CANDIDATES):
        raise RuntimeError(f"Two GPUs are required for the parallel validation runs: {available}")
    args = [str(Path(__file__).resolve())] + (["--smoke"] if smoke else [])
    commands = [(gpu, [*args, "--candidate", candidate])
                for gpu, candidate in zip(available, CANDIDATES)]
    start_gpu_workers(commands, "student-select", root / "outputs" / "logs")

    validation = read_jsonl(root / "data" / "splits" / "val.jsonl")
    metrics = []
    for candidate in CANDIDATES:
        path = selection_path(root, candidate)
        scores = read_jsonl(path)
        validate_predictions(scores, validation, path)
        accuracy = sum(row["correct"] for row in scores) / len(scores)
        metrics.append({
            "candidate": candidate, "model_path": model_path(candidate), "validation_n": len(scores),
            "validation_correct": sum(row["correct"] for row in scores), "validation_accuracy": accuracy,
            "threshold_met": accuracy <= 0.60,
        })
    eligible = [row for row in metrics if row["threshold_met"]]
    chosen = eligible[-1]["candidate"] if eligible else "0.5B"
    selected = root / "outputs" / "student.json"
    previous = json.loads(selected.read_text(encoding="utf-8")) if selected.exists() else None
    if previous is not None and previous["student"] != chosen:
        raise RuntimeError("Validation result conflicts with the frozen student selection")
    path = root / "outputs" / "tables" / "student_selection.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*metrics[0], "selected"])
        writer.writeheader()
        for entry in metrics:
            writer.writerow({**entry, "selected": chosen == entry["candidate"]})
    temporary.replace(path)
    write_json(selected, {"student": chosen})
    scores_text = ", ".join(f"{item['candidate']} {item['validation_accuracy']:.2%}" for item in metrics)
    reason = ("选择验证准确率不超过 60% 的较大候选模型。"
              if eligible else "两个候选模型的验证准确率都超过 60%，按规定选 0.5B。")
    if previous is None:
        add_decision(root, "学生模型选择", f"{scores_text}，冻结 {chosen}。", reason)
    log_event(root, f"使用固定 8-shot 在验证集选择学生，{scores_text}，选择 {chosen}。")
    print(f"Validation selection: {scores_text}; selected {chosen}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--candidate", choices=CANDIDATES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = root_path(args.smoke)
    init_dirs(root)
    if args.candidate:
        evaluate_candidate(root, args.candidate)
    else:
        select(root, args.smoke)


if __name__ == "__main__":
    main()

