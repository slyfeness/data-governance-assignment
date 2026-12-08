"""Evaluate an existing checkpoint or the fixed D0/teacher references."""
import argparse
import json
import re
import time
from pathlib import Path

from common import init_dirs, log_event, model_path, read_jsonl, root_path, write_jsonl
from inference import (REQUEST_BATCH_SIZE, generate, greedy_parameters, make_engine, prediction_rows,
                       render_student, render_teacher, shot_prefix, validate_predictions)


SPLITS = ("val", "test", "platinum", "gsm_plus", "svamp")
REFERENCES = ("D0", "TEACHER")


def checkpoint(root, config, seed, explicit):
    if explicit is not None:
        return explicit
    if config == "TEACHER":
        return model_path("teacher")
    if config == "D0":
        selected = json.loads((root / "outputs" / "student.json").read_text(encoding="utf-8"))
        return model_path(selected["student"])
    candidate = root / "outputs" / "models" / f"{config}_s{seed}"
    return candidate / "final" if (candidate / "final").is_dir() else candidate


def evaluate(root, config, seed, model, sets):
    start = time.monotonic()
    engine = None
    prefix = ""
    for dataset in sets:
        input_path = root / "data" / "splits" / f"{dataset}.jsonl"
        if not input_path.exists():
            if dataset in ("val", "test"):
                raise FileNotFoundError(input_path)
            continue
        questions = read_jsonl(input_path)
        if not questions:
            raise RuntimeError(f"Evaluation split is empty: {input_path}")
        target = root / "outputs" / "preds" / f"{config}_s{seed}_{dataset}.jsonl"
        if target.exists():
            validate_predictions(read_jsonl(target), questions, target)
            continue
        if engine is None:
            if not Path(model).is_dir():
                raise FileNotFoundError(model)
            engine = make_engine(model, root / "outputs" / "logs" / f"{config}_s{seed}_engine.json")
            if config == "D0":
                shots = read_jsonl(root / "data" / "splits" / "few_shot.jsonl")
                if len(shots) != 8:
                    raise RuntimeError("D0 requires the eight frozen training demonstrations")
                prefix = shot_prefix(engine, shots)
        params = greedy_parameters(evaluation=True)
        rows = []
        for index in range(0, len(questions), REQUEST_BATCH_SIZE):
            block = questions[index:index + REQUEST_BATCH_SIZE]
            if config == "TEACHER":
                prompts = [render_teacher(engine, example["question"]) for example in block]
            else:
                prompts = [prefix + render_student(example["question"]) for example in block]
            rows.extend(prediction_rows(block, generate(engine, prompts, params)))
        validate_predictions(rows, questions, target)
        write_jsonl(target, rows)
        accuracy = sum(row["correct"] for row in rows) / len(rows)
        print(f"{config} seed {seed} {dataset}: n={len(rows)} accuracy={accuracy:.6f}", flush=True)
    log_event(root, f"评估 {config} seed {seed}（{', '.join(sets)}），耗时 {time.monotonic() - start:.2f} 秒。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sets", choices=SPLITS, nargs="+", default=SPLITS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.config) or args.config.startswith("."):
        parser.error("Invalid evaluation output name")
    seed = args.seed
    if args.config in REFERENCES:
        if args.model is not None or seed not in (None, 0):
            parser.error("D0 and TEACHER use their frozen models and deterministic seed-0 filename")
        seed = 0
    elif seed is None:
        parser.error("--seed is required for SFT checkpoints")
    root = root_path(args.smoke)
    init_dirs(root)
    model = checkpoint(root, args.config, seed, args.model)
    evaluate(root, args.config, seed, model, args.sets)


if __name__ == "__main__":
    main()

