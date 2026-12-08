"""Build the fixed, nested data-only comparison grid from teacher samples."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import json
import random
import time

from common import (
    add_decision, clean_human, init_dirs, is_correct, log_event, model_path,
    parse_gold, read_jsonl, root_path, step_group, write_json, write_jsonl,
)


VALID = {"correct", "wrong"}
STATUSES = ("correct", "wrong", "format_fail", "truncated")
TARGETS = tuple(Fraction(value) for value in ("0.1", "0.3", "0.5"))


def write_csv(path, rows, columns):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)



def split_attempts(rows, ids, indexes):
    buckets = defaultdict(dict)
    for row in rows:
        question_id, index = row["id"], row["sample_idx"]
        if question_id not in ids or index not in indexes or index in buckets[question_id]:
            raise ValueError(f"Unexpected or duplicate teacher attempt {question_id}/{index}")
        if row["status"] not in STATUSES:
            raise ValueError(f"Unknown teacher status {row['status']!r}")
        buckets[question_id][index] = row
    if set(buckets) != set(ids):
        raise ValueError(f"Missing teacher questions: {len(set(ids) - set(buckets))}")
    return {question_id: [bucket[i] for i in indexes]
            for question_id, bucket in buckets.items()}


def select_valid(buckets, status):
    chosen = {}
    for question_id, attempts in buckets.items():
        seen, kept = set(), []
        for attempt in attempts:
            if attempt["status"] != status:
                continue
            key = " ".join(attempt["text"].lower().split())
            keep = key not in seen
            if "dedup_keep" in attempt and attempt["dedup_keep"] != keep:
                raise ValueError(f"Teacher dedup receipt differs for {question_id}/{attempt['sample_idx']}")
            if keep:
                seen.add(key)
                kept.append(attempt)
        if kept:
            chosen[question_id] = kept
    return chosen


def training_row(question, solution, source, correct):
    normalized = solution.strip()
    last = normalized.splitlines()[-1]
    if not last.startswith("#### ") or parse_gold(last, gsm=True) is None:
        raise ValueError(f"{question['id']}: missing training answer terminator")
    return {"id": question["id"], "question": question["question"], "solution": normalized,
            "source": source, "is_correct": bool(correct)}


def teacher_row(question, sample):
    row = training_row(question, sample["text"], "teacher", sample["status"] == "correct")
    if row["is_correct"] != is_correct(parse_gold(row["solution"], gsm=True), question["gt"]):
        raise ValueError(f"{row['id']}: teacher status does not agree with normalized solution")
    return row


def validity_stats(root, pool, greedy, samples, extra, correct, n):
    tables = root / "outputs" / "tables"
    ev = Counter(sum(sample["status"] == "correct" for sample in samples[row["id"]]) for row in pool)
    mean = lambda values: sum(values) / len(values) if values else None
    greedy_accuracy = mean([row["status"] == "correct" for row in greedy.values()])
    passed = sum(count for k, count in ev.items() if k > 0)
    write_csv(tables / "quality_teacher_summary.csv",
              [{"questions": len(pool), "greedy_accuracy": greedy_accuracy,
                "pass_at_k": passed / len(pool), "k": n, "sampling_attempts": len(pool) * n,
                "supplement_attempts": len(extra), "pass_at_8": passed / len(pool) if n == 8 else ""}],
              ["questions", "greedy_accuracy", "pass_at_k", "k", "sampling_attempts", "supplement_attempts", "pass_at_8"])
    write_csv(tables / "quality_teacher_correct_count.csv",
              [{"correct_samples": k, "questions": ev[k]} for k in range(n + 1)], ["correct_samples", "questions"])
    phases = {
        "greedy": list(greedy.values()), "sampling": [item for rows in samples.values() for item in rows],
        "supplement": extra,
    }
    status_rows = []
    for phase, attempts in phases.items():
        if attempts:
            counts = Counter(sample["status"] for sample in attempts)
            status_rows.extend({"phase": phase, "status": key, "samples": counts[key], "fraction": counts[key] / len(attempts)}
                               for key in STATUSES)
    write_csv(tables / "quality_teacher_status.csv", status_rows, ["phase", "status", "samples", "fraction"])

    step_rows = defaultdict(list)
    for row in pool:
        step_rows[step_group(row["steps"])].append(row["id"])
    groups = list(dict.fromkeys(step_group(i) for i in range(1, 7)))
    groups.extend(group for group in step_rows if group is not None and group not in groups)
    results = []
    for group in groups:
        ids = step_rows[group]
        results.append({"step_group": group, "questions": len(ids), "k": n,
                        "greedy_accuracy": mean([greedy[i]["status"] == "correct" for i in ids]),
                        "pass_at_k": mean([any(s["status"] == "correct" for s in samples[i]) for i in ids]),
                        "sample_accuracy": mean([s["status"] == "correct" for i in ids for s in samples[i]])})
    write_csv(tables / "quality_teacher_difficulty.csv", results,
              ["step_group", "questions", "k", "greedy_accuracy", "pass_at_k", "sample_accuracy"])
    initial = phases["sampling"]
    funnel = [
        ("train_pool_questions", len(pool)),
        ("generated_samples", len(initial)),
        ("valid_samples", sum(row["status"] in VALID for row in initial)),
        ("correct_samples", sum(row["status"] == "correct" for row in initial)),
        ("deduplicated_correct_samples", sum(map(len, correct.values()))),
        ("d2_rows", len(correct)),
    ]
    write_csv(tables / "data_funnel.csv", [{"stage": k, "count": v} for k, v in funnel], ["stage", "count"])


def dataset_statistics(root, datasets, pool_by_id):
    from transformers import AutoTokenizer

    selector = root / "outputs" / "student.json"
    student = json.loads(selector.read_text(encoding="utf-8"))["student"] if selector.exists() else "1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_path(student), local_files_only=True)
    stats = []
    for config, (name, rows) in datasets.items():
        assert rows and all(row["id"] in pool_by_id for row in rows), config
        total_tokens = total_steps = 0
        for start in range(0, len(rows), 256):
            chunk = rows[start:start + 256]
            texts = [f"Question: {row['question']}\nAnswer: {row['solution']}" for row in chunk]
            ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
            total_tokens += sum(len(sequence) + 1 for sequence in ids)  # EOS is one token.
            for row in chunk:
                total_steps += (pool_by_id[row["id"]]["steps"] if row["source"] == "human"
                                else sum(bool(line.strip()) for line in row["solution"].splitlines()[:-1]))
        stats.append({"config": config, "dataset": name, "num_rows": len(rows),
                      "num_questions": len({row["id"] for row in rows}),
                      "error_rate": sum(not row["is_correct"] for row in rows) / len(rows),
                      "mean_tokens": total_tokens / len(rows), "mean_reasoning_steps": total_steps / len(rows)})
    write_csv(root / "outputs" / "tables" / "dataset_stats.csv", stats,
              ["config", "dataset", "num_rows", "num_questions", "error_rate", "mean_tokens", "mean_reasoning_steps"])


def construct(root, args):
    start = time.monotonic()
    data, tables = root / "data", root / "outputs" / "tables"
    teacher = data / "teacher_samples"
    pool = read_jsonl(data / "splits" / "train_pool.jsonl")
    pool_by_id = {row["id"]: row for row in pool}
    val_ids = {row["id"] for row in read_jsonl(data / "splits" / "val.jsonl")}
    assert len(pool_by_id) == len(pool) and val_ids.isdisjoint(pool_by_id)
    count = 2 if args.smoke else 8
    attempts = read_jsonl(teacher / "samples.jsonl")
    grouped = split_attempts(attempts, pool_by_id, range(-1, count))
    greedy = {question_id: rows[0] for question_id, rows in grouped.items()}
    sampled = {question_id: rows[1:] for question_id, rows in grouped.items()}
    correct = select_valid(sampled, "correct")
    original_wrong = select_valid(sampled, "wrong")
    q = [row["id"] for row in pool if row["id"] in correct]
    if not q:
        raise RuntimeError("No valid correct sample exists, so D2 cannot be constructed")
    mixed = set(q) & original_wrong.keys()
    initial = Fraction(len(mixed), len(q))
    need_supplement = initial < Fraction(3, 10)
    supplement_pool = [pool_by_id[i] for i in q if i not in mixed] if need_supplement else []
    if args.prepare:
        write_jsonl(teacher / "supplemental_pool.jsonl", supplement_pool)
        action = f"为 {len(supplement_pool)} 道题补充错误样本" if need_supplement else "使用原始样本构造错误曲线"
        reason = f"原始可行上限 {float(initial):.6f}，Q={len(q)}，M={len(mixed)}。"
        add_decision(root, "错误比例可行性", action, reason)
        write_json(tables / "noise_initial.json", {"r_max_initial": float(initial), "quality_eligible_questions": len(q),
                   "mixed_questions_initial": len(mixed), "supplement_required": need_supplement,
                   "supplement_questions": len(supplement_pool)})
        log_event(root, action)
        return

    wrong = {i: list(rows) for i, rows in original_wrong.items()}
    extra = []
    if need_supplement:
        extra_file = teacher / "supplement.jsonl"
        if not extra_file.is_file():
            raise FileNotFoundError(f"Required supplement results absent: {extra_file}")
        extra = read_jsonl(extra_file)
        extra_ids = {row["id"] for row in supplement_pool}
        supplemental = split_attempts(extra, extra_ids, range(8, 8 + count))
        for question_id, rows in select_valid(supplemental, "wrong").items():
            wrong[question_id] = rows
        add_decision(root, "补充采样的训练用途", "只把去重后的错误结果用于 N 曲线",
                     "D2、D6 及 D3/D4 的自然错误率沿用原始采样，补充正确样本不进入训练集。")

    rng = random.Random(0)
    d1 = [training_row(row, clean_human(row["solution"]), "human", True) for row in pool]
    d2 = [teacher_row(pool_by_id[i], rng.choice(correct[i])) for i in q]
    d2_by_id = {row["id"]: row for row in d2}
    d3 = []
    for row in pool:
        choices = correct.get(row["id"], []) + original_wrong.get(row["id"], [])
        if choices:
            d3.append(teacher_row(row, rng.choice(choices)))
    assert len(d3) >= len(d2)
    d4 = rng.sample(d3, len(d2))
    shuffle = list(d2)
    rng.shuffle(shuffle)
    d6 = [teacher_row(pool_by_id[question_id], sample)
          for question_id in q for sample in rng.sample(correct[question_id], min(4, len(correct[question_id])))]
    datasets = {
        "D1": ("D1_human", d1), "D2": ("D2_verified", d2), "D3": ("D3_unverified", d3),
        "D4": ("D4_unverified_matched", d4),
    }
    for percent in (10, 25, 50):
        subset = shuffle[:max(1, round(Fraction(percent, 100) * len(d2)))]
        datasets[f"D5_{percent}"] = (f"D5_curve_{percent}", subset)
    datasets["D6"] = ("D6_rft_multi", d6)

    mixed_ids = [i for i in q if i in wrong]
    rng.shuffle(mixed_ids)
    max_ratio = Fraction(len(mixed_ids), len(q))
    retained = [r for r in TARGETS if r <= max_ratio]
    skipped = [r for r in TARGETS if r > max_ratio]
    floor = Fraction(int(max_ratio * 20), 20)
    added = floor if skipped and floor >= TARGETS[0] and floor not in retained else None
    if added is not None:
        retained.append(added)
    retained.sort()
    wrong_choice = {i: teacher_row(pool_by_id[i], rng.choice(wrong[i])) for i in mixed_ids}
    points = [{"config": "D2", "nominal_ratio": 0.0, "actual_ratio": 0.0, "replaced_questions": 0}]
    replacement_ids = {}
    for ratio in retained:
        k = round(ratio * len(q))
        assert k <= len(mixed_ids)
        config = f"N_{float(ratio):g}"
        switches = mixed_ids[:k]
        replacement_ids[config] = switches
        switch_set = set(switches)
        rows = [wrong_choice[i] if i in switch_set else d2_by_id[i] for i in q]
        assert sum(not row["is_correct"] for row in rows) == k
        datasets[config] = (config, rows)
        points.append({"config": config, "nominal_ratio": float(ratio), "actual_ratio": k / len(q), "replaced_questions": k})
    for config, (name, rows) in datasets.items():
        assert val_ids.isdisjoint(row["id"] for row in rows), config
        write_jsonl(data / "processed" / f"{name}.jsonl", rows)
    write_json(data / "processed" / "datasets.json", {k: v[0] for k, v in datasets.items()})
    write_json(data / "processed" / "noise_replacement_ids.json", replacement_ids)
    write_json(tables / "noise_design.json",
               {"r_max_initial": float(initial), "r_max_final": float(max_ratio),
                "target_ratios": [float(r) for r in TARGETS],
                "retained_ratios": [float(r) for r in retained], "skipped_ratios": [float(r) for r in skipped],
                "replacement_ratio": float(added) if added is not None else None,
                "supplement_required": need_supplement, "supplement_questions": len(supplement_pool),
                "quality_eligible_questions": len(q), "mixed_questions_initial": len(mixed),
                "mixed_questions": len(mixed_ids), "d3_natural_error_rate": sum(not row["is_correct"] for row in d3) / len(d3),
                "points": points})
    add_decision(root, "错误比例曲线的最终网格",
                 "0 点复用 D2；其余比例为 " + (", ".join(f"{float(r):g}" for r in retained) or "无可行非零点"),
                 f"最终 r_max={float(max_ratio):.6f}；删除的目标比为 {[float(r) for r in skipped]}；"
                 f"向下取整替补为 {float(added) if added is not None else '无'}。")
    validity_stats(root, pool, greedy, sampled, extra, correct, count)
    dataset_statistics(root, datasets, pool_by_id)
    log_event(root, f"完成 Q5 和 {len(datasets)} 个训练集，耗时 {time.monotonic() - start:.1f} 秒。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    root = root_path(args.smoke)
    init_dirs(root)
    construct(root, args)
