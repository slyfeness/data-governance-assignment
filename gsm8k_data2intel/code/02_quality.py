"""GSM8K data checks Q1 through Q4 and Q6. No output affects model selection."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import combinations
import json
import operator
import re
import time
import unicodedata

from common import init_dirs, is_correct, log_event, model_path, read_jsonl, root_path, write_json


CALCULATORS = re.compile(r"<<([^>]*)>>")
CALCULATOR_EXPRESSION = re.compile(r"^[0-9+*/ ().-]+$")
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def write_csv(path, rows, columns):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)



def norm(text):
    return " ".join(text.lower().split())


def shingles(words, n):
    return {" ".join(words[i:i+n]) for i in range(len(words)-n+1)}


def safe_value(expression):
    if len(expression) > 256 or not CALCULATOR_EXPRESSION.fullmatch(expression) or "**" in expression or "//" in expression:
        raise ValueError("expression outside prescribed arithmetic grammar")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            source = ast.get_source_segment(expression, node)
            return Fraction(source)
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            return UNARY[type(node.op)](visit(node.operand))
        raise ValueError("unsupported arithmetic term")

    expression = expression.strip()
    return float(visit(ast.parse(expression, mode="eval").body))


def length_stats(root, tables, rows_by_set):
    from transformers import AutoTokenizer

    receipt = root / "outputs" / "student.json"
    student = json.loads(receipt.read_text(encoding="utf-8"))["student"] if receipt.exists() else "1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_path(student), local_files_only=True)
    columns = ["set", "id", "question_tokens", "solution_tokens", "steps", "gt"]
    items = []
    for set_name, rows in rows_by_set.items():
        questions = tokenizer([row["question"] for row in rows], add_special_tokens=False)["input_ids"]
        solutions = tokenizer([row["solution"] for row in rows], add_special_tokens=False)["input_ids"]
        for row, question, solution in zip(rows, questions, solutions, strict=True):
            items.append({"set": set_name, "id": row["id"], "question_tokens": len(question),
                          "solution_tokens": len(solution), "steps": row["steps"], "gt": row["gt"]})
    write_csv(tables / "quality_lengths.csv", items, columns)
    for field in ("gt", "steps"):
        counts = Counter((item["set"], item[field]) for item in items)
        write_csv(tables / f"quality_{field}_distribution.csv",
                  [{"set": split, field: value, "questions": n} for (split, value), n in sorted(counts.items())],
                  ["set", field, "questions"])
    return student


def duplicate_pairs(train, test):
    from datasketch import MinHash, MinHashLSH

    indexed = [("train", row) for row in train] + [("test", row) for row in test]
    texts = [norm(row["question"]) for _, row in indexed]
    sets = [shingles(value.split(), 5) for value in texts]

    exact_groups = defaultdict(list)
    index_by_shingle = defaultdict(list)
    lsh = MinHashLSH(threshold=0.8, num_perm=128)
    results = []

    def pair(i, j, kind, similarity, retrieved_by_lsh):
        left_set, left = indexed[i]
        right_set, right = indexed[j]
        group = left_set if left_set == right_set else "train_test"
        return {"group": group, "kind": kind, "left_id": left["id"], "right_id": right["id"],
                "jaccard": similarity, "minhash_candidate": retrieved_by_lsh}

    for j, current in enumerate(sets):
        previous_exact = exact_groups[texts[j]]
        results.extend(pair(i, j, "exact", 1.0, "") for i in previous_exact)
        previous_exact.append(j)
        if not current:
            continue
        minhash = MinHash(num_perm=128, seed=0)
        minhash.update_batch([key.encode("utf-8") for key in sorted(current)])
        lsh_candidates = set(lsh.query(minhash))
        lsh.insert(j, minhash)
        # Complete any missed LSH candidates using shared shingles. Positive
        # exact Jaccard requires an intersection, so this check has full recall.
        other_candidates = {i for key in current for i in index_by_shingle[key]}
        for key in current:
            index_by_shingle[key].append(j)
        for i in sorted(lsh_candidates | other_candidates):
            if texts[i] == texts[j] or 5 * min(len(current), len(sets[i])) < 4 * max(len(current), len(sets[i])):
                continue
            common = len(current & sets[i])
            union = len(current) + len(sets[i]) - common
            if 5 * common >= 4 * union:
                results.append(pair(i, j, "near", common / union, i in lsh_candidates))
    return results


def contamination(train_pool, test):
    train_shingles = {key for row in train_pool for key in shingles(norm(row["question"]).split(), 13)}
    return [{"id": row["id"],
             "shared_13grams": len(shingles(norm(row["question"]).split(), 13) & train_shingles)}
            for row in test]


def check_calculators(rows_by_set):
    counters = Counter()
    details = []
    for name, rows in rows_by_set.items():
        for row in rows:
            for index, annotation in enumerate(CALCULATORS.findall(row["solution"])):
                counters["total"] += 1
                expression, equal, expected = annotation.partition("=")
                seen = None
                try:
                    if not equal:
                        raise ValueError("missing equals")
                    expected = float(re.sub(r"[\s,]", "", expected))
                    seen = safe_value(expression)
                except (ArithmeticError, SyntaxError, ValueError, TypeError) as exc:
                    status, note = "not_evaluable", str(exc)
                else:
                    status = "consistent" if is_correct(seen, expected) else "inconsistent"
                    note = ""
                counters[status] += 1
                if status != "consistent":
                    details.append({"set": name, "id": row["id"], "annotation_index": index,
                                    "annotation": annotation, "computed": seen, "status": status, "note": note})
    return counters, details


def question_key(value):
    typography = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "‐": "-", "‑": "-"})
    return norm(unicodedata.normalize("NFKC", value).translate(typography))


def platinum_pairs(test, platinum):
    groups = defaultdict(list)
    for row in test:
        groups[question_key(row["question"])].append(row)
    pairs, unresolved = [], []
    for row in platinum:
        candidates = groups[question_key(row["question"])]
        if not candidates:
            unresolved.append(row["id"])
            continue
        same = next((c for c in candidates if is_correct(c["gt"], row["gt"])), None)
        original = same or candidates[0]
        candidates.remove(original)
        pairs.append({"original_id": original["id"], "platinum_id": row["id"], "original_gt": original["gt"],
                      "platinum_gt": row["gt"], "changed_numeric_label": not is_correct(original["gt"], row["gt"]),
                      "publisher_cleaning_status": row.get("cleaning_status", "")})
    return pairs, [row["id"] for rows in groups.values() for row in rows], unresolved


def run(root, smoke):
    start = time.monotonic()
    tables, splits, raw = root / "outputs" / "tables", root / "data" / "splits", root / "data" / "raw"
    train = read_jsonl(raw / "train.jsonl")
    rows = {name: read_jsonl(splits / f"{name}.jsonl") for name in ("train_pool", "val", "test")}
    test = rows["test"]
    if smoke:
        train = train[:50]
    student = length_stats(root, tables, rows)
    summary = [
        ("q1_tokenizer", student),
        ("train_pool_questions", len(rows["train_pool"])),
        ("validation_questions", len(rows["val"])),
        ("test_questions", len(test)),
    ]

    dup = duplicate_pairs(train, test)
    write_csv(tables / "quality_duplicate_pairs.csv", dup,
              ["group", "kind", "left_id", "right_id", "jaccard", "minhash_candidate"])
    counts = Counter((row["group"], row["kind"]) for row in dup)
    for group in ("train", "test", "train_test"):
        for kind in ("exact", "near"):
            summary.append((f"q2_{group}_{kind}_pairs", counts[group, kind]))
    summary.append(("q2_near_pairs_minhash_recall_completion",
                    sum(row["kind"] == "near" and row["minhash_candidate"] is False for row in dup)))

    pollution = contamination(rows["train_pool"], test)
    ids = [row["id"] for row in pollution if row["shared_13grams"]]
    write_csv(tables / "quality_contamination.csv", pollution, ["id", "shared_13grams"])
    write_json(tables / "quality_contaminated_ids.json", ids)
    summary.append(("q3_contaminated_test_questions", len(ids)))

    checks, details = check_calculators(rows)
    write_csv(tables / "quality_calculator_issues.csv", details,
              ["set", "id", "annotation_index", "annotation", "computed", "status", "note"])
    summary.extend((f"q4_{key}_annotations", checks[key]) for key in ("total", "consistent", "inconsistent", "not_evaluable"))
    summary.append(("q4_inconsistent_rows", len({row["id"] for row in details if row["status"] == "inconsistent"})))

    platinum_path = splits / "platinum.jsonl"
    if platinum_path.is_file():
        platinum = read_jsonl(platinum_path)
        pairs, unpaired_original, unpaired_platinum = platinum_pairs(test, platinum)
        write_csv(tables / "quality_platinum_alignment.csv", pairs,
                  ["original_id", "platinum_id", "original_gt", "platinum_gt", "changed_numeric_label", "publisher_cleaning_status"])
        write_json(tables / "quality_platinum_unmatched.json", {"original": sorted(unpaired_original), "platinum": sorted(unpaired_platinum)})
        summary.extend([
            ("q6_platinum_questions", len(platinum)),
            ("q6_removed_questions", len(test) - len(platinum) if not smoke else ""),
            ("q6_changed_numeric_labels", sum(row["changed_numeric_label"] for row in pairs)),
            ("q6_publisher_revised_labels", sum(row.get("cleaning_status") == "revised" for row in platinum)),
            ("q6_unpaired_platinum_questions", len(unpaired_platinum)),
        ])

    write_csv(tables / "quality_summary.csv", [dict(metric=k, value=v) for k, v in summary], ["metric", "value"])
    log_event(root, f"Q1–Q4、Q6 数据检查完成，耗时 {time.monotonic() - start:.1f} 秒。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    path = root_path(args.smoke)
    init_dirs(path)
    run(path, args.smoke)
