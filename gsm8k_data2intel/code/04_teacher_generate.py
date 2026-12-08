"""Generate resumable, independently seeded teacher samples on four TP1 replicas."""
import argparse
import hashlib
import time
from collections import defaultdict
from pathlib import Path

from common import (add_decision, format_number, init_dirs, is_correct, log_event, model_path,
                    parse_prediction, read_jsonl, root_path, write_jsonl)
from inference import (MAX_OUTPUT_TOKENS, REQUEST_BATCH_SIZE, generate, gpu_visibility,
                       greedy_parameters, make_engine, render_teacher, start_gpu_workers)


N_SHARDS = 4


def sample_indices(smoke, supplement):
    count = 2 if smoke else 8
    return range(8, 8 + count) if supplement else [-1, *range(count)]


def samples_directory(root):
    return root / "data" / "teacher_samples"


def problem_pool(root, supplement):
    directory = samples_directory(root)
    source = directory / "supplemental_pool.jsonl" if supplement else root / "data" / "splits" / "train_pool.jsonl"
    if supplement and not source.exists():
        return []
    rows = sorted(read_jsonl(source), key=lambda row: row["id"])
    if len({row["id"] for row in rows}) != len(rows):
        raise RuntimeError(f"Duplicate problem IDs in {source}")
    return rows


def request_seed(row_id, index):
    digest = hashlib.sha256(f"{row_id}:{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31)


def classify_sample(row, index, temperature, response):
    raw = response.text
    parsed = parse_prediction(raw)
    if response.finish_reason == "length":
        status = "truncated"
    elif "####" not in raw or parsed is None:
        status = "format_fail"
    else:
        status = "correct" if is_correct(parsed, row["gt"]) else "wrong"

    canonical = raw
    if parsed is not None and "####" in raw:
        prior = raw.rsplit("####", 1)[0].rstrip()
        marker = f"#### {format_number(parsed)}"
        canonical = f"{prior}\n{marker}" if prior else marker
    return {
        "id": row["id"], "question": row["question"], "gt": row["gt"], "sample_idx": index,
        "temperature": temperature, "text": canonical, "raw_text": raw,
        "finish_reason": response.finish_reason, "pred": parsed, "status": status,
        "seed": request_seed(row["id"], index), "n_tokens": len(response.token_ids),
        "dedup_keep": False,
    }


def normalized(text):
    return " ".join(text.lower().split())


def verify_rows(rows, problems, indices, path):
    expected = [(row["id"], index, row["question"], row["gt"]) for row in problems for index in indices]
    actual = [(row["id"], row["sample_idx"], row["question"], row["gt"]) for row in rows]
    if actual != expected:
        raise RuntimeError(f"Sample rows do not match the frozen shard inputs: {path}")


def chunk_plan(directory, problems, indices, shard):
    per_chunk = max(1, REQUEST_BATCH_SIZE // len(indices))
    shard_problems = problems[shard::N_SHARDS]
    for index, start in enumerate(range(0, len(shard_problems), per_chunk)):
        yield directory / f"worker_{shard}" / f"chunk_{index:04d}.jsonl", shard_problems[start:start + per_chunk]


def generate_shard(root, smoke, supplement, shard):
    problems = problem_pool(root, supplement)
    indices = sample_indices(smoke, supplement)
    directory = samples_directory(root)
    base = "supplement" if supplement else "samples"
    tasks = list(chunk_plan(directory / "shards" / base, problems, indices, shard))
    for path, block in tasks:
        if path.exists():
            verify_rows(read_jsonl(path), block, indices, path)
    remaining = [(path, block) for path, block in tasks if not path.exists()]
    if not remaining:
        print(f"Shard {shard}: {len(tasks)} chunks already complete", flush=True)
        return

    earlier = defaultdict(set)
    if supplement:
        requested = {row["id"] for _, block in remaining for row in block}
        for row in read_jsonl(directory / "samples.jsonl"):
            if row["id"] in requested and row["dedup_keep"]:
                earlier[row["id"]].add(normalized(row["text"]))

    from vllm import SamplingParams

    engine = make_engine(
        model_path("teacher"), root / "outputs" / "logs" / f"teacher_{base}_{shard}_engine.json",
    )
    greedy = greedy_parameters()
    temperature = 1.0 if supplement else 0.8
    for path, block in remaining:
        started = time.monotonic()
        prompts = []
        settings = []
        sources = []
        for row in block:
            prompt = render_teacher(engine, row["question"])
            for index in indices:
                prompts.append(prompt)
                sources.append((row, index))
                settings.append(greedy if index < 0 else SamplingParams(
                    temperature=temperature, top_p=0.95, max_tokens=MAX_OUTPUT_TOKENS,
                    seed=request_seed(row["id"], index), ignore_eos=False,
                ))
        results = generate(engine, prompts, settings)
        rows = []
        known = defaultdict(set)
        for (row, index), response in zip(sources, results, strict=True):
            sample = classify_sample(row, index, 0.0 if index < 0 else temperature, response)
            status = sample["status"]
            if index >= 0 and (status == "wrong" or (status == "correct" and not supplement)):
                key = normalized(sample["text"])
                if key not in known[row["id"]] and key not in earlier[row["id"]]:
                    sample["dedup_keep"] = True
                    known[row["id"]].add(key)
            rows.append(sample)
        verify_rows(rows, block, indices, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, rows)
        elapsed = time.monotonic() - started
        tokens = sum(row["n_tokens"] for row in rows)
        print(f"{base} shard {shard} {path.stem}: {len(rows)} responses, {tokens} tokens, {elapsed:.2f} s ({tokens / elapsed:.1f} tok/s)",
              flush=True)


def generate_all(root, smoke, supplement):
    started = time.monotonic()
    problems = problem_pool(root, supplement)
    if not problems:
        if supplement:
            print("No supplement requested by the fixed feasibility rule.", flush=True)
            return
        raise RuntimeError("Teacher generation received an empty training pool")
    validation = read_jsonl(root / "data" / "splits" / "val.jsonl")
    if {row["id"] for row in validation} & {row["id"] for row in problems}:
        raise RuntimeError("Validation problem found in teacher generation pool")
    add_decision(root, "教师四卡推理部署",
                 "沿用已实跑的四独立 TP1、BF16、前缀缓存和 CUDA Graph。每卡 144 序列、32768 批处理 token、显存比 0.90。",
                 "继承四卡吞吐设置，冻结 Qwen2.5 的模型、采样和提示词。本轮未开启 Qwen3 专用 MTP。")
    indices = sample_indices(smoke, supplement)
    directory = samples_directory(root)
    base = "supplement" if supplement else "samples"
    result_path = directory / f"{base}.jsonl"
    if result_path.exists():
        verify_rows(read_jsonl(result_path), problems, indices, result_path)
        print(f"Frozen teacher result already complete: {result_path}", flush=True)
        return
    available = gpu_visibility()
    if len(available) != N_SHARDS:
        raise RuntimeError(f"Exactly four visible GPUs are required: {available}")
    args = [str(Path(__file__).resolve())]
    if smoke:
        args.append("--smoke")
    if supplement:
        args.append("--supplement")
    start_gpu_workers(
        [(gpu, [*args, "--shard", str(shard)]) for shard, gpu in enumerate(available)],
        f"teacher-{base}", root / "outputs" / "logs",
    )
    all_rows = {}
    for shard in range(N_SHARDS):
        for path, block in chunk_plan(directory / "shards" / base, problems, indices, shard):
            rows = read_jsonl(path)
            verify_rows(rows, block, indices, path)
            all_rows.update({(row["id"], row["sample_idx"]): row for row in rows})
    final = [all_rows[row["id"], index] for row in problems for index in indices]
    if not supplement:
        add_decision(root, "教师合成的重复处理",
                     "全量尝试逐条留档；训练构造只读取获保留的独立采样。",
                     "贪心只用于质量报告，重复采样只保留首次；补采仅纳入不重复的错误解答。")
    verify_rows(final, problems, indices, result_path)
    write_jsonl(result_path, final)
    elapsed = time.monotonic() - started
    log_event(root, f"教师 {base}: 四 GPU、每卡 TP1，共 {len(problems)} 题和 {len(final)} 个实际返回，步骤耗时 {elapsed:.2f} 秒。")
    print(f"Teacher result: {result_path}; {len(final)} samples from {len(problems)} problems ({elapsed:.2f} s)",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--shard", type=int, choices=range(N_SHARDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = root_path(args.smoke)
    init_dirs(root)
    if args.shard is not None:
        generate_shard(root, args.smoke, args.supplement, args.shard)
    else:
        generate_all(root, args.smoke, args.supplement)


if __name__ == "__main__":
    main()

