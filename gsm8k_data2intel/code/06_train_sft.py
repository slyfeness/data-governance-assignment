"""Train a single full-parameter student and save the final model."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import time

from common import atomic_text, init_dirs, model_path, read_jsonl, root_path, write_json


BATCH_SIZE = 64
MICRO_BATCH_SIZE = 16
MAX_LENGTH = 768
EPOCHS = 3
SMOKE_STEPS = 10
LEARNING_RATES = (1e-5, 2e-5)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_losses(path, rows):
    with atomic_text(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=("step", "epoch", "loss", "learning_rate"))
        writer.writeheader()
        writer.writerows(rows)


def encode_rows(rows, tokenizer):
    """Keep the fixed prompt/answer boundary even if BPE joins across its space."""
    if tokenizer.eos_token_id is None or not tokenizer.is_fast:
        raise ValueError("A fast tokenizer with an EOS token is required")
    encoded = []
    stats = {"rows": len(rows), "truncated": 0, "boundary_split": 0}
    for start in range(0, len(rows), 512):
        group = rows[start : start + 512]
        prompts = [f"Question: {row['question']}\nAnswer: " for row in group]
        solutions = [row["solution"] for row in group]
        if any(not sol.rstrip().rsplit("\n", 1)[-1].startswith("#### ") for sol in solutions):
            raise ValueError(f"Expected a numerical final-answer line near row {start}")
        tokens = tokenizer(
            [prompt + solution for prompt, solution in zip(prompts, solutions)],
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        for row, prompt, solution, ids, offsets in zip(
            group, prompts, solutions, tokens["input_ids"], tokens["offset_mapping"]
        ):
            boundary = len(prompt)
            prompt_length = next(
                (i for i, (_, end) in enumerate(offsets) if end > boundary), len(ids)
            )
            if prompt_length < len(ids) and offsets[prompt_length][0] < boundary:
                prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
                answer_ids = tokenizer.encode(solution, add_special_tokens=False)
                ids = prompt_ids + answer_ids
                prompt_length = len(prompt_ids)
                stats["boundary_split"] += 1
            if prompt_length >= min(MAX_LENGTH - 1, len(ids)):
                raise ValueError(f"Response has no supervised text after truncation: {row['id']}")
            stats["truncated"] += int(len(ids) + 1 > MAX_LENGTH)
            ids = ids[: MAX_LENGTH - 1] + [tokenizer.eos_token_id]
            labels = [-100] * prompt_length + ids[prompt_length:]
            encoded.append((ids, labels))
    return encoded, stats


def collate(examples, pad_id, device):
    import torch

    max_length = math.ceil(max(len(ids) for ids, _ in examples) / 8) * 8
    batch = len(examples)
    input_ids = torch.full((batch, max_length), pad_id, dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    attention = torch.zeros_like(input_ids)
    for i, (ids, targets) in enumerate(examples):
        count = len(ids)
        input_ids[i, :count] = torch.tensor(ids, dtype=torch.long)
        labels[i, :count] = torch.tensor(targets, dtype=torch.long)
        attention[i, :count] = 1
    return input_ids.to(device), labels.to(device), attention.to(device)


def token_count(examples):
    return sum(sum(token != -100 for token in labels[1:]) for _, labels in examples)


def summed_loss(model, examples, pad_id, device):
    import torch
    import torch.nn.functional as functional

    input_ids, labels, attention = collate(examples, pad_id, device)
    targets = torch.full_like(labels, -100)
    targets[:, :-1] = labels[:, 1:]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(
            input_ids=input_ids,
            attention_mask=attention,
            use_cache=False,
        ).logits
        return functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
            ignore_index=-100,
        )


def validation_loss(model, examples, pad_id, device):
    import torch

    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float32)
    with torch.inference_mode():
        for start in range(0, len(examples), MICRO_BATCH_SIZE):
            total += summed_loss(model, examples[start : start + MICRO_BATCH_SIZE], pad_id, device)
    model.train()
    value = float(total) / token_count(examples)
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite validation loss")
    return value


def train(root, args, dataset_path, student):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Run each training process on exactly one Slurm-assigned GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The allocated GPU does not support bf16")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    sampler = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda:0")
    path = model_path(student)
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, local_files_only=True)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    train_rows = list(read_jsonl(dataset_path))
    val_rows = list(read_jsonl(root / "data/splits/val.jsonl"))
    if not train_rows or not val_rows:
        raise ValueError("Train and validation splits must be non-empty")
    overlap = {row["id"] for row in train_rows} & {row["id"] for row in val_rows}
    if overlap:
        raise ValueError("Validation items must not appear in a training set")

    train_data, train_stats = encode_rows(train_rows, tokenizer)
    val_data, val_stats = encode_rows(val_rows, tokenizer)
    steps_per_epoch = math.ceil(len(train_data) / BATCH_SIZE)
    total_steps = SMOKE_STEPS if args.smoke else EPOCHS * steps_per_epoch
    warmup_steps = math.ceil(0.03 * total_steps)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.float32,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.0, fused=True
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    train_history = []
    val_history = []
    step = epoch = sequences = tokens = 0
    print(
        f"{args.config} seed={args.seed}: {len(train_data)} sequences, "
        f"{train_stats['truncated']} truncated, {total_steps} optimizer steps",
        flush=True,
    )
    started = time.monotonic()
    while step < total_steps:
        epoch += 1
        order = torch.randperm(len(train_data), generator=sampler).tolist()
        for start in range(0, len(order), BATCH_SIZE):
            selection = [train_data[i] for i in order[start : start + BATCH_SIZE]]
            count = token_count(selection)
            optimizer.zero_grad(set_to_none=True)
            batch_loss = torch.zeros((), device=device, dtype=torch.float32)
            for micro_start in range(0, len(selection), MICRO_BATCH_SIZE):
                micro = selection[micro_start : micro_start + MICRO_BATCH_SIZE]
                loss = summed_loss(model, micro, pad_id, device) / count
                loss.backward()
                batch_loss += loss.detach()
            value = float(batch_loss)
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss at step {step + 1}")
            lr_used = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            step += 1
            sequences += len(selection)
            tokens += count
            if step % 10 == 0:
                train_history.append({"step": step, "epoch": epoch, "loss": value, "learning_rate": lr_used})
                print(f"step={step}/{total_steps} epoch={epoch} loss={value:.6f}", flush=True)
            if step == total_steps:
                break
        val_loss = validation_loss(model, val_data, pad_id, device)
        val_history.append({"epoch": epoch, "step": step, "val_loss": val_loss})
        print(f"epoch={epoch} val_loss={val_loss:.6f} (monitoring only)", flush=True)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.to(dtype=torch.bfloat16)
    metadata = {
        "config": args.config,
        "seed": args.seed,
        "learning_rate": args.lr,
        "student": student,
        "dataset": dataset_path.stem,
        "dataset_sha256": file_digest(dataset_path),
        "smoke": args.smoke,
        "train_rows": len(train_data),
        "val_rows": len(val_data),
        "train_truncated": train_stats["truncated"],
        "val_truncated": val_stats["truncated"],
        "train_boundary_split": train_stats["boundary_split"],
        "val_boundary_split": val_stats["boundary_split"],
        "global_step": step,
        "optimizer_steps": step,
        "steps_per_epoch": steps_per_epoch,
        "epochs": epoch,
        "sequences_seen": sequences,
        "supervised_tokens_seen": tokens,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "effective_batch_size": BATCH_SIZE,
        "max_seq_len": MAX_LENGTH,
        "warmup_steps": warmup_steps,
        "optimizer": "adamw_torch_fused",
        "gpu": torch.cuda.get_device_name(device),
        "train_seconds": time.monotonic() - started,
        "train_loss_history": train_history,
        "val_history": val_history,
    }
    return model, tokenizer, metadata


def require_component(value):
    if not value or value in {".", ".."} or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in value):
        raise ValueError(f"Unsafe path component: {value!r}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", help="Override the lookup for validation-only LR trials")
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--lr", type=float, choices=LEARNING_RATES, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = root_path(args.smoke)
    init_dirs(root)
    student = json.loads((root / "outputs/student.json").read_text(encoding="utf-8"))["student"]
    config = require_component(args.config)
    data = root / "data/processed"
    if args.dataset is None:
        args.dataset = json.loads((data / "datasets.json").read_text(encoding="utf-8"))[config]
    dataset_path = data / (require_component(args.dataset) + ".jsonl")
    run_id = f"{config}_s{args.seed}"
    run = root / "outputs/models" / run_id
    run.mkdir(parents=True, exist_ok=True)
    final = run / "final"
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if final.exists():
            metadata = json.loads((final / "training_metrics.json").read_text(encoding="utf-8"))
            expected = (dataset_path.stem, args.seed, args.lr, student, args.smoke)
            actual = tuple(metadata[k] for k in ("dataset", "seed", "learning_rate", "student", "smoke"))
            digest = file_digest(dataset_path)
            if actual != expected or metadata["dataset_sha256"] != digest:
                raise RuntimeError(f"Existing final is incompatible with {run_id}")
            print(f"Reusing verified final for {run_id}", flush=True)
        else:
            model, tokenizer, metadata = train(root, args, dataset_path, student)
            temporary = run / f".final.{os.getpid()}.partial"
            temporary.mkdir()
            try:
                model.save_pretrained(temporary, safe_serialization=True)
                tokenizer.save_pretrained(temporary)
                write_json(temporary / "training_metrics.json", metadata)
                temporary.rename(final)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        write_losses(root / "outputs/logs/csv" / f"{run_id}.csv", metadata["train_loss_history"])
        write_json(root / "outputs/logs" / f"{run_id}.metrics.json", metadata)


if __name__ == "__main__":
    main()

