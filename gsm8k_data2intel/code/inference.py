"""Shared vLLM settings and fixed prompts for the GSM8K experiment."""
import os
import subprocess
import sys
from pathlib import Path


TEACHER_TEMPLATE = (
    'Solve the following math word problem step by step. Show your reasoning in plain text, '
    'one step per line, without LaTeX. On the last line, write the final numeric answer in '
    'the format "#### <number>".\n\nProblem: {question}'
)
EVAL_STOPS = ["\nQuestion:", "\n\nQuestion:"]
MAX_OUTPUT_TOKENS = 512
MAX_BATCH_SEQS = 144
REQUEST_BATCH_SIZE = MAX_BATCH_SEQS * 7


def make_engine(model, receipt_path=None):
    """The four-card launcher starts one independent replica per visible GPU."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from vllm import LLM
    from vllm import __version__ as vllm_version

    engine = LLM(
        model=str(model),
        tensor_parallel_size=1,
        dtype="bfloat16",
        generation_config="vllm",
        enable_prefix_caching=True,
        max_model_len=32768,
        max_num_seqs=MAX_BATCH_SEQS,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.90,
    )
    if receipt_path is not None:
        from common import write_json
        from transformers import __version__ as transformers_version

        actual = engine.llm_engine.vllm_config
        write_json(
            receipt_path,
            {
                "model_path": str(model),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "vllm_version": vllm_version,
                "transformers_version": transformers_version,
                "tensor_parallel_size": actual.parallel_config.tensor_parallel_size,
                "dtype": str(actual.model_config.dtype),
                "enable_prefix_caching": actual.cache_config.enable_prefix_caching,
                "cudagraph_mode": str(actual.compilation_config.cudagraph_mode),
                "gpu_memory_utilization": actual.cache_config.gpu_memory_utilization,
                "max_model_len": actual.model_config.max_model_len,
                "max_num_seqs": actual.scheduler_config.max_num_seqs,
                "max_num_batched_tokens": actual.scheduler_config.max_num_batched_tokens,
                "speculative_decoding": actual.speculative_config is not None,
                "sampling_defaults": "vllm; dataset scripts supply all specified parameters",
                "eos_token_id": engine.get_tokenizer().eos_token_id,
                "cache_root": os.environ.get("VLLM_CACHE_ROOT"),
            },
        )
    return engine


def render_chat(engine, message):
    return engine.get_tokenizer().apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
    )


def render_teacher(engine, question):
    return render_chat(engine, TEACHER_TEMPLATE.format(question=question))


def render_student(question):
    return f"Question: {question}\nAnswer:"


def shot_prefix(engine, examples):
    from common import clean_human

    eos = engine.get_tokenizer().eos_token
    if not eos:
        raise RuntimeError("Student base tokenizer has no EOS token")
    shots = [f"{render_student(row['question'])} {clean_human(row['solution'])}{eos}" for row in examples]
    return "\n\n".join(shots) + "\n\n"


def greedy_parameters(*, max_tokens=MAX_OUTPUT_TOKENS, evaluation=False):
    from vllm import SamplingParams

    return SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        stop=EVAL_STOPS if evaluation else None,
        ignore_eos=False,
    )


def generate(engine, prompts, params):
    response = engine.generate(prompts, params, use_tqdm=False)
    if len(response) != len(prompts):
        raise RuntimeError(f"vLLM returned {len(response)} results for {len(prompts)} prompts")
    if any(len(item.outputs) != 1 for item in response):
        raise RuntimeError("Expected exactly one response for each independently seeded request")
    return [item.outputs[0] for item in response]


def gpu_visibility():
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        return [gpu.strip() for gpu in mask.split(",") if gpu.strip() and gpu.strip() != "-1"]
    from torch.cuda import device_count

    return [str(index) for index in range(device_count())]


def start_gpu_workers(commands, name, output_dir):
    """Each item is a GPU token and a list of Python arguments."""
    jobs = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    from common import ROOT

    for index, (gpu, args) in enumerate(commands):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        cache_root = Path(env.get("VLLM_CACHE_ROOT", str(ROOT / "cache" / "vllm")))
        env["VLLM_CACHE_ROOT"] = str(cache_root / f"{name}-{index}")
        path = output_dir / f"{name}-{index}.log"
        with path.open("ab") as logs:
            jobs.append((subprocess.Popen([sys.executable, "-u", *args], env=env, stdout=logs, stderr=subprocess.STDOUT), path))
    try:
        failures = [(path, proc.wait()) for proc, path in jobs]
    except BaseException:
        for proc, _ in jobs:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in jobs:
            proc.wait()
        raise
    errors = [(p, code) for p, code in failures if code]
    if errors:
        formatted = ", ".join(f"{p} exit={code}" for p, code in errors)
        raise RuntimeError(f"vLLM worker failed: {formatted}")


def prediction_rows(questions, completions):
    from common import is_correct, parse_prediction

    for row, output in zip(questions, completions, strict=True):
        parsed = parse_prediction(output.text)
        yield {
            "id": row["id"], "output": output.text, "pred": parsed, "gt": row["gt"],
            "correct": is_correct(parsed, row["gt"]), "format_fail": parsed is None,
            "truncated": output.finish_reason == "length", "n_tokens": len(output.token_ids),
        }


def validate_predictions(rows, questions, path):
    if [(r["id"], r["gt"]) for r in rows] != [(q["id"], q["gt"]) for q in questions]:
        raise RuntimeError(f"Prediction rows do not match frozen evaluation examples: {path}")

