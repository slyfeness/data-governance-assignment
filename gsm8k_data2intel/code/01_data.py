"""Download the exact benchmark releases and produce fixed split manifests."""

import argparse
from fractions import Fraction
import hashlib
from ipaddress import ip_address
import json
import os
import random
import re
import subprocess
import socket
from urllib.parse import urlparse

from common import ROOT, add_decision, init_dirs, log_event, parse_gold, read_jsonl, root_path, write_json, write_jsonl


REPOS = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT"),
    "platinum": ("madrylab/gsm8k-platinum", "e762492455a1cf7967de89f05b6bef72fc713b66", "MIT source; CC BY-SA 4.0 annotations"),
    "gsm_plus": ("qintongli/GSM-Plus", "3b708db57b96a16e8e3368ed2956990c0809440e", "CC BY-SA 4.0"),
    "svamp": ("ChilleD/SVAMP", "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef", "MIT"),
}
SOURCES = {
    "gsm8k": {"train": "main/train-00000-of-00001.parquet", "test": "main/test-00000-of-00001.parquet"},
    "platinum": {"test": "main/test-00000-of-00001.parquet"},
    "gsm_plus": {"test": "data/test-00000-of-00001.jsonl", "testmini": "data/testmini-00000-of-00001.jsonl"},
    "svamp": {"train": "data/train-00000-of-00001.parquet", "test": "data/test-00000-of-00001.parquet"},
}
# Object hashes advertised in the publisher's Hugging Face file records.
PUBLISHER_SHA256 = {
    ("gsm8k", "train"): "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
    ("gsm8k", "test"): "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
    ("platinum", "test"): "0c466762794c61ef364b7f72c3cb7e8bf9e5d8feca2c62e1bfce81eae7c7a1ea",
    ("svamp", "train"): "c910f362fb2e863642414e9957d7712c82261f266ebe8d5681f5519a4a28248a",
    ("svamp", "test"): "9e77ea83fd48aa4a7840fd5f15efaf1cb6eacffda414dd87d5a952012b5ac1fe",
}
CALCULATORS = re.compile(r"<<[^>]*>>")
CACHE = ROOT / "assets" / "datasets"
BLOCKED_RECORD = CACHE / "downloads.json"



def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, output):
    origin = urlparse(url)
    try:
        addresses = {row[4][0] for row in socket.getaddrinfo(origin.hostname, 443, type=socket.SOCK_STREAM)}
    except OSError as exc:
        raise OSError(f"Direct endpoint resolution failed: {origin.hostname}: {exc}") from exc
    if not addresses or not all(ip_address(address).is_global for address in addresses):
        raise OSError(f"Direct endpoint must resolve only to public addresses: {origin.hostname}: {addresses}")
    proc = subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "6",
         "--noproxy", "*", "--proto", "=https", "--proto-redir", "=https",
         "--connect-timeout", "10", "--max-time", "120", "--retry", "1",
         "--write-out", "%{http_code} %{remote_ip}", "--output", str(output), url],
        capture_output=True, text=True,
    )
    status, _, peer = proc.stdout.partition(" ")
    if proc.returncode or status != "200":
        raise OSError(f"{url}: HTTP {status or 'unavailable'}; {proc.stderr.strip()}")
    if not peer or not ip_address(peer.strip()).is_global:
        raise OSError(f"{url}: expected public peer, got {peer!r}")
    return peer.strip()


def cache_file(key, split, endpoints):
    repo, revision, _ = REPOS[key]
    relative = SOURCES[key][split]
    dest = CACHE / key / revision / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = dest.with_suffix(dest.suffix + ".receipt.json")
    published = PUBLISHER_SHA256.get((key, split))
    if dest.is_file() and receipt.is_file():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if sha256(dest) == previous["sha256"] and (published is None or previous["sha256"] == published):
            return previous
    failed = []
    candidates = [(endpoint, f"{endpoint}/datasets/{repo}/resolve/{revision}/{relative}") for endpoint in endpoints]
    if key == "platinum":
        domestic_mirror = "https://www.modelscope.cn"
        mirror_url = f"{domestic_mirror}/api/v1/datasets/{repo}/repo?Revision=master&FilePath={relative}"
        before_foreign = next((i for i, (origin, _) in enumerate(candidates) if "huggingface.co" in origin), len(candidates))
        candidates.insert(before_foreign, (domestic_mirror, mirror_url))
    for endpoint, url in candidates:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            peer = fetch(url, tmp)
            fingerprint = sha256(tmp)
            if published is not None and fingerprint != published:
                raise OSError(f"{url}: downloaded file does not match the pinned publisher SHA-256")
            tmp.replace(dest)
            previous = {"path": str(dest.relative_to(ROOT)), "sha256": fingerprint,
                        "bytes": dest.stat().st_size, "endpoint": endpoint, "peer": peer}
            write_json(receipt, previous)
            return previous
        except (OSError, ValueError) as exc:
            failed.append(str(exc))
            tmp.unlink(missing_ok=True)
    raise OSError(" | ".join(failed))


def download(root):
    CACHE.mkdir(parents=True, exist_ok=True)
    endpoints = [s.rstrip("/") for s in os.environ.get("GSMDATA_HF_ENDPOINTS", os.environ.get(
        "HF_ENDPOINT", "https://hf-mirror.com")).split(",") if s.strip()]
    parsed = [urlparse(endpoint) for endpoint in endpoints]
    if not parsed or any(url.scheme != "https" or not url.hostname or url.username or url.password for url in parsed):
        raise ValueError("Dataset endpoints must be explicitly configured HTTPS origins")
    status = {}
    for key, splits in [("gsm8k", ["train", "test"]), ("platinum", ["test"]), ("gsm_plus", ["testmini"]),
                        ("svamp", ["train", "test"])]:
        try:
            status[key] = {"files": {split: cache_file(key, split, endpoints) for split in splits}}
        except OSError as exc:
            if key == "gsm8k":
                add_decision(root, "GSM8K 必需数据下载失败", "停止本次数据下载，以便修复后重试", str(exc))
                raise
            status[key] = {"skipped": str(exc)}
            add_decision(root, f"{REPOS[key][0]} 下载失败", "跳过该辅助评估集", str(exc))
    write_json(BLOCKED_RECORD, status)
    log_event(root, "已验证并缓存固定版本的数据文件。")
    return status


def source_file(receipt):
    path = ROOT / receipt["path"]
    if sha256(path) != receipt["sha256"]:
        raise ValueError(f"Cached dataset SHA-256 changed: {path}")
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def gsm_rows(rows, prefix):
    for i, original in enumerate(rows):
        result = {"id": f"{prefix}_{i}", "question": original["question"], "solution": original["answer"],
                  "gt": parse_gold(original["answer"], gsm=True), "steps": len(CALCULATORS.findall(original["answer"]))}
        if "cleaning_status" in original:
            result["cleaning_status"] = original["cleaning_status"]
        yield result


def plus_rows(rows, prefix):
    for i, original in enumerate(rows):
        solution = original.get("solution") or ""
        source_answer = original["answer"]
        input_value = source_answer
        if isinstance(source_answer, str) and re.fullmatch(r"-?\d+/[1-9]\d*", source_answer.strip()):
            input_value = float(Fraction(source_answer.strip()))
        try:
            value = parse_gold(input_value)
        except (ValueError, TypeError):
            value = None
        yield {"id": f"{prefix}_{i}", "question": original["question"], "solution": solution,
               "gt": value, "steps": len(CALCULATORS.findall(solution)), "original": original}


def svamp_rows(rows, split):
    for i, original in enumerate(rows):
        yield {"id": f"svamp_{split}_{i}", "question": original.get("question_concat") or
               f'{original["Body"].rstrip()} {original["Question"].lstrip()}', "solution": original["Equation"],
               "gt": parse_gold(original["Answer"]), "steps": None, "original": original}


def load_raw(root, addresses, smoke, reuse_full):
    data = {}
    if reuse_full:
        for name in ("train", "test", "platinum", "gsm_plus", "svamp"):
            path = ROOT / "data" / "raw" / f"{name}.jsonl"
            if path.is_file():
                data[name] = read_jsonl(path)
        if not {"train", "test"} <= data.keys():
            raise FileNotFoundError("Full raw GSM8K export is unavailable")
        return data
    gsm = addresses["gsm8k"]["files"]
    for split in ("train", "test"):
        data[split] = list(gsm_rows(source_file(gsm[split]), split))
    assert len(data["train"]) == 7473 and len(data["test"]) == 1319
    for name in ("platinum", "gsm_plus", "svamp"):
        record = addresses[name]
        if "files" not in record:
            if smoke:
                add_decision(root, f"{REPOS[name][0]} 缓存状态", "跳过该辅助评估集", record["skipped"])
            continue
        files = record["files"]
        if name == "platinum":
            data[name] = list(gsm_rows(source_file(files["test"]), "platinum"))
        elif name == "gsm_plus":
            if "testmini" in files:
                data[name] = list(plus_rows(source_file(files["testmini"]), "gsm_plus_testmini"))
                add_decision(root, "GSM-Plus 评估切分", "使用 testmini", "固定版本提供 testmini。")
            else:
                data[name] = list(plus_rows(source_file(files["test"]), "gsm_plus_test"))
                all_count = len(data[name])
                assert all_count >= 2000
                chosen = set(random.Random(0).sample(range(all_count), 2000))
                add_decision(root, "GSM-Plus 评估切分", "从 test 无放回抽 2,000 题", "固定版本没有 testmini；seed=0。")
                write_json(root / "data" / "splits" / "gsm_plus_sampled_ids.json",
                           [row["id"] for i, row in enumerate(data[name]) if i in chosen])
        else:
            data[name] = [row for split in ("train", "test") for row in svamp_rows(source_file(files[split]), split)]
            assert len(data[name]) == 1000
    return data


def export_raw_and_splits(root, data, smoke):
    train_ids = [row["id"] for row in data["train"]]
    validation = set(random.Random(0).sample(train_ids, 500))
    train_pool = [row for row in data["train"] if row["id"] not in validation]
    val = [row for row in data["train"] if row["id"] in validation]
    assert len(train_pool) == 6973 and len(val) == 500
    assert validation.isdisjoint(row["id"] for row in train_pool)
    sets = {**{k: v for k, v in data.items() if k != "train"}, "train_pool": train_pool, "val": val}
    fallback = root / "data" / "splits" / "gsm_plus_sampled_ids.json"
    if "gsm_plus" in sets and sets["gsm_plus"][0]["id"].startswith("gsm_plus_test_"):
        if fallback.is_file():
            keep = set(json.loads(fallback.read_text(encoding="utf-8")))
        else:
            keep = {row["id"] for row in random.Random(0).sample(sets["gsm_plus"], 2000)}
            write_json(fallback, [row["id"] for row in sets["gsm_plus"] if row["id"] in keep])
        sets["gsm_plus"] = [row for row in sets["gsm_plus"] if row["id"] in keep]
    if "gsm_plus" in sets:
        plus = sets["gsm_plus"]
        rejected = [dict(id=row["id"], raw_gold=row["original"]["answer"], reason="non_numeric_gold")
                    for row in plus if row["gt"] is None]
        sets["gsm_plus"] = [row for row in plus if row["gt"] is not None]
        rational = [
            dict(id=row["id"], raw_gold=row["original"]["answer"], gt=row["gt"])
            for row in plus if row["gt"] is not None and "/" in str(row["original"]["answer"])
        ]
        write_json(root / "data" / "splits" / "gsm_plus_unscorable.json", {
            "official_selected_rows": len(plus), "scorable_rows": len(sets["gsm_plus"]),
            "excluded": rejected, "rational_labels_converted_to_float": rational,
        })
        if rational:
            add_decision(root, "GSM-Plus 数值分数标签", f"按原分数转浮点数，保留 {len(rational)} 条",
                         "这些标签是数值答案，转换不改变数学值。模型输出解析保持全项目统一规则。")
        if rejected:
            add_decision(root, "GSM-Plus 存在不可数字评分的参考答案",
                         f"原始题保留，{len(rejected)} 条排除出数值评分分母",
                         f"官方选定评估源有 {len(plus)} 条。按统一评分协议，只有有限数值答案可比较；"
                         "排除不依赖任何模型输出。原 ID 与原标签见 data/splits/gsm_plus_unscorable.json。")
    if smoke:
        sets = {name: rows[:50] for name, rows in sets.items()}
        data = {**{key: value for key, value in sets.items() if key not in {"train_pool", "val"}},
                "train": sorted(sets["train_pool"] + sets["val"], key=lambda row: int(row["id"].split("_")[-1]))}
    for name, rows in data.items():
        write_jsonl(root / "data" / "raw" / f"{name}.jsonl", rows)
    for name, rows in sets.items():
        ids = [row["id"] for row in rows]
        assert len(ids) == len(set(ids)), name
        write_jsonl(root / "data" / "splits" / f"{name}.jsonl", rows)
        write_json(root / "data" / "splits" / f"{name}_ids.json", ids)
    assert {row["id"] for row in sets["train_pool"]}.isdisjoint(row["id"] for row in sets["val"])
    log_event(root, "固定切分：" + "、".join(f"{name}={len(rows)}" for name, rows in sets.items()))
    return sets


def docs(root, sets, status):
    text = [
        "# GSM8K 数据来源与处理",
        "",
        "| 数据集 | 固定版本 | 许可 | 实际纳入条数 |",
        "| --- | --- | --- | --- |",
    ]
    for key, (repo, revision, license_name) in REPOS.items():
        count = (f"训练池 {len(sets['train_pool'])}、验证 {len(sets['val'])}、测试 {len(sets['test'])}"
                 if key == "gsm8k" else f"{len(sets[key])}" if key in sets else "跳过")
        text.append(f"| [{repo}](https://huggingface.co/datasets/{repo}) | [{revision}](https://huggingface.co/datasets/{repo}/tree/{revision}) | {license_name} | {count} |")
    text += [
        "", "GSM8K 使用 main 配置。编号为源文件零起始行号。用 Python Random(seed=0) 无放回抽取验证题，输出保留源文件顺序。",
        "GSM-Plus 优先用 testmini。官方答案无法转成有限数值的题保留在全量原始文件中，评分切分仅含可按统一浮点协议评分的题。"
        "数值分数通过原分子与分母转成浮点数。排除与转换的原 ID 与答案见 data/splits/gsm_plus_unscorable.json。"
        "SVAMP 合并官方 train 和 test，使用 question_concat 或拼接 Body 与 Question。", "",
        "data/raw 保存数据导出，data/splits 保存题目与固定 ID，data/teacher_samples 保存教师生成，data/processed 保存训练集。",
        "验证集不参与教师生成、样本构造及训练。原测试集完整保留，污染标记只用于稳健性复核。",
        "", "## 下载凭据",
    ]
    for key, record in status.items():
        for split, receipt in record.get("files", {}).items():
            text.append(f"- {key}/{split} 取得 {receipt['bytes']} 字节，SHA-256 为 {receipt['sha256']}，下载端点为 {receipt['endpoint']}。")
    (root / "data" / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--reuse-full", action="store_true")
    args = parser.parse_args()
    root = root_path(args.smoke)
    init_dirs(root)
    if args.download_only:
        download(root)
        return
    if args.reuse_full and not args.smoke:
        parser.error("--reuse-full requires --smoke")
    if BLOCKED_RECORD.is_file():
        downloaded = json.loads(BLOCKED_RECORD.read_text(encoding="utf-8"))
    elif args.reuse_full:
        downloaded = {}
    else:
        downloaded = download(root)
    data = load_raw(root, downloaded, args.smoke, args.reuse_full)
    assert all(row["gt"] is not None for name, rows in data.items() if name != "gsm_plus" for row in rows)
    sets = export_raw_and_splits(root, data, args.smoke)
    docs(root, sets, downloaded)


if __name__ == "__main__":
    main()
