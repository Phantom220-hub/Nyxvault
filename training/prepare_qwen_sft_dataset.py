#!/usr/bin/env python3
"""Prepare clean Russian conversation examples for Qwen chat-template SFT."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
SPACE_RE = re.compile(r"\s+")
SYSTEM_PROMPT_PATH = Path("brand/NYXVAULT_SYSTEM_PROMPT_RU.txt")


def clean_text(value: object) -> str:
    return SPACE_RE.sub(" ", str(value or "")).strip()


def is_russian_record(record: dict) -> bool:
    language = clean_text(record.get("language", "")).lower()
    if language in {"ru", "rus", "russian", "русский"}:
        return True
    sample = clean_text(record.get("instruction", "")) + " " + clean_text(record.get("output", ""))
    letters = re.findall(r"[A-Za-zА-Яа-яЁё]", sample)
    if not letters:
        return False
    cyrillic = len(CYRILLIC_RE.findall(sample))
    return cyrillic / max(len(letters), 1) >= 0.30


def is_chat_record(record: dict) -> bool:
    tags = {clean_text(tag).lower() for tag in record.get("tags", [])}
    task_type = clean_text(record.get("type", record.get("task_type", ""))).lower()
    topic = clean_text(record.get("topic", "")).lower()
    if task_type == "dialogue":
        return True
    if "lexical_understanding" in tags or "russian_chat_focus" in tags:
        return True
    return topic == "general-conversation" and task_type in {"explain", "qa", "question_answer"}


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(record, dict):
                yield record


def collect_records(data_dir: Path, corpus_zip: Path | None):
    for path in sorted(data_dir.glob("*.jsonl")):
        yield from read_jsonl(path)
    if corpus_zip and corpus_zip.is_file():
        with ZipFile(corpus_zip) as bundle:
            if "training_corpus.jsonl" not in bundle.namelist():
                raise ValueError(f"{corpus_zip} does not contain training_corpus.jsonl")
            with bundle.open("training_corpus.jsonl") as raw:
                for line_no, line in enumerate(raw, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValueError(f"{corpus_zip}:training_corpus.jsonl:{line_no}: {exc}") from exc
                    if isinstance(record, dict):
                        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="training/data")
    parser.add_argument("--corpus-zip", default="NYXVAULT_MODEL.zip")
    parser.add_argument("--output", default="artifacts/qwen_sft.jsonl")
    parser.add_argument("--manifest", default="artifacts/qwen_sft_manifest.json")
    parser.add_argument("--max-synthetic-per-source", type=int, default=1500)
    parser.add_argument("--max-answer-chars", type=int, default=8000)
    parser.add_argument("--min-answer-chars", type=int, default=2)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    zip_path = Path(args.corpus_zip) if args.corpus_zip else None
    system_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    seen = set()
    rows = []
    source_counts = Counter()
    license_counts = Counter()
    rejected = Counter()
    synthetic_per_source = Counter()

    for record in collect_records(data_dir, zip_path):
        if not is_russian_record(record):
            rejected["not_russian"] += 1
            continue
        if not is_chat_record(record):
            rejected["not_chat"] += 1
            continue

        instruction = clean_text(record.get("instruction", ""))
        extra_input = clean_text(record.get("input", ""))
        answer = clean_text(record.get("output", ""))
        if not instruction or len(answer) < args.min_answer_chars:
            rejected["missing_text"] += 1
            continue
        if len(answer) > args.max_answer_chars:
            rejected["answer_too_long"] += 1
            continue

        tags = {clean_text(tag).lower() for tag in record.get("tags", [])}
        source = clean_text(record.get("source", "unknown")) or "unknown"
        license_name = clean_text(record.get("license", "unknown")) or "unknown"
        if "tiny_russian_dialogs_39k" in tags:
            synthetic_per_source[source] += 1
            if synthetic_per_source[source] > args.max_synthetic_per_source:
                rejected["synthetic_cap"] += 1
                continue

        user_content = instruction
        if extra_input:
            user_content += "\n\nДополнительная информация:\n" + extra_input
        key = hashlib.sha256((user_content + "\0" + answer).encode("utf-8")).hexdigest()
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)

        record_id = clean_text(record.get("id", "")) or key[:20]
        rows.append({
            "id": record_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": answer},
            ],
            "source": source,
            "license": license_name,
            "tags": sorted(tags),
        })
        source_counts[source] += 1
        license_counts[license_name] += 1

    if len(rows) < 100:
        raise SystemExit(f"Only {len(rows)} chat records were prepared; refusing to start a low-data fine-tune.")

    # Deterministic split so that reruns use the same held-out examples.
    train_path, eval_path = Path(args.output), Path(args.output).with_name("qwen_sft_eval.jsonl")
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_rows, eval_rows = [], []
    for row in rows:
        digest = int(hashlib.sha256(row["id"].encode("utf-8")).hexdigest()[:8], 16)
        (eval_rows if digest % 20 == 0 else train_rows).append(row)

    for path, selected in ((train_path, train_rows), (eval_path, eval_rows)):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
            encoding="utf-8",
        )

    manifest = {
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "brand": "NYXVAULT",
        "project_owner": "Акрамзод Анас",
        "format": "chat_messages",
        "total_records": len(rows),
        "train_records": len(train_rows),
        "eval_records": len(eval_rows),
        "sources": dict(source_counts),
        "licenses": dict(license_counts),
        "rejected": dict(rejected),
        "max_synthetic_per_source": args.max_synthetic_per_source,
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
