#!/usr/bin/env python3
"""Import a deterministic, quality-filtered 39k sample of a CC0 Russian dialogue set."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer

# Direct script execution puts training/ rather than the repository root on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.data_schema import normalize_record, validate_record


DATASET_ID = "GlayAI/Tiny-Russian-Dialogs"
EXPECTED_LICENSE = "cc-by-4.0"
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
SPACE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    return SPACE.sub(" ", text).strip()


def is_usable_pair(question: str, answer: str) -> bool:
    if len(question) < 3 or len(answer) < 2:
        return False
    letters = [char for char in question + answer if char.isalpha()]
    if not letters:
        return False
    cyrillic_ratio = sum(bool(CYRILLIC.fullmatch(char)) for char in letters) / len(letters)
    return cyrillic_ratio >= 0.45


def to_record(question: str, answer: str, source_revision: str) -> dict:
    identity = hashlib.sha256((question.casefold() + "\0" + answer).encode("utf-8")).hexdigest()[:20]
    return {
        "id": "tinyru_" + identity,
        "level": 1,
        "language": "ru",
        "topic": "general-conversation",
        "type": "dialogue",
        "instruction": question,
        "output": answer,
        "license": "cc-by-4.0",
        "tags": [
            "dialogue",
            "russian",
            "synthetic",
            "tiny_russian_dialogs_39k",
            "lexical_variation",
        ],
        "source": f"GlayAI, Tiny-Russian-Dialogs, {DATASET_ID}@{source_revision}, CC BY 4.0",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--count", type=int, default=39000)
    parser.add_argument("--seed", type=int, default=39000)
    args = parser.parse_args()

    if args.count != 39000:
        raise SystemExit("This curated import is deliberately fixed at exactly 39,000 rows.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)

    info = HfApi().dataset_info(DATASET_ID)
    revision = getattr(info, "sha", None)
    if not revision:
        raise SystemExit("Could not resolve an immutable Hugging Face dataset revision.")

    card_data = getattr(info, "card_data", None)
    declared_license = getattr(card_data, "license", None) if card_data is not None else None
    dataset_tags = set(getattr(info, "tags", None) or [])
    if str(declared_license or "").lower() != EXPECTED_LICENSE and "license:cc0-1.0" not in dataset_tags:
        raise SystemExit(
            f"Dataset license changed or is not verifiable: card={declared_license!r}, tags={sorted(dataset_tags)}"
        )

    dataset = load_dataset(DATASET_ID, split="train", revision=revision)
    columns = set(dataset.column_names)
    if not {"q", "a"}.issubset(columns):
        raise SystemExit(f"Unexpected dataset columns: {sorted(columns)}")

    eligible = []
    seen_questions = set()
    rejected = Counter()
    for row in dataset:
        question = clean_text(row.get("q"))
        answer = clean_text(row.get("a"))
        if not is_usable_pair(question, answer):
            rejected["empty_or_non_russian"] += 1
            continue
        question_key = question.casefold()
        if question_key in seen_questions:
            rejected["duplicate_question"] += 1
            continue
        if len(tokenizer.encode(answer).ids) + 1 > 504:
            rejected["answer_too_long_for_model_context"] += 1
            continue

        record = normalize_record(to_record(question, answer, revision))
        issues = [
            issue for issue in validate_record(record)
            if issue.severity == "error" or issue.code == "W010"
        ]
        if issues:
            rejected["schema_invalid"] += 1
            continue

        seen_questions.add(question_key)
        eligible.append(record)

    if len(eligible) < args.count:
        raise SystemExit(
            f"Only {len(eligible)} usable unique rows remain; {args.count} are required."
        )

    random.Random(args.seed).shuffle(eligible)
    selected = eligible[:args.count]
    if len(selected) != 39000:
        raise SystemExit(f"Wrong sample size: {len(selected)}")

    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )

    answers = {row["output"].casefold() for row in selected}
    metadata = {
        "dataset": DATASET_ID,
        "dataset_url": f"https://huggingface.co/datasets/{DATASET_ID}",
        "dataset_revision": revision,
        "license": EXPECTED_LICENSE,
        "creator": "GlayAI",
        "attribution": "GlayAI, Tiny-Russian-Dialogs, https://huggingface.co/datasets/GlayAI/Tiny-Russian-Dialogs, licensed under CC BY 4.0.",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_rows": len(dataset),
        "eligible_unique_rows": len(eligible),
        "selected_rows": len(selected),
        "unique_questions": len({row["instruction"].casefold() for row in selected}),
        "unique_answers": len(answers),
        "sampling_seed": args.seed,
        "rejected": dict(rejected),
        "quality_note": (
            "Synthetic short question-answer pairs. The source card notes repeated answer "
            "templates and no multi-turn history; this set is supplementary, not a replacement "
            "for the project's original multi-turn dialogue data."
        ),
    }
    meta_path = output.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
