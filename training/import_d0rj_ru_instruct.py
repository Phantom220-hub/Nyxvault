#!/usr/bin/env python3
"""Import a deterministic, quality-filtered Russian chat subset from d0rj/ru-instruct."""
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
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer

# Direct script execution puts training/ rather than the repository root on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.data_schema import normalize_record, validate_record


DATASET_ID = "d0rj/ru-instruct"
EXPECTED_LICENSE = "apache-2.0"
SOURCE_QUOTAS = {
    "openhermes-2.5-ru": 7000,
    "dolphin-ru": 5000,
    "openorca-ru": 4000,
    "alpaca-cleaned-ru": 2000,
}
SPACE = re.compile(r"\s+")
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")
CODE_REQUEST = re.compile(r"(напиши|создай|сделай|реализуй|покажи)\s+(?:мне\s+)?(код|программ|скрипт|функци|класс|калькулятор|сайт|игр|бот)|исправь.{0,30}код", re.IGNORECASE)
UNSAFE_OR_IRRELEVANT = re.compile(
    r"(самоубийств|суицид|порно|порнограф|эротическ|изнасил|наркотик|"
    r"как изготовить бомб|сделать взрывчат|украсть пароль|фишинг|"
    r"взломать чуж|обойти защиту|как сказать .{1,80} на арабск)",
    re.IGNORECASE,
)


def clean_text(value: object) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    return SPACE.sub(" ", text).strip()


def canonical_source(value: object) -> str | None:
    source = clean_text(value).casefold().replace("_", "-")
    for name in SOURCE_QUOTAS:
        if name in source:
            return name
    return None


def russian_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(bool(CYRILLIC.fullmatch(c)) for c in letters) / len(letters)


def extract_dialogue(value: Any) -> list[dict[str, str]] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    messages: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = clean_text(item.get("role")).casefold()
        content = clean_text(item.get("content"))
        if not content or role == "system":
            continue
        if role in {"user", "human"}:
            messages.append({"role": "user", "content": content})
        elif role in {"assistant", "gpt"}:
            messages.append({"role": "assistant", "content": content})
    return messages


def make_instruction(messages: list[dict[str, str]]) -> str:
    user_message = messages[-2]["content"]
    history = messages[:-2][-6:]
    if not history:
        return user_message
    lines = []
    for item in history:
        speaker = "Пользователь" if item["role"] == "user" else "NYXVAULT"
        lines.append(f"{speaker}: {item['content']}")
    return "Предыдущий контекст:\n" + "\n".join(lines) + "\n\nПользователь: " + user_message


def detect_topic_and_type(question: str) -> tuple[int, str, str]:
    text = question.casefold()
    topic = "general-conversation"
    if any(term in text for term in ("переменн", "тип int", "тип str", " int ", " str ")):
        topic = "variables-and-types"
    elif any(term in text for term in ("цикл", " for ", " while ")):
        topic = "loops"
    elif "функци" in text:
        topic = "functions-basics"
    elif "спис" in text or "list" in text:
        topic = "lists-and-indexing"
    elif "словар" in text or "dict" in text:
        topic = "dicts-and-sets"
    elif "ошиб" in text:
        topic = "reading-error-messages"

    level = 2 if topic == "dicts-and-sets" else 1
    asks_explanation = any(term in text for term in (
        "объясни", "объясните", "поясни", "что такое", "что значит",
        "что означает", "почему", "чем ", "для чего", "зачем",
        "расскажи о", "расскажите о", "расскажи про", "расскажите про",
        "как работает", "как сделать", "как начать", "как выбрать", "как устроен",
        "в чем разница", "в чём разница"
    ))
    task_type = "explain" if topic != "general-conversation" or asks_explanation else "dialogue"
    return level, topic, task_type


def to_record(instruction: str, answer: str, source: str, revision: str) -> dict:
    identity = hashlib.sha256(
        (instruction.casefold() + "\0" + answer + "\0" + source).encode("utf-8")
    ).hexdigest()[:20]
    last_question = instruction.rsplit("Пользователь: ", 1)[-1]
    level, topic, task_type = detect_topic_and_type(last_question)
    return {
        "id": "d0rjru_" + identity,
        "level": level,
        "language": "ru",
        "topic": topic,
        "type": task_type,
        "instruction": instruction,
        "output": answer,
        "license": "apache-2.0",
        "tags": [
            "dialogue",
            "russian",
            "russian_chat_focus",
            "multi_turn" if "Предыдущий контекст:" in instruction else "single_turn",
            "d0rj_ru_instruct",
        ],
        "source": (
            f"{DATASET_ID}@{revision}; original_source={source}; "
            "creator=d0rj; license=Apache-2.0"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)

    info = HfApi().dataset_info(DATASET_ID)
    revision = getattr(info, "sha", None)
    if not revision:
        raise SystemExit("Could not resolve an immutable Hugging Face dataset revision.")

    card_data = getattr(info, "card_data", None)
    declared_license = getattr(card_data, "license", None) if card_data is not None else None
    tags = set(getattr(info, "tags", None) or [])
    if str(declared_license or "").lower() != EXPECTED_LICENSE and "license:apache-2.0" not in tags:
        raise SystemExit(
            f"Dataset license changed or is not verifiable: card={declared_license!r}, tags={sorted(tags)}"
        )

    # Streaming avoids retaining the full 839 MB dataset in runner memory.
    dataset = load_dataset(
        DATASET_ID, split="train", revision=revision, streaming=True
    )
    rng = random.Random(args.seed)
    reservoirs: dict[str, list[dict]] = {name: [] for name in SOURCE_QUOTAS}
    eligible_counts: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    seen_instructions: set[str] = set()
    rows_scanned = 0

    for row in dataset:
        rows_scanned += 1
        if rows_scanned % 25000 == 0:
            print(json.dumps({
                "rows_scanned": rows_scanned,
                "eligible_by_source": dict(eligible_counts),
                "selected_by_source": {name: len(bucket) for name, bucket in reservoirs.items()},
                "rejected_so_far": dict(rejected),
            }, ensure_ascii=False), flush=True)
        source = canonical_source(row.get("source"))
        if source is None:
            rejected["non_chat_source"] += 1
            continue

        messages = extract_dialogue(row.get("conversations"))
        if not messages or len(messages) < 2:
            rejected["invalid_conversation"] += 1
            continue
        if messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
            rejected["last_turn_not_user_assistant"] += 1
            continue

        instruction = make_instruction(messages)
        answer = messages[-1]["content"]
        if len(instruction) < 3 or len(instruction) > 3500 or len(answer) < 3 or len(answer) > 12000:
            rejected["length_filter"] += 1
            continue
        combined = instruction + "\n" + answer
        if CODE_REQUEST.search(messages[-2]["content"]):
            rejected["coding_phase_deferred"] += 1
            continue
        if russian_ratio(combined) < 0.45:
            rejected["not_russian_enough"] += 1
            continue
        if EMAIL.search(combined) or PHONE.search(combined):
            rejected["possible_personal_contact_data"] += 1
            continue
        if UNSAFE_OR_IRRELEVANT.search(combined):
            rejected["safety_or_irrelevant_filter"] += 1
            continue
        key = instruction.casefold()
        if key in seen_instructions:
            rejected["duplicate_instruction"] += 1
            continue
        if len(tokenizer.encode(answer).ids) + 1 > 504:
            rejected["answer_too_long_for_model_context"] += 1
            continue
        if len(tokenizer.encode(instruction).ids) > 420:
            rejected["instruction_too_long_for_model_context"] += 1
            continue

        record = normalize_record(to_record(instruction, answer, source, revision))
        issues = [
            issue for issue in validate_record(record)
            if issue.severity == "error" or issue.code == "W010"
        ]
        if issues:
            rejected["schema_invalid"] += 1
            continue

        seen_instructions.add(key)
        eligible_counts[source] += 1
        quota = SOURCE_QUOTAS[source]
        bucket = reservoirs[source]
        if len(bucket) < quota:
            bucket.append(record)
        else:
            index = rng.randrange(eligible_counts[source])
            if index < quota:
                bucket[index] = record

    selected = []
    selected_by_source = {}
    for source, rows in reservoirs.items():
        selected.extend(rows)
        selected_by_source[source] = len(rows)

    if len(selected) < 8000:
        raise SystemExit(
            f"Only {len(selected)} high-quality Russian chat rows were selected; "
            "at least 8,000 are required. Check source labels and dataset structure."
        )

    rng.shuffle(selected)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )

    metadata = {
        "dataset": DATASET_ID,
        "dataset_url": f"https://huggingface.co/datasets/{DATASET_ID}",
        "dataset_revision": revision,
        "license": EXPECTED_LICENSE,
        "attribution": "d0rj, ru-instruct, https://huggingface.co/datasets/d0rj/ru-instruct, Apache-2.0",
        "rows_scanned": rows_scanned,
        "rows_selected": len(selected),
        "eligible_by_source": dict(eligible_counts),
        "selected_by_source": selected_by_source,
        "source_quotas": SOURCE_QUOTAS,
        "rejected": dict(rejected),
        "quality_note": (
            "Only Russian user/assistant conversations from OpenHermes, Dolphin, OpenOrca "
            "and Alpaca sources are retained. Code-only, math-only and yes/no QA sources "
            "are excluded. The dataset card says the source material was translated "
            "automatically and acknowledges unresolved translation artifacts; human review "
            "and held-out evaluation remain necessary."
        ),
    }
    output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
