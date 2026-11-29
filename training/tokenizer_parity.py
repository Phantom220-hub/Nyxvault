#!/usr/bin/env python3
"""Create golden vectors for checking the Android ByteLevel BPE implementation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


SAMPLES = [
    "Привет! Как дела?",
    "Русский текст: ёжик, подъезд, съёмка, объём.",
    "Тоҷикӣ: салом, дӯсти ман. Чӣ хабар?",
    "English: don't stop; we're testing 12345.",
    "🙂 🚀 — café / cafe\u0301 / naïve.",
    'def greet(name: str) -> str:\n    return f"Привет, {name}!"\n',
    "Скобки [] {} () <> != == // # и пунктуация...",
    "Пробелы  между\tсловами\nи новая строка.",
    "مرحبا بالعالم — multilingual UTF-8 test.",
    "UPPERCASE 'S 'RE 'LL must follow the exact GPT-2 split rules.",
    "Числа: 1 12 123 1234 12345 1234567890; версии 1.2.3 и Python3.",
    "Пунктуация!!!??? ... —–- (тест) [список] {словарь} / \u005c\\",
    "Табуляция:\t\tслово; перенос CRLF:\r\nследующая строка.",
    "Неразрывный\u00a0пробел и узкий\u202fпробел.",
    "Полноширинные символы: ＡＢＣ１２３; лигатура: ﬃ; цифра: ①.",
    "Эмодзи: 👩🏽‍💻 🏳️‍🌈 ❤️‍🔥 и текст после них.",
    "Кириллица вперемешку с LatinABC, цифрами42и символами_+=.",
    "Греческий: Καλημέρα. Китайский: 你好，世界。日本語: こんにちは。",
    "Строка с хвостовыми пробелами   ",
    "\u0301\u0308 combining marks; e\u0301; A\u030A.",
    "Смешанные переносы:\n\nпустая строка\n\tотступ.",
    "Путь: C:\\Users\\test\\file.txt; URL: https://example.com/a?b=1&c=2.",
    "Короткий чат: привет, бро; го катку? щас залечу, не выкупаю.",
];


def validate_mobile_export(tokenizer: Tokenizer, mobile_path: str | Path) -> dict:
    """Ensure Android's vocab and merge ranks exactly match canonical tokenizer.json."""
    canonical = json.loads(tokenizer.to_str())
    model = canonical.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError("Expected a BPE tokenizer")
    mobile = json.loads(Path(mobile_path).read_text(encoding="utf-8"))
    expected_merges = [
        " ".join(pair) if isinstance(pair, list) else str(pair)
        for pair in model.get("merges", [])
    ]
    normalizer = canonical.get("normalizer") or {}
    pre_tokenizer = canonical.get("pre_tokenizer") or {}
    checks = {
        "vocab_matches": mobile.get("vocab") == model.get("vocab"),
        "merges_match": mobile.get("merges") == expected_merges,
        "unk_token_matches": mobile.get("unk_token") == model.get("unk_token", "[UNK]"),
        "eos_token_matches": mobile.get("eos_token") == "[EOS]",
        "canonical_normalizer_is_nfkc": normalizer.get("type") == "NFKC",
        "canonical_pre_tokenizer_is_bytelevel": pre_tokenizer.get("type") == "ByteLevel",
        "normalizer_matches": mobile.get("normalizer") == normalizer.get("type") == "NFKC",
        "pre_tokenizer_matches": mobile.get("pre_tokenizer") == pre_tokenizer.get("type") == "ByteLevel",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("Android tokenizer export mismatch: " + ", ".join(failed))
    return {
        "mobile_contract_checks": checks,
        "mobile_vocab_size": len(mobile["vocab"]),
        "unk_id": tokenizer.token_to_id("[UNK]"),
        "eos_id": tokenizer.token_to_id("[EOS]"),
    }


def build_fixture(tokenizer_path: str | Path, mobile_path: str | Path | None = None) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = tokenizer.to_str()
    parsed = json.loads(model)
    if parsed.get("model", {}).get("type") != "BPE":
        raise ValueError("Expected a BPE tokenizer")
    cases = []
    unk_id = tokenizer.token_to_id("[UNK]")
    for text in SAMPLES:
        ids = tokenizer.encode(text).ids
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        if unk_id is not None and unk_id in ids:
            raise ValueError(f"Canonical tokenizer emitted [UNK] for sample: {text!r}")
        cases.append({"text": text, "ids": ids, "decoded": decoded})
    report = {
        "format": 2,
        "description": "Golden token IDs and decoded text from the canonical Hugging Face ByteLevel BPE tokenizer",
        "vocab_size": tokenizer.get_vocab_size(),
        "cases": cases,
    }
    if mobile_path is not None:
        report.update(validate_mobile_export(tokenizer, mobile_path))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mobile-tokenizer", default=None,
                        help="Optional exported Android tokenizer_mobile.json to validate")
    args = parser.parse_args()
    fixture = build_fixture(args.tokenizer, args.mobile_tokenizer)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Tokenizer parity fixture: {len(fixture['cases'])} cases, vocab={fixture['vocab_size']}")
    if "mobile_contract_checks" in fixture:
        print("Android tokenizer contract:", json.dumps(fixture["mobile_contract_checks"], ensure_ascii=False))
    for case in fixture["cases"]:
        print(f"  {len(case['ids']):4d} tokens | {case['text'][:72]!r}")


if __name__ == "__main__":
    main()
