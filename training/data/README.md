# NYXVAULT training data

This folder contains the canonical, schema-validated JSONL datasets used by the project.

## Canonical project datasets

- `code_projects_seed.jsonl`: programming and project examples across Python, GDScript, Kotlin, and JavaScript. The Godot 4 examples from the November 27, 2026 SFT batch have been merged into this file.
- `programming_seed.jsonl`: general programming examples (includes legacy question/answer entries and structured records).
- `chat_and_python_basics.jsonl` and `chat_python_projects_v2.jsonl`: earlier original chat, Python and project curriculum records.
- `chat_russian_balanced_v1.jsonl`: curated original Russian dialogue and explanation examples. These target the app's current normal-chat prompt format and are added to the same canonical corpus during the next SFT run.

New structured project examples should be validated against `training/data_schema.py` and `training/curriculum.py`, then added to `code_projects_seed.jsonl` when they are project/code examples.

Validation:

```bash
python training/validate_data.py training/data/chat_russian_balanced_v1.jsonl
python training/validate_data.py training/data/code_projects_seed.jsonl --exec-tests
```

Only run executable checks on trusted dataset code. GDScript examples are schema-validated here; execute them in Godot separately before treating them as runtime-verified.

- `russian_word_sense_sft.jsonl`: original examples for interpreting ambiguous words from context, inflected forms, colloquial shorthand, typos, idioms, and differences between near-synonyms.
- `GlayAI/Tiny-Russian-Dialogs`: the continuous-training workflow resolves a Hugging Face revision, filters it, and imports exactly 39,000 Russian question-answer pairs under its CC0-1.0 declaration. It records the resolved revision and filter statistics in the canonical model manifest. The source is synthetic, contains repeated answer templates, and is single-turn; it supplements rather than replaces the original multi-turn material. Only a rotating 6,000-row training slice is sampled per SFT stage, while the full curated set remains in the canonical corpus.
