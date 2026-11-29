# Dataset attribution

NYXVAULT includes a curated sample of 39,000 question-and-answer pairs from **Tiny-Russian-Dialogs** by **GlayAI**.

- Dataset: https://huggingface.co/datasets/GlayAI/Tiny-Russian-Dialogs
- License declared by the dataset card: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- License text: https://creativecommons.org/licenses/by/4.0/
- Required attribution: “GlayAI, Tiny-Russian-Dialogs, https://huggingface.co/datasets/GlayAI/Tiny-Russian-Dialogs, licensed under CC BY 4.0.”
- The importer records the immutable dataset revision, source URL, creator, and license in the generated metadata and each imported row's source field.

The source contains short synthetic single-turn question-and-answer examples. It is supplementary material, not a substitute for multi-turn conversational data. The 39,000 rows are retained in the corpus; training uses a rotating subset per training stage to reduce over-reliance on repetitive templates.

Other NYXVAULT training examples marked `original` are project-authored examples and are not from this external dataset.

## d0rj/ru-instruct

NYXVAULT imports a filtered Russian conversational subset from `d0rj/ru-instruct`.

- Dataset: https://huggingface.co/datasets/d0rj/ru-instruct
- Dataset-card license: Apache License 2.0 (`Apache-2.0`)
- Attribution: `d0rj, ru-instruct, https://huggingface.co/datasets/d0rj/ru-instruct, Apache-2.0`
- The source card says the dataset combines several translated instruction datasets and acknowledges that some translation artifacts remain. NYXVAULT filters for Russian user/assistant exchanges and omits code-only, math-only and yes/no QA source subsets in the conversation-first stage.

## danneyankeee/rus

This source was inspected but not imported: its Hugging Face repository currently contains only `.gitattributes` and `README.md`, with no data files. The card declares `license: other` and says that underlying sources have different license terms, which must be checked individually before use.
