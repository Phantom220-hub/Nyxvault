# NYXVAULT model engine migration

## Decision

Replace the project-built 6.9M-parameter ONNX Transformer as the active chat model with the instruction-tuned Qwen3.5-0.8B model, served locally on Android by llama.cpp using GGUF.

The migration is not complete yet. The current `main` app still uses `OnnxTransformer` and the canonical NYXVAULT ONNX bundle. Do not mark the new model as installed, trained, or active until the checks below pass.

## Candidate model

- Upstream model: `Qwen/Qwen3.5-0.8B`
- Upstream author: Qwen Team
- Upstream license: Apache-2.0
- Android runtime format: GGUF
- Initial runtime candidate: `ggml-org/Qwen3.5-0.8B-GGUF`
- Initial quantization to test: Q4_0 (about 563 MB as listed by the GGUF repository)
- Android runtime: `llama.cpp`, based on its upstream Android binding in `examples/llama.android`

The GGUF repository is a converted/quantized distribution, not a new NYXVAULT-owned foundation model. Keep upstream attribution and the Apache-2.0 license notice in the app and model bundle.

## Product identity

- Product / application name: NYXVAULT
- Studio / project name: NYXVAULT
- Project owner / developer credit supplied by the project owner: Anas Akramzod

The app branding may identify NYXVAULT and Anas Akramzod as project owner/developer. It must not state or imply that NYXVAULT originally created Qwen's base model or owns Qwen's upstream weights.

## Fine-tuning plan

1. Download the official Transformers checkpoint and processor/tokenizer from the Qwen repository. Do not fine-tune the GGUF quantized file directly.
2. Convert the existing cleaned NYXVAULT instruction records to the Qwen chat template.
3. Deduplicate and filter repeated synthetic dialogues; keep held-out evaluation conversations out of training.
4. Fine-tune with LoRA/QLoRA on a suitable GPU. Preserve the original upstream checkpoint and adapter as separate reproducible artifacts.
5. Merge the adapter into the checkpoint, run language and multi-turn regression tests, then convert and quantize to GGUF.
6. Compare the fine-tuned model to the untouched upstream model on the same held-out Russian conversation and coding tests.

## Android migration plan

1. Keep the existing chat UI, conversation history, local memory, web-search controls, voice UI, and product branding.
2. Integrate the upstream llama.cpp Android native inference library and its GGUF chat-template handling.
3. Store the large GGUF model as a separately downloadable/importable file in app-private storage; do not package a ~563 MB model inside every APK update.
4. Begin with a conservative context size and CPU thread count appropriate for the Galaxy A16; measure memory use, startup time, and tokens/second on-device.
5. Only after the GGUF engine passes Android tests, route chat messages to it and retire the old ONNX engine from the active runtime.

## Replacement and rollback policy

- The old NYXVAULT checkpoint, tokenizer, and ONNX bundle remain a backup until the new model passes all acceptance tests.
- There must be only one active model selected by the app after cutover.
- Do not delete the old checkpoint or training data during the migration.
- If Qwen fails on the target phone, restore the previous app runtime and investigate before cutting over again.

## Acceptance criteria

- GGUF loads on the Galaxy A16 without `MODEL ERROR`.
- Russian, Tajik, English, and mixed-language text generate valid UTF-8.
- The model produces coherent answers to open-ended prompts, not only memorized samples.
- It retains context across at least 6 user/assistant turns and handles topic changes.
- It passes a held-out evaluation covering greetings, small talk, clarification, slang, typos, context recall, and basic coding requests.
- The app reports the actual loaded model name, file size, quantization, context size, and runtime state.
- Licensing and upstream attribution are present in the app's About / Licenses section.

## Current state

Research and candidate selection only. No Qwen model file has been downloaded into the repository, no Qwen fine-tuning has run, and the active Android engine has not yet been replaced.
