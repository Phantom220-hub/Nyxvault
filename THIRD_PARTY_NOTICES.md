# Third-party notices

## Qwen2.5-1.5B-Instruct

NYXVAULT's planned pretrained conversational model is based on
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
published by the Qwen team.

- Model: Qwen2.5-1.5B-Instruct
- Publisher: Qwen / Alibaba Cloud
- License: Apache License 2.0
- Official model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Official GGUF repository: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF
- Selected mobile quantization: Q4_K_M (approximately 1.12 GB)
- Official GGUF snapshot: `91cad51170dc346986eccefdc2dd33a9da36ead9`

NYXVAULT is the application/project brand and the fine-tuning project. It is not the
creator of the original Qwen base model. Model weights and derived distributions
must retain the applicable Apache-2.0 license and upstream attribution.

## llama.cpp

The planned Android inference runtime uses [llama.cpp](https://github.com/ggml-org/llama.cpp)
from ggml-org under the MIT License.

- Pinned source commit: `b80ec40d090c71399d9eb42eed17f4575ddef97c`
- Android sample/runtime source: `examples/llama.android/lib`
- Upstream project: https://github.com/ggml-org/llama.cpp

Include the upstream MIT license with distributed builds and retain upstream
copyright notices when vendoring or redistributing its source.

## Project authorship

- Project/app brand: NYXVAULT
- Project author and owner: Акрамзод Анас
- Fine-tuning, Android integration, prompts, app UI, and project-specific datasets:
  NYXVAULT project contributors.

This notice describes the intended migration target. A fine-tuned release must
update this file with its exact base revision, adapter/merge details, data-source
manifest, and final model hash.
