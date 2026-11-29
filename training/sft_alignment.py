"""Small dependency-free helpers for aligning SFT prompt and answer tokens."""

def build_sft_sample(prompt_ids, answer_ids, eos_id: int, block_size: int):
    """Create next-token inputs/labels, masking prompt tokens but training answer + EOS."""
    response = list(answer_ids) + [int(eos_id)]
    if len(response) > block_size - 8:
        raise ValueError(f"answer exceeds block_size={block_size}")
    max_prompt_tokens = block_size + 1 - len(response)
    prompt = list(prompt_ids)[-max_prompt_tokens:]
    if not prompt:
        raise ValueError("prompt tokenization is empty")
    joined = prompt + response
    input_ids = joined[:-1]
    labels = joined[1:]
    # Label index i predicts joined[i + 1]. Mask predictions that still belong
    # to the prompt; the first answer token and final EOS must remain trainable.
    prompt_target_count = len(prompt) - 1
    labels[:prompt_target_count] = [-100] * prompt_target_count
    if labels[prompt_target_count] != response[0] or labels[-1] != int(eos_id):
        raise AssertionError("SFT target alignment is invalid")
    if len(input_ids) != len(labels) or len(input_ids) > block_size:
        raise AssertionError("SFT input/label lengths exceed model context")
    return input_ids, labels
